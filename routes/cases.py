import os
import re
import time
import uuid
import hashlib
import logging
from datetime import datetime, timedelta
from urllib.parse import urlparse

from flask import Blueprint, request, jsonify, send_from_directory, redirect, abort, make_response
from flask_jwt_extended import jwt_required, get_jwt_identity
from sqlalchemy import and_, func, or_
from werkzeug.utils import secure_filename
import cloudinary.uploader
import cloudinary.utils

from extensions import db
from models import Case, User
from clustering import detect_clusters, EXCLUDED_LABELS, TIME_WINDOW_DAYS
from config import (
    UPLOAD_FOLDER,
    CLOUDINARY_TIMEOUT_SECONDS,
    CLUSTER_GEOCODE_BUDGET_SECONDS,
    CLUSTER_GEOCODE_MAX_UNCACHED,
)
from ml import model, general_model, class_means, cov_inv, predict_image, is_likely_dog, MODEL_VERSION
from utils.geo import parse_location_coordinates, validate_coordinates
from utils.validation import validate_image_file, strip_metadata_and_save
from utils.case_media import (
    CASE_IMAGE_URL_TTL_SECONDS,
    format_authenticated_case_ref,
    is_authenticated_case_ref,
    is_safe_legacy_cloudinary_url,
    parse_authenticated_case_ref,
)
from services.geocoding import (
    geocode_deadline,
    get_cached_address,
    resolve_coordinates_to_address,
)
from helpers import get_current_user_obj, require_verified_vet_or_admin
from extensions import limiter

cases_bp = Blueprint('cases', __name__)
logger = logging.getLogger(__name__)

_PUBLIC_LOCATION_SEGMENT_RE = re.compile(r"^[A-Za-z][A-Za-z\s.'-]{0,58}[A-Za-z.]$")
_PRECISE_LOCATION_KEYWORDS_RE = re.compile(
    r"\b("
    r"road|rd|street|st|avenue|ave|lane|ln|boulevard|blvd|drive|dr|way|"
    r"highway|hwy|cross|main|marg|path|plaza|square|circle|junction|"
    r"near|opp|opposite|behind|beside|next|front|"
    r"flat|apt|apartment|house|home|door|plot|floor|building|bldg|tower|"
    r"complex|villa|residency|enclave|hospital|clinic|school|college|"
    r"temple|church|mosque|mall|market|station|stop|gate|park|bridge|colony"
    r")\b",
    re.IGNORECASE,
)


def _is_timeout_error(exc: Exception) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    detail = str(exc).lower()
    return "timed out" in detail or "timeout" in detail


def _format_coarse_location(lat: float, lon: float) -> str:
    return f"Approx. {round(lat, 2):.2f}, {round(lon, 2):.2f}"


def _apply_private_cache_headers(resp):
    resp.headers["Cache-Control"] = "private, no-store"
    resp.vary.add("Cookie")
    resp.vary.add("Authorization")
    return resp


def _to_public_location_name(raw_name):
    """Reduce a location string to a coarse city/area label for public callers.

    Returns None when the string cannot be reliably reduced without risking
    street, landmark, coordinate, or free-text address disclosure.
    """
    if not isinstance(raw_name, str):
        return None

    parts = [p.strip() for p in raw_name.split(",") if p.strip()]
    if len(parts) < 2 or len(parts) > 4:
        return None

    candidate_parts = parts[-2:]
    for seg in candidate_parts:
        if any(ch.isdigit() for ch in seg):
            return None
        if not _PUBLIC_LOCATION_SEGMENT_RE.match(seg):
            return None
        if _PRECISE_LOCATION_KEYWORDS_RE.search(seg):
            return None

    return f"{candidate_parts[0]}, {candidate_parts[1]}"

@cases_bp.route('/upload', methods=['POST'])
@cases_bp.route('/api/upload', methods=['POST'])
@jwt_required(optional=True)
@limiter.limit("20 per hour")
def upload():
    # optional=True: guests can use disease detection too. Logged-in users
    # still get their result saved as a Case (see "if user_id:" below);
    # guests just get the prediction back without it being persisted.
    user_id = get_jwt_identity()

    if 'image' not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files['image']

    is_valid, error_message = validate_image_file(file)
    if not is_valid:
        return jsonify({"error": "invalid_image", "message": error_message}), 400

    # Save temporarily to disk for model inference, stripping all EXIF/GPS metadata
    # and normalizing orientation, then hash the sanitized bytes for deduplication
    original_filename = secure_filename(file.filename or 'upload.jpg')
    extension = os.path.splitext(original_filename)[1] or '.jpg'
    temp_filename = f"{uuid.uuid4().hex}{extension}"
    temp_filepath = os.path.join(UPLOAD_FOLDER, temp_filename)
    image_hash = strip_metadata_and_save(file, temp_filepath)

    try:
        if not is_likely_dog(general_model, temp_filepath):
            return jsonify({
                "error": "no_dog_detected",
                "message": "This doesn't appear to be a photo of a dog. Please upload a clear photo of the affected area."
            }), 422

        location = (request.form.get('location') or '').strip() or None
        lat_raw = request.form.get('latitude')
        lng_raw = request.form.get('longitude')
        case_lat, case_lng, coord_err = validate_coordinates(lat_raw, lng_raw, required=False)
        if coord_err:
            return jsonify({"error": "invalid_coordinates", "message": coord_err}), 400

        if location:
            loc_lat, loc_lng, loc_err = parse_location_coordinates(location)
            if loc_err:
                return jsonify({"error": "invalid_coordinates", "message": loc_err}), 400
            if loc_lat is not None and loc_lng is not None and case_lat is None and case_lng is None:
                case_lat = loc_lat
                case_lng = loc_lng
                wording_addr = resolve_coordinates_to_address(case_lat, case_lng)
                if wording_addr:
                    location = wording_addr

        if not location and case_lat is not None and case_lng is not None:
            location = resolve_coordinates_to_address(case_lat, case_lng)

        result = predict_image(model, temp_filepath, class_means, cov_inv, use_tta=False)

        if result["status"] == "not_recognized":
            return jsonify({
                "error": "not_recognized",
                "message": result["message"],
                "ood_distance": result["ood_distance"],
            }), 422

        is_uncertain = result["status"] == "unable_to_classify"

        case_id = None
        if user_id:
            image_url = None
            storage_timed_out = False

            existing_case = Case.query.filter_by(image_hash=image_hash).first()
            if existing_case and is_authenticated_case_ref(existing_case.filename):
                image_url = existing_case.filename
            elif os.environ.get('CLOUDINARY_API_KEY') and os.environ.get('CLOUDINARY_CLOUD_NAME'):
                try:
                    with open(temp_filepath, 'rb') as f:
                        upload_result = cloudinary.uploader.upload(
                            f,
                            folder='pawcare/cases',
                            resource_type='image',
                            type='authenticated',
                            timeout=CLOUDINARY_TIMEOUT_SECONDS,
                        )
                    public_id = upload_result.get('public_id')
                    fmt = upload_result.get('format') or ''
                    if public_id:
                        image_url = format_authenticated_case_ref(public_id, fmt)
                except Exception as e:
                    storage_timed_out = _is_timeout_error(e)
                    logger.exception(f"[upload] Cloudinary upload exception: {e}")
            else:
                logger.error("[upload] Cloudinary credentials missing in environment")

            if not image_url:
                if storage_timed_out:
                    return jsonify({
                        "error": "image_storage_timeout",
                        "message": "Image storage timed out, please try again."
                    }), 504
                return jsonify({
                    "error": "image_storage_failed",
                    "message": "Image storage failed, please try again."
                }), 502

            valid_user = db.session.get(User, int(user_id)) if user_id else None
            is_admin_or_vet = require_verified_vet_or_admin() is not None
            try:
                reported_id = valid_user.id if valid_user else None

                new_case = Case(
                    filename=image_url,
                    image_hash=image_hash,
                    prediction=result["prediction"],
                    confidence=result["confidence"],
                    is_uncertain=is_uncertain,
                    location=location,
                    latitude=case_lat,
                    longitude=case_lng,
                    reported_by_id=reported_id,
                    model_version=MODEL_VERSION,
                    ood_distance=result.get("ood_distance"),
                )
                db.session.add(new_case)
                db.session.commit()
                case_id = new_case.id
            except Exception as db_err:
                db.session.rollback()
                print(f"[upload] Database save failed: {db_err}")
                return jsonify({
                    "error": "database_error",
                    "message": "Failed to record case data."
                }), 500
        else:
            valid_user = None
            is_admin_or_vet = False

        resp_payload = {
            "case_id": case_id,
            "prediction": result["prediction"],
            "confidence": round(result["confidence"], 3) if result["confidence"] is not None else None,
            "is_uncertain": is_uncertain,
            "is_ambiguous": result["is_ambiguous"],
            "second_prediction": result["second_prediction"],
            "second_confidence": round(result["second_confidence"], 3) if result["second_confidence"] else None,
            "message": result["message"],
        }
        if is_admin_or_vet:
            resp_payload["model_version"] = MODEL_VERSION
            resp_payload["ood_distance"] = result.get("ood_distance")
        return jsonify(resp_payload)
    except Exception as inference_err:
        logger.exception(f"[upload] Error during inference/processing: {inference_err}")
        return jsonify({"error": "processing_failed", "message": "Image analysis failed. Please try again."}), 500
    finally:
        if os.path.exists(temp_filepath):
            try:
                os.remove(temp_filepath)
            except Exception:
                pass


@cases_bp.route('/uploads/<path:filename>', methods=['GET'])
@cases_bp.route('/api/uploads/<path:filename>', methods=['GET'])
@jwt_required()
def serve_upload(filename):
    """Serve legacy local case photos only to the reporter, verified vets, or admins.

    Never redirects to external or Cloudinary URLs.
    """
    user = get_current_user_obj()
    if not user:
        return _apply_private_cache_headers(
            make_response(jsonify({"error": "unauthorized", "message": "Authentication required."}), 401)
        )

    parsed = urlparse(filename)
    if parsed.scheme or parsed.netloc:
        return _apply_private_cache_headers(
            make_response(jsonify({"error": "Not found"}), 404)
        )

    safe_filename = secure_filename(filename)
    if not safe_filename or safe_filename != filename:
        return _apply_private_cache_headers(
            make_response(jsonify({"error": "Not found"}), 404)
        )

    matching_cases = Case.query.filter_by(filename=safe_filename).all()
    if not matching_cases:
        return _apply_private_cache_headers(
            make_response(jsonify({"error": "Not found"}), 404)
        )

    is_privileged = require_verified_vet_or_admin() is not None
    owns_any = any(c.reported_by_id == user.id for c in matching_cases)
    if not is_privileged and not owns_any:
        return _apply_private_cache_headers(
            make_response(jsonify({"error": "You don't have access to this case"}), 403)
        )

    return _apply_private_cache_headers(send_from_directory(UPLOAD_FOLDER, safe_filename))


@cases_bp.route('/cases/<int:case_id>/image', methods=['GET'])
@cases_bp.route('/api/cases/<int:case_id>/image', methods=['GET'])
@jwt_required()
def get_case_image(case_id):
    """Authorize access to a case photo and redirect to a short-lived private download URL."""
    user = get_current_user_obj()
    if not user:
        return _apply_private_cache_headers(
            make_response(jsonify({"error": "unauthorized", "message": "Authentication required."}), 401)
        )

    case = db.session.get(Case, case_id)
    if not case or not case.filename:
        return _apply_private_cache_headers(
            make_response(jsonify({"error": "Case not found"}), 404)
        )

    is_privileged = require_verified_vet_or_admin() is not None
    if not is_privileged and case.reported_by_id != user.id:
        return _apply_private_cache_headers(
            make_response(jsonify({"error": "You don't have access to this case"}), 403)
        )

    stored_ref = case.filename
    parsed_auth = parse_authenticated_case_ref(stored_ref)
    if parsed_auth:
        public_id, fmt = parsed_auth
        expires_at = int(time.time()) + CASE_IMAGE_URL_TTL_SECONDS
        download_url = cloudinary.utils.private_download_url(
            public_id,
            fmt,
            resource_type='image',
            type='authenticated',
            attachment=False,
            expires_at=expires_at,
        )
        return _apply_private_cache_headers(redirect(download_url, code=302))

    # Temporary backwards compatibility for unmigrated legacy public Cloudinary URLs
    if is_safe_legacy_cloudinary_url(stored_ref):
        return _apply_private_cache_headers(redirect(stored_ref, code=302))

    # Legacy local filename stored without scheme/netloc
    parsed = urlparse(stored_ref)
    if not parsed.scheme and not parsed.netloc:
        safe_filename = secure_filename(stored_ref)
        if safe_filename and safe_filename == stored_ref:
            return _apply_private_cache_headers(send_from_directory(UPLOAD_FOLDER, safe_filename))

    return _apply_private_cache_headers(
        make_response(jsonify({"error": "Case image not found"}), 404)
    )


@cases_bp.route('/cases', methods=['GET'])
@cases_bp.route('/api/cases', methods=['GET'])
@jwt_required()
def get_cases():
    user = get_current_user_obj()
    if not user:
        return jsonify({"error": "unauthorized", "message": "Authentication required."}), 401

    is_admin_or_vet = require_verified_vet_or_admin() is not None
    if is_admin_or_vet:
        cases = Case.query.order_by(Case.created_at.desc()).all()
    else:
        cases = Case.query.filter_by(reported_by_id=user.id).order_by(Case.created_at.desc()).all()

    return jsonify([case.to_dict(include_internal=is_admin_or_vet) for case in cases])


@cases_bp.route('/cases/<int:case_id>', methods=['GET'])
@cases_bp.route('/api/cases/<int:case_id>', methods=['GET'])
@jwt_required()
def get_case(case_id):
    user = get_current_user_obj()
    if not user:
        return jsonify({"error": "unauthorized", "message": "Authentication required."}), 401

    case = db.session.get(Case, case_id)
    if not case:
        return jsonify({"error": "Case not found"}), 404

    is_admin_or_vet = require_verified_vet_or_admin() is not None
    if not is_admin_or_vet and case.reported_by_id != user.id:
        return jsonify({"error": "You don't have access to this case"}), 403

    return jsonify(case.to_dict(include_internal=is_admin_or_vet))


@cases_bp.route('/clusters', methods=['GET'])
@cases_bp.route('/api/clusters', methods=['GET'])
@jwt_required(optional=True)
def get_clusters():
    is_privileged = require_verified_vet_or_admin() is not None
    now = datetime.utcnow()
    cutoff = now - timedelta(days=TIME_WINDOW_DAYS)
    effective_label = func.coalesce(func.nullif(Case.vet_confirmed_label, ''), Case.prediction)
    candidate_cases = Case.query.filter(
        Case.created_at >= cutoff,
        or_(
            and_(Case.latitude.isnot(None), Case.longitude.isnot(None)),
            and_(Case.location.isnot(None), Case.location.like('%,%')),
        ),
        effective_label.isnot(None),
        effective_label != '',
        ~effective_label.in_(EXCLUDED_LABELS),
    ).all()
    cases_as_dicts = [{**c.to_dict(), 'image_hash': c.image_hash} for c in candidate_cases]
    clusters = detect_clusters(cases_as_dicts, now=now)

    deadline = time.monotonic() + CLUSTER_GEOCODE_BUDGET_SECONDS
    uncached_lookups = 0

    def _resolve_cluster_location(lat: float, lon: float) -> str | None:
        nonlocal uncached_lookups
        cached = get_cached_address(lat, lon)
        if cached:
            return cached
        if uncached_lookups >= CLUSTER_GEOCODE_MAX_UNCACHED or time.monotonic() >= deadline:
            return None
        uncached_lookups += 1
        with geocode_deadline(deadline):
            return resolve_coordinates_to_address(lat, lon)

    if is_privileged:
        for cl in clusters:
            if not cl.get("location_name") and cl.get("center_lat") is not None and cl.get("center_lon") is not None:
                resolved = _resolve_cluster_location(cl["center_lat"], cl["center_lon"])
                cl["location_name"] = resolved or _format_coarse_location(cl["center_lat"], cl["center_lon"])
        response_data = clusters
    else:
        response_data = []
        for cl in clusters:
            rounded_lat = round(cl["center_lat"], 2) if cl.get("center_lat") is not None else None
            rounded_lon = round(cl["center_lon"], 2) if cl.get("center_lon") is not None else None
            public_cluster = {
                "disease": cl["disease"],
                "case_count": cl["case_count"],
                "center_lat": rounded_lat,
                "center_lon": rounded_lon,
                "weighted_score": cl["weighted_score"],
                "vet_confirmed_count": cl["vet_confirmed_count"],
                "cluster_type": cl["cluster_type"],
                "title": cl["title"],
                "confidence_level": cl["confidence_level"],
            }
            raw_location = cl.get("location_name")
            if raw_location:
                coarse_location = _to_public_location_name(raw_location)
                if coarse_location:
                    public_cluster["location_name"] = coarse_location
            elif rounded_lat is not None and rounded_lon is not None:
                resolved = _resolve_cluster_location(rounded_lat, rounded_lon)
                coarse_location = _to_public_location_name(resolved) if resolved else _format_coarse_location(rounded_lat, rounded_lon)
                if coarse_location:
                    public_cluster["location_name"] = coarse_location
            response_data.append(public_cluster)

    resp = make_response(jsonify(response_data))
    resp.headers["Cache-Control"] = "private, no-store"
    resp.vary.add("Cookie")
    resp.vary.add("Authorization")
    return resp


@cases_bp.route('/cases/<int:case_id>/status', methods=['PATCH'])
@cases_bp.route('/api/cases/<int:case_id>/status', methods=['PATCH'])
@jwt_required()
def update_case_status(case_id):
    user = require_verified_vet_or_admin()
    if not user:
        return jsonify({"error": "Only verified veterinarians or admins can update case status"}), 403

    case = db.session.get(Case, case_id)
    if not case:
        return jsonify({"error": "Case not found"}), 404

    data = request.json or {}
    new_status = data.get('status')
    vet_label = data.get('vet_confirmed_label')

    VALID_STATUSES = ['pending', 'vet_confirmed', 'resolved']
    if new_status and new_status not in VALID_STATUSES:
        return jsonify({"error": "Invalid status"}), 400

    VALID_DISEASES = ['Dermatitis', 'Fungal_infections', 'Healthy', 'Hypersensitivity', 'demodicosis', 'ringworm']
    if vet_label and vet_label not in VALID_DISEASES:
        return jsonify({"error": "Invalid disease label"}), 400

    if new_status:
        case.status = new_status
    elif vet_label:
        case.status = 'vet_confirmed'

    if vet_label:
        case.vet_confirmed_label = vet_label
        case.reviewed_by_id = user.id

    db.session.commit()
    return jsonify(case.to_dict(include_internal=True))
