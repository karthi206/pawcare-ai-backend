import os
import sys
import threading

import click
import cloudinary
from flask import Flask, jsonify, make_response
from flask_cors import CORS
from flask_jwt_extended.exceptions import (
    CSRFError,
    FreshTokenRequired,
    InvalidHeaderError,
    InvalidQueryParamError,
    JWTDecodeError,
    JWTExtendedException,
    NoAuthorizationError,
    RevokedTokenError,
    UserLookupError,
    WrongTokenError,
)
from jwt.exceptions import (
    DecodeError,
    ExpiredSignatureError,
    InvalidTokenError,
    PyJWTError,
)
from werkzeug.middleware.proxy_fix import ProxyFix

from config import Config, UPLOAD_FOLDER, require_database_url, require_jwt_secret
from extensions import db, jwt, limiter
from models import TokenBlocklist

_READINESS_DB_TIMEOUT_SECONDS = 2.0


def _no_store_json(payload, status_code):
    resp = make_response(jsonify(payload), status_code)
    resp.headers["Cache-Control"] = "no-store"
    return resp


def _is_database_ready(logger, timeout_seconds=None):
    if timeout_seconds is None:
        timeout_seconds = _READINESS_DB_TIMEOUT_SECONDS
    try:
        engine = db.engine
        is_postgres = engine.dialect.name == "postgresql"
    except Exception as exc:
        logger.warning("Readiness DB engine check failed: %s", exc.__class__.__name__)
        return False

    result = {"ok": False}
    done = threading.Event()

    def _ping():
        try:
            with engine.connect() as conn:
                if is_postgres:
                    conn.execute(db.text("SET LOCAL statement_timeout = 2000"))
                conn.execute(db.text("SELECT 1"))
                conn.rollback()
            result["ok"] = True
        except Exception as exc:
            logger.warning("Readiness DB ping failed: %s", exc.__class__.__name__)
        finally:
            done.set()

    worker = threading.Thread(target=_ping, daemon=True)
    worker.start()
    if not done.wait(timeout=timeout_seconds):
        logger.warning("Readiness DB ping timed out")
        return False
    return result["ok"]


def _are_models_ready(logger):
    ml_mod = sys.modules.get("ml")
    if ml_mod is None:
        logger.warning("Readiness model check failed: module not loaded")
        return False
    try:
        disease_model = getattr(ml_mod, "model", None)
        general_model = getattr(ml_mod, "general_model", None)
        class_means = getattr(ml_mod, "class_means", None)
        cov_inv = getattr(ml_mod, "cov_inv", None)
        if disease_model is None or general_model is None:
            return False
        if not disease_model.get_inputs() or not disease_model.get_outputs():
            return False
        if not general_model.get_inputs() or not general_model.get_outputs():
            return False
        if class_means is None or cov_inv is None:
            return False
        if getattr(class_means, "size", 0) == 0 or getattr(cov_inv, "size", 0) == 0:
            return False
        return True
    except Exception as exc:
        logger.warning("Readiness model check failed: %s", exc.__class__.__name__)
        return False


def create_app(test_config=None):
    """Build and configure the Flask app without database or seeding side effects."""
    if test_config is None:
        require_jwt_secret()
        require_database_url()

    cloudinary.config(
        cloud_name=os.environ.get("CLOUDINARY_CLOUD_NAME"),
        api_key=os.environ.get("CLOUDINARY_API_KEY"),
        api_secret=os.environ.get("CLOUDINARY_API_SECRET"),
    )

    flask_app = Flask(__name__)
    flask_app.config.from_object(Config)
    if test_config:
        flask_app.config.update(test_config)
        if not flask_app.config.get("JWT_SECRET_KEY"):
            raise RuntimeError("JWT_SECRET_KEY is not set.")
        if not flask_app.config.get("SQLALCHEMY_DATABASE_URI"):
            raise RuntimeError("DATABASE_URL is not set.")

    # Reverse-proxy IP fix (Vercel/Render)
    raw_hops = os.environ.get("TRUST_PROXY_HOPS", "1")
    try:
        hops = int(raw_hops)
        if hops < 0:
            raise ValueError("must be non-negative")
    except (ValueError, TypeError) as err:
        raise RuntimeError(
            f"TRUST_PROXY_HOPS='{raw_hops}' is invalid: {err}. "
            "Set it to a non-negative integer (default 1 for Vercel/Render)."
        ) from err

    flask_app.wsgi_app = ProxyFix(flask_app.wsgi_app, x_for=hops, x_proto=1, x_host=1)

    CORS(flask_app, origins=flask_app.config["CORS_ORIGINS"], supports_credentials=True)

    db.init_app(flask_app)
    jwt.init_app(flask_app)
    limiter.init_app(flask_app)

    os.makedirs(UPLOAD_FOLDER, exist_ok=True)

    # --- JWT loader callbacks ---
    @jwt.unauthorized_loader
    def custom_unauthorized_response(err_str):
        return jsonify({"error": "unauthorized", "message": err_str or "Missing or invalid authorization token."}), 401

    @jwt.invalid_token_loader
    def custom_invalid_token_response(err_str):
        return jsonify({"error": "invalid_token", "message": err_str or "Invalid token."}), 401

    @jwt.expired_token_loader
    def custom_expired_token_response(jwt_header=None, jwt_payload=None):
        return jsonify({"error": "token_expired", "message": "Session expired. Please log in again."}), 401

    @jwt.needs_fresh_token_loader
    def custom_needs_fresh_token_response(jwt_header=None, jwt_payload=None):
        return jsonify({"error": "fresh_token_required", "message": "Fresh token required. Please log in again."}), 401

    @jwt.token_in_blocklist_loader
    def check_if_token_is_revoked(jwt_header, jwt_payload):
        jti = jwt_payload.get("jti")
        if not jti:
            return True
        try:
            token = db.session.query(TokenBlocklist.id).filter_by(jti=jti).scalar()
            return token is not None
        except Exception as exc:
            flask_app.logger.error("Database check failed in token_in_blocklist_loader; failing closed: %s", exc)
            return True

    @jwt.revoked_token_loader
    def custom_revoked_token_response(jwt_header=None, jwt_payload=None):
        return jsonify({"error": "token_revoked", "message": "Token has been revoked. Please log in again."}), 401

    @jwt.token_verification_failed_loader
    def custom_token_verification_failed_response(jwt_header=None, jwt_payload=None):
        return jsonify({"error": "token_verification_failed", "message": "User claims verification failed."}), 400

    @jwt.user_lookup_error_loader
    def custom_user_lookup_error_response(jwt_header=None, jwt_payload=None):
        return jsonify({"error": "user_lookup_failed", "message": "User associated with token not found."}), 401

    # --- Global exception handlers ---
    @flask_app.errorhandler(ExpiredSignatureError)
    def handle_expired_signature_error(e):
        return jsonify({"error": "token_expired", "message": "Session expired. Please log in again."}), 401

    @flask_app.errorhandler(CSRFError)
    def handle_csrf_error(e):
        return jsonify({"error": "csrf_error", "message": str(e) or "CSRF token validation failed."}), 401

    @flask_app.errorhandler(NoAuthorizationError)
    def handle_no_authorization_error(e):
        return jsonify({"error": "unauthorized", "message": str(e) or "Authorization required."}), 401

    @flask_app.errorhandler(InvalidTokenError)
    @flask_app.errorhandler(DecodeError)
    @flask_app.errorhandler(JWTDecodeError)
    @flask_app.errorhandler(InvalidHeaderError)
    @flask_app.errorhandler(InvalidQueryParamError)
    @flask_app.errorhandler(WrongTokenError)
    def handle_invalid_token_error(e):
        return jsonify({"error": "invalid_token", "message": str(e) or "Invalid token."}), 401

    @flask_app.errorhandler(RevokedTokenError)
    def handle_revoked_token_error(e):
        return jsonify({"error": "token_revoked", "message": "Token has been revoked. Please log in again."}), 401

    @flask_app.errorhandler(FreshTokenRequired)
    def handle_fresh_token_error(e):
        return jsonify({"error": "fresh_token_required", "message": "Fresh token required. Please log in again."}), 401

    @flask_app.errorhandler(UserLookupError)
    def handle_user_lookup_error(e):
        return jsonify({"error": "user_lookup_failed", "message": str(e) or "User lookup failed."}), 401

    @flask_app.errorhandler(JWTExtendedException)
    def handle_jwt_extended_exception(e):
        return jsonify({"error": "invalid_token", "message": str(e) or "Token validation failed."}), 401

    @flask_app.errorhandler(PyJWTError)
    def handle_pyjwt_error(e):
        return jsonify({"error": "invalid_token", "message": str(e) or "Token decoding failed."}), 401

    @flask_app.errorhandler(500)
    def handle_500_error(error):
        return jsonify({"error": "internal_server_error", "message": "An internal server error occurred."}), 500

    # --- Blueprints ---
    from routes.admin import admin_bp
    from routes.auth import auth_bp
    from routes.cases import cases_bp
    from routes.geocode import geocode_bp
    from routes.ngos import ngos_bp
    from routes.pets import pets_bp

    flask_app.register_blueprint(auth_bp)
    flask_app.register_blueprint(cases_bp)
    flask_app.register_blueprint(ngos_bp)
    flask_app.register_blueprint(pets_bp)
    flask_app.register_blueprint(admin_bp)
    flask_app.register_blueprint(geocode_bp)

    @flask_app.route("/")
    def home():
        return "PawCare AI backend is running!"

    @flask_app.route("/health", methods=["GET"])
    @flask_app.route("/api/health", methods=["GET"])
    @limiter.exempt
    def health():
        return _no_store_json({"status": "ok"}, 200)

    @flask_app.route("/ready", methods=["GET"])
    @flask_app.route("/api/ready", methods=["GET"])
    @limiter.exempt
    def ready():
        if _is_database_ready(flask_app.logger) and _are_models_ready(flask_app.logger):
            return _no_store_json({"status": "ready"}, 200)
        return _no_store_json({"status": "unavailable"}, 503)

    # --- Explicit CLI commands (no automatic DB writes or seeding at startup) ---
    @flask_app.cli.command("seed-admin")
    def seed_admin_command():
        """Idempotently create or synchronize the fixed admin account from env."""
        from startup import seed_fixed_admin

        action = seed_fixed_admin(db)
        click.echo(f"Admin account {action}.")

    return flask_app


# Gunicorn entry point (app:app). Does not create tables, migrate, or seed users.
app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
