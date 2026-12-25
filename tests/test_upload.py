from io import BytesIO
from fractions import Fraction
import hashlib
from unittest.mock import patch
from PIL import Image

from extensions import db
from models import Case
from ml import MODEL_VERSION


def _fake_result(status, prediction=None, confidence=None, ood_distance=10.0):
    return {
        "status": status,
        "message": f"mock message for {status}",
        "ood_distance": ood_distance,
        "prediction": prediction,
        "confidence": confidence,
        "is_ambiguous": False,
        "second_prediction": None,
        "second_confidence": None,
    }


def test_upload_rejects_non_dog_image(client, valid_jpeg_bytes):
    with patch('routes.cases.is_likely_dog', return_value=False):
        resp = client.post('/upload', data={
            'image': (BytesIO(valid_jpeg_bytes), 'test.jpg'),
        }, content_type='multipart/form-data')
    assert resp.status_code == 422
    assert resp.get_json()['error'] == 'no_dog_detected'


def test_upload_not_recognized_ood(client, valid_jpeg_bytes):
    with patch('routes.cases.is_likely_dog', return_value=True), \
         patch('routes.cases.predict_image', return_value=_fake_result("not_recognized", ood_distance=99.9)):
        resp = client.post('/upload', data={
            'image': (BytesIO(valid_jpeg_bytes), 'test.jpg'),
        }, content_type='multipart/form-data')
    assert resp.status_code == 422
    body = resp.get_json()
    assert body['error'] == 'not_recognized'
    assert body['ood_distance'] == 99.9


def test_upload_unable_to_classify_guest_not_saved(client, valid_jpeg_bytes):
    with patch('routes.cases.is_likely_dog', return_value=True), \
         patch('routes.cases.predict_image', return_value=_fake_result(
             "unable_to_classify", prediction=None, confidence=0.4)):
        resp = client.post('/upload', data={
            'image': (BytesIO(valid_jpeg_bytes), 'test.jpg'),
        }, content_type='multipart/form-data')
    assert resp.status_code == 200
    body = resp.get_json()
    assert body['is_uncertain'] is True
    assert body['case_id'] is None  # guest — nothing persisted


def test_upload_possible_condition_logged_in_saves_case(client, valid_jpeg_bytes, login):
    csrf_token = login()
    fake_result = _fake_result("possible_condition", prediction="ringworm", confidence=0.91)

    with patch('routes.cases.is_likely_dog', return_value=True), \
         patch('routes.cases.predict_image', return_value=fake_result), \
         patch('cloudinary.uploader.upload', return_value={'public_id': 'pawcare/cases/img1', 'format': 'jpg'}):
        resp = client.post('/upload', data={
            'image': (BytesIO(valid_jpeg_bytes), 'test.jpg'),
        }, content_type='multipart/form-data', headers={'X-CSRF-TOKEN': csrf_token})

    assert resp.status_code == 200
    body = resp.get_json()
    assert body['is_uncertain'] is False
    assert body['prediction'] == 'ringworm'
    assert body['case_id'] is not None


def test_upload_requires_image_field(client):
    resp = client.post('/upload', data={}, content_type='multipart/form-data')
    assert resp.status_code == 400
    assert resp.get_json()['error'] == 'No image uploaded'


def test_upload_rate_limited_after_twenty(client, valid_jpeg_bytes):
    with patch('routes.cases.is_likely_dog', return_value=True), \
         patch('routes.cases.predict_image', return_value=_fake_result(
             "unable_to_classify", prediction=None, confidence=0.4)):
        last_status = None
        for _ in range(21):
            resp = client.post('/upload', data={
                'image': (BytesIO(valid_jpeg_bytes), 'test.jpg'),
            }, content_type='multipart/form-data')
            last_status = resp.status_code
    assert last_status == 429


def test_upload_inference_failure_returns_generic_message_and_logs(client, valid_jpeg_bytes, caplog):
    sensitive_detail = "internal db connection failure with secret key xyz123"
    with patch('routes.cases.is_likely_dog', return_value=True), \
         patch('routes.cases.predict_image', side_effect=RuntimeError(sensitive_detail)):
        with caplog.at_level("ERROR"):
            resp = client.post('/upload', data={
                'image': (BytesIO(valid_jpeg_bytes), 'test.jpg'),
            }, content_type='multipart/form-data')

    assert resp.status_code == 500
    body = resp.get_json()
    assert body['error'] == 'processing_failed'
    assert body['message'] == 'Image analysis failed. Please try again.'
    # Ensure raw internal details are never leaked to clients
    assert sensitive_detail not in resp.get_data(as_text=True)
    # Ensure traceback/details were captured server-side in logs
    assert sensitive_detail in caplog.text


def test_case_traceability_saved_and_gated_by_role(client, valid_jpeg_bytes, make_user):
    # 1. Regular user uploads an image
    make_user(username='regular_user', password='pass1234', role='user')
    login_resp = client.post('/auth/login', json={"username": "regular_user", "password": "pass1234"})
    csrf_token = login_resp.get_json()['csrf_token']

    fake_result = _fake_result("possible_condition", prediction="ringworm", confidence=0.91, ood_distance=12.34)
    with patch('routes.cases.is_likely_dog', return_value=True), \
         patch('routes.cases.predict_image', return_value=fake_result), \
         patch('cloudinary.uploader.upload', return_value={'public_id': 'pawcare/cases/img1', 'format': 'jpg'}):
        resp = client.post('/upload', data={
            'image': (BytesIO(valid_jpeg_bytes), 'test.jpg'),
        }, content_type='multipart/form-data', headers={'X-CSRF-TOKEN': csrf_token})

    assert resp.status_code == 200
    upload_body = resp.get_json()
    case_id = upload_body['case_id']
    # Regular user response must NOT contain traceability internals
    assert 'model_version' not in upload_body
    assert 'ood_distance' not in upload_body

    # Database record must store both model_version and ood_distance
    case = db.session.get(Case, case_id)
    assert case.model_version == MODEL_VERSION
    assert case.ood_distance == 12.34

    # Regular user GET /cases and GET /cases/<id> must NOT include model_version or ood_distance
    cases_resp = client.get('/cases')
    assert cases_resp.status_code == 200
    user_cases = cases_resp.get_json()
    assert len(user_cases) == 1
    assert 'model_version' not in user_cases[0]
    assert 'ood_distance' not in user_cases[0]

    case_resp = client.get(f'/cases/{case_id}')
    assert case_resp.status_code == 200
    assert 'model_version' not in case_resp.get_json()
    assert 'ood_distance' not in case_resp.get_json()

    # 2. Vet user logs in
    make_user(username='dr_vet', password='pass1234', role='vet', is_verified=True)
    vet_login_resp = client.post('/auth/login', json={"username": "dr_vet", "password": "pass1234"})
    vet_csrf = vet_login_resp.get_json()['csrf_token']

    # Vet GET /cases and GET /cases/<id> MUST include model_version and ood_distance
    vet_cases_resp = client.get('/cases')
    assert vet_cases_resp.status_code == 200
    vet_cases = vet_cases_resp.get_json()
    assert len(vet_cases) == 1
    assert vet_cases[0]['model_version'] == MODEL_VERSION
    assert vet_cases[0]['ood_distance'] == 12.34

    vet_case_resp = client.get(f'/cases/{case_id}')
    assert vet_case_resp.status_code == 200
    vet_case_data = vet_case_resp.get_json()
    assert vet_case_data['model_version'] == MODEL_VERSION
    assert vet_case_data['ood_distance'] == 12.34

    # Vet PATCH /cases/<id>/status returns traceability fields
    patch_resp = client.patch(f'/cases/{case_id}/status', json={
        "status": "resolved",
        "vet_confirmed_label": "ringworm",
    }, headers={'X-CSRF-TOKEN': vet_csrf})
    assert patch_resp.status_code == 200
    assert patch_resp.get_json()['model_version'] == MODEL_VERSION
    assert patch_resp.get_json()['ood_distance'] == 12.34

    # Vet /upload returns traceability fields directly in upload response
    with patch('routes.cases.is_likely_dog', return_value=True), \
         patch('routes.cases.predict_image', return_value=fake_result), \
         patch('cloudinary.uploader.upload', return_value={'public_id': 'pawcare/cases/img2', 'format': 'jpg'}):
        vet_upload_resp = client.post('/upload', data={
            'image': (BytesIO(valid_jpeg_bytes), 'vet_upload.jpg'),
        }, content_type='multipart/form-data', headers={'X-CSRF-TOKEN': vet_csrf})
    assert vet_upload_resp.status_code == 200
    vet_upload_body = vet_upload_resp.get_json()
    assert vet_upload_body['model_version'] == MODEL_VERSION
    assert vet_upload_body['ood_distance'] == 12.34


def test_upload_strips_exif_and_gps_metadata(client, login):
    csrf_token = login()

    # 1. Create an image with EXIF orientation (6: rotate 90 CW) and GPS metadata (tag 0x8825)
    img = Image.new('RGB', (120, 80), color=(180, 200, 220))
    exif = img.getexif()
    exif[0x0112] = 6  # Orientation
    gps_ifd = exif.get_ifd(0x8825)
    gps_ifd[1] = 'N'
    gps_ifd[2] = (Fraction(12, 1), Fraction(34, 1), Fraction(56, 1))
    gps_ifd[3] = 'E'
    gps_ifd[4] = (Fraction(77, 1), Fraction(12, 1), Fraction(34, 1))

    raw_buf = BytesIO()
    img.save(raw_buf, format='JPEG', exif=exif)
    raw_bytes = raw_buf.getvalue()
    raw_hash = hashlib.sha256(raw_bytes).hexdigest()

    # Verify input has EXIF and GPS before upload
    check_in = Image.open(BytesIO(raw_bytes))
    assert 0x0112 in check_in.getexif()
    assert len(check_in.getexif().get_ifd(0x8825)) > 0
    assert check_in.size == (120, 80)

    uploaded_files_payload = {}

    def mock_cloudinary_upload(file_obj, **kwargs):
        # Read the payload that is actually sent to Cloudinary
        if hasattr(file_obj, 'seek') and hasattr(file_obj, 'read'):
            file_obj.seek(0)
            uploaded_files_payload['bytes'] = file_obj.read()
        else:
            with open(file_obj, 'rb') as f:
                uploaded_files_payload['bytes'] = f.read()
        return {'public_id': 'pawcare/cases/sanitized', 'format': 'jpg'}

    fake_result = _fake_result("possible_condition", prediction="mange", confidence=0.88, ood_distance=8.5)

    with patch('routes.cases.is_likely_dog', return_value=True), \
         patch('routes.cases.predict_image', return_value=fake_result), \
         patch('cloudinary.uploader.upload', side_effect=mock_cloudinary_upload):
        resp = client.post('/upload', data={
            'image': (BytesIO(raw_bytes), 'dog_with_gps.jpg'),
        }, content_type='multipart/form-data', headers={'X-CSRF-TOKEN': csrf_token})

    assert resp.status_code == 200
    case_id = resp.get_json()['case_id']

    # 2. Check the payload delivered to Cloudinary
    uploaded_bytes = uploaded_files_payload['bytes']
    with Image.open(BytesIO(uploaded_bytes)) as sanitized_img:
        # Exif is completely stripped
        assert len(sanitized_img.getexif()) == 0
        assert len(sanitized_img.getexif().get_ifd(0x8825)) == 0
        # Orientation is transposed physically: (120, 80) rotated 90 CW becomes (80, 120)
        assert sanitized_img.size == (80, 120)

    # 3. Check duplicate detection hash behavior:
    # Hash is computed on stripped bytes, so it differs from raw input bytes containing EXIF/GPS
    expected_stripped_hash = hashlib.sha256(uploaded_bytes).hexdigest()
    assert expected_stripped_hash != raw_hash

    case = db.session.get(Case, case_id)
    assert case.image_hash == expected_stripped_hash
    assert case.image_hash != raw_hash


def test_upload_passes_explicit_timeout_to_cloudinary(client, valid_jpeg_bytes, login):
    from config import CLOUDINARY_TIMEOUT_SECONDS

    csrf_token = login(username='timeout_ok_user')
    fake_result = _fake_result("possible_condition", prediction="ringworm", confidence=0.9)

    with patch('routes.cases.is_likely_dog', return_value=True), \
         patch('routes.cases.predict_image', return_value=fake_result), \
         patch('cloudinary.uploader.upload', return_value={'public_id': 'pawcare/cases/t1', 'format': 'jpg'}) as mock_upload:
        resp = client.post('/upload', data={
            'image': (BytesIO(valid_jpeg_bytes), 'dog.jpg'),
        }, content_type='multipart/form-data', headers={'X-CSRF-TOKEN': csrf_token})

    assert resp.status_code == 200
    assert mock_upload.call_count == 1
    assert mock_upload.call_args.kwargs['timeout'] == CLOUDINARY_TIMEOUT_SECONDS


def test_upload_cloudinary_timeout_returns_504_and_saves_no_case(client, db, valid_jpeg_bytes, login):
    from cloudinary.exceptions import Error as CloudinaryError

    csrf_token = login(username='timeout_fail_user')
    fake_result = _fake_result("possible_condition", prediction="ringworm", confidence=0.9)

    with patch('routes.cases.is_likely_dog', return_value=True), \
         patch('routes.cases.predict_image', return_value=fake_result), \
         patch('cloudinary.uploader.upload', side_effect=CloudinaryError("Unexpected error - ReadTimeoutError('timed out')")):
        resp = client.post('/upload', data={
            'image': (BytesIO(valid_jpeg_bytes), 'dog.jpg'),
        }, content_type='multipart/form-data', headers={'X-CSRF-TOKEN': csrf_token})

    assert resp.status_code == 504
    body = resp.get_json()
    assert body['error'] == 'image_storage_timeout'
    assert 'ReadTimeoutError' not in resp.get_data(as_text=True)
    assert Case.query.count() == 0


def test_pet_create_cloudinary_timeout_returns_504_and_saves_no_pet(client, db, make_user, valid_jpeg_bytes):
    from cloudinary.exceptions import Error as CloudinaryError
    from config import CLOUDINARY_TIMEOUT_SECONDS
    from models import Pet

    make_user(username='pet_timeout_admin', role='admin', is_verified=True)
    login_resp = client.post('/auth/login', json={'username': 'pet_timeout_admin', 'password': 'pass1234'})
    csrf_token = login_resp.get_json()['csrf_token']

    with patch('cloudinary.uploader.upload', side_effect=CloudinaryError("Socket error: timeout('timed out')")) as mock_upload:
        resp = client.post('/pets', data={
            'name': 'Rex',
            'image': (BytesIO(valid_jpeg_bytes), 'pet.jpg'),
        }, content_type='multipart/form-data', headers={'X-CSRF-TOKEN': csrf_token})

    assert resp.status_code == 504
    assert resp.get_json()['error'] == 'image_storage_timeout'
    assert mock_upload.call_args.kwargs['timeout'] == CLOUDINARY_TIMEOUT_SECONDS
    assert Pet.query.count() == 0