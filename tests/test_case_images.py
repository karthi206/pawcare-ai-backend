import os
import subprocess
import sys
import time
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from config import UPLOAD_FOLDER
from migrate_case_images import migrate_case_images, main as migrate_main
from models import Case, User, db as flask_db
from utils.case_media import (
    AUTH_CASE_PREFIX,
    extract_legacy_cloudinary_public_id,
    format_authenticated_case_ref,
)


_LOGIN_COUNTER = 0


def _login(client, username, password='pass1234'):
    global _LOGIN_COUNTER
    _LOGIN_COUNTER += 1
    ip = f'10.99.{(_LOGIN_COUNTER // 200) % 250}.{(_LOGIN_COUNTER % 200) + 1}'
    resp = client.post(
        '/auth/login',
        json={'username': username, 'password': password},
        headers={'X-Forwarded-For': ip},
    )
    assert resp.status_code == 200
    return resp.get_json()['csrf_token']


def _assert_private_cache(resp):
    cache_control = resp.headers.get('Cache-Control', '')
    assert 'private' in cache_control
    assert 'no-store' in cache_control
    vary_tokens = {v.strip().lower() for v in resp.headers.get('Vary', '').split(',') if v.strip()}
    assert 'cookie' in vary_tokens
    assert 'authorization' in vary_tokens


def _create_case(db, owner_id, filename, image_hash=None, vet_label=None):
    case = Case(
        filename=filename,
        prediction='ringworm',
        confidence=0.92,
        is_uncertain=False,
        reported_by_id=owner_id,
        image_hash=image_hash,
        vet_confirmed_label=vet_label,
        model_version='v2.0',
        ood_distance=10.5,
    )
    db.session.add(case)
    db.session.commit()
    return case


def _fake_upload_image(client, valid_jpeg_bytes, csrf_token, upload_mock):
    fake_result = {
        'status': 'possible_condition',
        'message': 'mock message',
        'ood_distance': 11.2,
        'prediction': 'ringworm',
        'confidence': 0.9,
        'is_ambiguous': False,
        'second_prediction': None,
        'second_confidence': None,
    }
    with patch('routes.cases.is_likely_dog', return_value=True), \
         patch('routes.cases.predict_image', return_value=fake_result), \
         patch('cloudinary.uploader.upload', upload_mock):
        return client.post(
            '/upload',
            data={'image': (BytesIO(valid_jpeg_bytes), 'dog.jpg')},
            content_type='multipart/form-data',
            headers={'X-CSRF-TOKEN': csrf_token},
        )


def test_upload_uses_authenticated_type_and_hides_raw_ref_in_apis(client, db, make_user, valid_jpeg_bytes):
    owner = make_user(username='img_owner', role='user')
    admin = make_user(username='img_admin', role='admin', is_verified=True)

    mock_upload = MagicMock(return_value={'public_id': 'pawcare/cases/secret_id_1', 'format': 'jpg'})
    csrf = _login(client, owner.username)
    resp = _fake_upload_image(client, valid_jpeg_bytes, csrf, mock_upload)
    assert resp.status_code == 200
    case_id = resp.get_json()['case_id']

    # Confirm Cloudinary called with authenticated delivery type
    _, kwargs = mock_upload.call_args
    assert kwargs['type'] == 'authenticated'
    assert kwargs['resource_type'] == 'image'
    assert kwargs['folder'] == 'pawcare/cases'

    saved = db.session.get(Case, case_id)
    assert saved.filename == format_authenticated_case_ref('pawcare/cases/secret_id_1', 'jpg')

    # List and detail endpoints must not expose raw filename or asset ref
    list_body = client.get('/cases').get_json()
    assert list_body[0]['image_url'] == f'/cases/{case_id}/image'
    assert 'filename' not in list_body[0]
    assert 'secret_id_1' not in str(list_body)
    assert AUTH_CASE_PREFIX not in str(list_body)

    detail_body = client.get(f'/cases/{case_id}').get_json()
    assert detail_body['image_url'] == f'/cases/{case_id}/image'
    assert 'filename' not in detail_body
    assert 'secret_id_1' not in str(detail_body)

    # Admin status patch and export-corrections must also hide raw ref
    admin_csrf = _login(client, admin.username)
    patch_body = client.patch(
        f'/cases/{case_id}/status',
        json={'status': 'vet_confirmed', 'vet_confirmed_label': 'ringworm'},
        headers={'X-CSRF-TOKEN': admin_csrf},
    ).get_json()
    assert patch_body['image_url'] == f'/cases/{case_id}/image'
    assert 'filename' not in patch_body
    assert 'secret_id_1' not in str(patch_body)

    export_body = client.get('/admin/export-corrections').get_json()
    assert export_body['cases'][0]['image_url'] == f'/cases/{case_id}/image'
    assert 'secret_id_1' not in str(export_body)


def test_case_image_auth_matrix_all_roles_and_expiring_private_download_url(client, db, make_user):
    owner = make_user(username='owner_m', role='user')
    other = make_user(username='other_m', role='user')
    unverified_vet = make_user(username='vet_uv_m', role='vet', is_verified=False)
    pending_reject_vet = make_user(username='vet_rj_m', role='vet', is_verified=False)
    verified_vet = make_user(username='vet_ok_m', role='vet', is_verified=True)
    revoked_vet = make_user(username='vet_rev_m', role='vet', is_verified=True)
    admin = make_user(username='admin_m', role='admin', is_verified=True)

    auth_ref = format_authenticated_case_ref('pawcare/cases/private_abc', 'jpg')
    case = _create_case(db, owner.id, auth_ref)

    # Unauthenticated -> 401
    assert client.get(f'/cases/{case.id}/image', follow_redirects=False).status_code == 401

    # Admin rejects pending_reject_vet
    admin_csrf = _login(client, admin.username)
    assert client.post(
        f'/admin/vets/{pending_reject_vet.id}/reject',
        headers={'X-CSRF-TOKEN': admin_csrf},
    ).status_code == 200

    # Allowed roles: reporter, verified vet, admin
    signed_url = 'https://api.cloudinary.com/v1_1/test/image/download?signature=mock'
    for username in (owner.username, verified_vet.username, admin.username):
        _login(client, username)
        before = int(time.time())
        with patch('cloudinary.utils.private_download_url', return_value=signed_url) as mock_dl:
            resp = client.get(f'/cases/{case.id}/image', follow_redirects=False)
        after = int(time.time())

        assert resp.status_code == 302
        assert resp.headers['Location'] == signed_url
        _assert_private_cache(resp)

        args, kwargs = mock_dl.call_args
        assert args == ('pawcare/cases/private_abc', 'jpg')
        assert kwargs['type'] == 'authenticated'
        assert kwargs['resource_type'] == 'image'
        assert kwargs['attachment'] is False
        assert before + 290 <= kwargs['expires_at'] <= after + 310

    # Denied roles: other normal user, unverified vet, rejected vet
    for username in (other.username, unverified_vet.username, pending_reject_vet.username):
        _login(client, username)
        resp = client.get(f'/cases/{case.id}/image', follow_redirects=False)
        assert resp.status_code == 403
        _assert_private_cache(resp)

    # Revoked vet loses access immediately even with existing JWT
    _login(client, revoked_vet.username)
    with patch('cloudinary.utils.private_download_url', return_value=signed_url):
        assert client.get(f'/cases/{case.id}/image', follow_redirects=False).status_code == 302

    db_rev = db.session.get(User, revoked_vet.id)
    db_rev.is_verified = False
    db.session.commit()

    denied = client.get(f'/cases/{case.id}/image', follow_redirects=False)
    assert denied.status_code == 403
    _assert_private_cache(denied)

    # Unverified vet can still access their own case image
    own_case = _create_case(db, unverified_vet.id, format_authenticated_case_ref('pawcare/cases/uv_own', 'png'))
    _login(client, unverified_vet.username)
    with patch('cloudinary.utils.private_download_url', return_value=signed_url) as mock_dl:
        own_resp = client.get(f'/cases/{own_case.id}/image', follow_redirects=False)
    assert own_resp.status_code == 302
    assert mock_dl.call_args.args == ('pawcare/cases/uv_own', 'png')


def test_shared_authenticated_image_is_isolated_per_case_and_never_reuses_legacy_public(
    client, db, make_user, valid_jpeg_bytes
):
    alice = make_user(username='alice_sh', role='user')
    bob = make_user(username='bob_sh', role='user')

    # Alice uploads first -> authenticated ref
    mock_first = MagicMock(return_value={'public_id': 'pawcare/cases/shared_auth', 'format': 'jpg'})
    alice_csrf = _login(client, alice.username)
    r1 = _fake_upload_image(client, valid_jpeg_bytes, alice_csrf, mock_first)
    assert r1.status_code == 200
    alice_case_id = r1.get_json()['case_id']

    # Bob uploads identical image -> reuses authenticated ref, no second upload
    mock_second = MagicMock(return_value={'public_id': 'pawcare/cases/should_not_run', 'format': 'jpg'})
    bob_csrf = _login(client, bob.username)
    r2 = _fake_upload_image(client, valid_jpeg_bytes, bob_csrf, mock_second)
    assert r2.status_code == 200
    bob_case_id = r2.get_json()['case_id']
    mock_second.assert_not_called()

    # Bob can view his own case image, but gets 403 on Alice's case image
    signed_url = 'https://api.cloudinary.com/v1_1/test/image/download?signature=shared'
    with patch('cloudinary.utils.private_download_url', return_value=signed_url):
        assert client.get(f'/cases/{bob_case_id}/image', follow_redirects=False).status_code == 302
    assert client.get(f'/cases/{alice_case_id}/image', follow_redirects=False).status_code == 403

    # Upload must NOT reuse a legacy public Cloudinary URL on hash collision
    legacy_hash = 'a' * 64
    _create_case(
        db,
        alice.id,
        'https://res.cloudinary.com/test/image/upload/v1/pawcare/cases/legacy_pub.jpg',
        image_hash=legacy_hash,
    )

    def _fake_strip(_file_storage, dest_path):
        with open(dest_path, 'wb') as out:
            out.write(valid_jpeg_bytes)
        return legacy_hash

    with patch('routes.cases.strip_metadata_and_save', side_effect=_fake_strip):
        mock_fresh = MagicMock(return_value={'public_id': 'pawcare/cases/fresh_auth', 'format': 'jpg'})
        r3 = _fake_upload_image(client, valid_jpeg_bytes, bob_csrf, mock_fresh)
    assert r3.status_code == 200
    mock_fresh.assert_called_once()
    new_case = db.session.get(Case, r3.get_json()['case_id'])
    assert new_case.filename == format_authenticated_case_ref('pawcare/cases/fresh_auth', 'jpg')


def test_legacy_public_cloudinary_and_local_case_records(client, db, make_user, tmp_path, monkeypatch):
    owner = make_user(username='legacy_owner', role='user')
    other = make_user(username='legacy_other', role='user')
    admin = make_user(username='legacy_admin', role='admin', is_verified=True)

    legacy_url = 'https://res.cloudinary.com/test/image/upload/v123/pawcare/cases/old.jpg'
    legacy_cld_case = _create_case(db, owner.id, legacy_url)

    # Legacy public URL continues to display via redirect for authorized users only
    _login(client, owner.username)
    ok_resp = client.get(f'/cases/{legacy_cld_case.id}/image', follow_redirects=False)
    assert ok_resp.status_code == 302
    assert ok_resp.headers['Location'] == legacy_url
    _assert_private_cache(ok_resp)

    _login(client, other.username)
    denied = client.get(f'/cases/{legacy_cld_case.id}/image', follow_redirects=False)
    assert denied.status_code == 403
    _assert_private_cache(denied)

    # Legacy local file served via both /cases/<id>/image and /uploads/<filename>
    test_file = tmp_path / 'legacy_local.jpg'
    test_file.write_bytes(b'\xff\xd8\xff\xe0testjpeg')
    monkeypatch.setattr('routes.cases.UPLOAD_FOLDER', str(tmp_path))

    local_case = _create_case(db, owner.id, 'legacy_local.jpg')
    shared_local_case = _create_case(db, other.id, 'legacy_local.jpg')
    third = make_user(username='legacy_third', role='user')

    _login(client, owner.username)
    r_img = client.get(f'/cases/{local_case.id}/image')
    assert r_img.status_code == 200
    _assert_private_cache(r_img)
    r_up = client.get('/uploads/legacy_local.jpg')
    assert r_up.status_code == 200
    _assert_private_cache(r_up)

    # Other owner of shared local file can access via /uploads and own case id, not Alice's case id
    _login(client, other.username)
    assert client.get(f'/cases/{local_case.id}/image').status_code == 403
    assert client.get(f'/cases/{shared_local_case.id}/image').status_code == 200
    assert client.get('/uploads/legacy_local.jpg').status_code == 200

    # Unrelated user denied on both
    _login(client, third.username)
    assert client.get('/uploads/legacy_local.jpg').status_code == 403

    # Admin allowed
    _login(client, admin.username)
    assert client.get('/uploads/legacy_local.jpg').status_code == 200


def test_extract_legacy_cloudinary_public_id():
    assert extract_legacy_cloudinary_public_id(
        'https://res.cloudinary.com/mycloud/image/upload/v1700000000/pawcare/cases/abc.jpg',
        expected_cloud_name='mycloud',
    ) == ('pawcare/cases/abc', 'jpg')
    assert extract_legacy_cloudinary_public_id(
        'https://res.cloudinary.com/othercloud/image/upload/pawcare/cases/abc.jpg',
        expected_cloud_name='mycloud',
    ) is None
    assert extract_legacy_cloudinary_public_id(
        'https://res.cloudinary.com/mycloud/image/authenticated/s--sig--/pawcare/cases/abc.jpg',
        expected_cloud_name='mycloud',
    ) is None
    assert extract_legacy_cloudinary_public_id('https://evil.com/mycloud/image/upload/a.jpg') is None


def test_migration_script_standalone_dry_run_shared_and_rerun(tmp_path, capsys):
    # Standalone import check: does not import app
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    check = subprocess.run(
        [sys.executable, '-c', 'import sys, migrate_case_images; assert "app" not in sys.modules'],
        cwd=backend_dir,
        capture_output=True,
        text=True,
    )
    assert check.returncode == 0, check.stderr

    # Refuses --execute without --confirm-migrate
    assert migrate_main(['--execute']) == 2

    db_path = tmp_path / 'mig_test.db'
    engine = create_engine(f'sqlite:///{db_path}')
    flask_db.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()

    local_dir = tmp_path / 'uploads'
    local_dir.mkdir()
    (local_dir / 'old_local.jpg').write_bytes(b'\xff\xd8local')

    shared_url = 'https://res.cloudinary.com/mycloud/image/upload/v170/pawcare/cases/shared1.jpg'
    rerun_url = 'https://res.cloudinary.com/mycloud/image/upload/v171/pawcare/cases/already_renamed.jpg'
    already_auth_ref = format_authenticated_case_ref('pawcare/cases/done', 'jpg')

    c1 = Case(filename=shared_url, prediction='ringworm')
    c2 = Case(filename=shared_url, prediction='ringworm')
    c3 = Case(filename=rerun_url, prediction='ringworm')
    c4 = Case(filename='old_local.jpg', prediction='ringworm')
    c5 = Case(filename='missing_local.jpg', prediction='ringworm')
    c6 = Case(filename=already_auth_ref, prediction='ringworm')
    session.add_all([c1, c2, c3, c4, c5, c6])
    session.commit()

    # 1. Dry-run makes zero mutations and prints no raw URLs/filenames
    dry_summary = migrate_case_images(
        session,
        execute=False,
        upload_folder=str(local_dir),
        cloud_name='mycloud',
    )
    dry_out = capsys.readouterr().out
    assert dry_summary['dry_run'] is True
    assert dry_summary['cloudinary_assets_planned'] == 2
    assert dry_summary['local_files_planned'] == 1
    assert dry_summary['local_files_missing'] == 1
    assert dry_summary['already_migrated_cases'] == 1
    assert shared_url not in dry_out
    assert 'old_local.jpg' not in dry_out

    # 2. Execute: shared URL renamed once, interrupted rerun handled via api.resource, local file uploaded
    class FakeNotFound(Exception):
        pass

    def fake_rename(src, dst, **kwargs):
        assert kwargs['type'] == 'upload'
        assert kwargs['to_type'] == 'authenticated'
        assert kwargs['invalidate'] is True
        if src == 'pawcare/cases/already_renamed':
            raise FakeNotFound('already moved')
        return {'public_id': dst, 'type': 'authenticated'}

    mock_uploader = SimpleNamespace(
        rename=MagicMock(side_effect=fake_rename),
        upload=MagicMock(return_value={'public_id': 'pawcare/cases/uploaded_local', 'format': 'jpg'}),
    )
    mock_api = SimpleNamespace(resource=MagicMock(return_value={'type': 'authenticated'}))

    exec_summary = migrate_case_images(
        session,
        execute=True,
        upload_folder=str(local_dir),
        cloud_name='mycloud',
        cloudinary_uploader=mock_uploader,
        cloudinary_api=mock_api,
        not_found_exc=FakeNotFound,
    )
    assert exec_summary['cloudinary_assets_migrated'] == 1
    assert exec_summary['cloudinary_assets_already_authenticated'] == 1
    assert exec_summary['local_files_migrated'] == 1
    assert exec_summary['local_files_missing'] == 1
    assert exec_summary['updated_cases'] == 4
    assert mock_uploader.rename.call_count == 2  # once for shared pair, once for already_renamed
    mock_api.resource.assert_called_once_with(
        'pawcare/cases/already_renamed',
        resource_type='image',
        type='authenticated',
    )

    session.refresh(c1)
    session.refresh(c2)
    session.refresh(c3)
    session.refresh(c4)
    session.refresh(c5)
    assert c1.filename == format_authenticated_case_ref('pawcare/cases/shared1', 'jpg')
    assert c2.filename == c1.filename
    assert c3.filename == format_authenticated_case_ref('pawcare/cases/already_renamed', 'jpg')
    assert c4.filename == format_authenticated_case_ref('pawcare/cases/uploaded_local', 'jpg')
    assert c5.filename == 'missing_local.jpg'

    # 3. Rerun is a clean no-op for migrated rows
    mock_uploader.rename.reset_mock()
    mock_uploader.upload.reset_mock()
    rerun_summary = migrate_case_images(
        session,
        execute=True,
        upload_folder=str(local_dir),
        cloud_name='mycloud',
        cloudinary_uploader=mock_uploader,
        cloudinary_api=mock_api,
        not_found_exc=FakeNotFound,
    )
    assert rerun_summary['already_migrated_cases'] == 5
    assert rerun_summary['updated_cases'] == 0
    mock_uploader.rename.assert_not_called()
    mock_uploader.upload.assert_not_called()

    session.close()
    engine.dispose()
