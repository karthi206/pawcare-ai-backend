from models import Case, User


def _create_case(db, owner_id, filename='https://res.cloudinary.com/demo/image/upload/case.jpg', prediction='ringworm'):
    case = Case(
        filename=filename,
        prediction=prediction,
        confidence=0.9,
        is_uncertain=False,
        reported_by_id=owner_id,
        model_version='v2.0',
        ood_distance=12.5,
    )
    db.session.add(case)
    db.session.commit()
    return case


def _login(client, username, password='pass1234'):
    resp = client.post('/auth/login', json={'username': username, 'password': password})
    assert resp.status_code == 200
    return resp.get_json()['csrf_token']


def test_unauthenticated_cannot_list_or_get_case(client, db, make_user):
    owner = make_user(username='owner', role='user')
    case = _create_case(db, owner.id)

    assert client.get('/cases').status_code == 401
    assert client.get(f'/cases/{case.id}').status_code == 401


def test_admin_can_list_all_and_get_any_case_with_internal_fields(client, db, make_user):
    owner_a = make_user(username='owner_a', role='user')
    owner_b = make_user(username='owner_b', role='user')
    make_user(username='admin_user', role='admin', is_verified=True)

    case_a = _create_case(db, owner_a.id, filename='https://res.cloudinary.com/demo/a.jpg')
    case_b = _create_case(db, owner_b.id, filename='https://res.cloudinary.com/demo/b.jpg')

    _login(client, 'admin_user')

    list_resp = client.get('/cases')
    assert list_resp.status_code == 200
    data = list_resp.get_json()
    assert {c['id'] for c in data} == {case_a.id, case_b.id}
    assert all('model_version' in c and 'ood_distance' in c for c in data)

    detail_resp = client.get(f'/cases/{case_a.id}')
    assert detail_resp.status_code == 200
    detail = detail_resp.get_json()
    assert detail['id'] == case_a.id
    assert detail['model_version'] == 'v2.0'
    assert detail['ood_distance'] == 12.5


def test_verified_vet_can_list_all_and_get_any_case_with_internal_fields(client, db, make_user):
    owner = make_user(username='owner', role='user')
    make_user(username='vet_verified', role='vet', is_verified=True)
    case = _create_case(db, owner.id)

    _login(client, 'vet_verified')

    list_resp = client.get('/cases')
    assert list_resp.status_code == 200
    data = list_resp.get_json()
    assert [c['id'] for c in data] == [case.id]
    assert data[0]['model_version'] == 'v2.0'
    assert data[0]['ood_distance'] == 12.5

    detail_resp = client.get(f'/cases/{case.id}')
    assert detail_resp.status_code == 200
    detail = detail_resp.get_json()
    assert detail['id'] == case.id
    assert detail['model_version'] == 'v2.0'
    assert detail['ood_distance'] == 12.5


def test_unverified_vet_treated_like_normal_user(client, db, make_user):
    other_user = make_user(username='other_user', role='user')
    unverified_vet = make_user(username='vet_pending', role='vet', is_verified=False)

    other_case = _create_case(db, other_user.id, filename='https://res.cloudinary.com/demo/other.jpg')
    own_case = _create_case(db, unverified_vet.id, filename='https://res.cloudinary.com/demo/own.jpg')

    _login(client, 'vet_pending')

    list_resp = client.get('/cases')
    assert list_resp.status_code == 200
    data = list_resp.get_json()
    assert [c['id'] for c in data] == [own_case.id]
    assert 'model_version' not in data[0]
    assert 'ood_distance' not in data[0]

    own_detail_resp = client.get(f'/cases/{own_case.id}')
    assert own_detail_resp.status_code == 200
    own_detail = own_detail_resp.get_json()
    assert own_detail['id'] == own_case.id
    assert 'model_version' not in own_detail
    assert 'ood_distance' not in own_detail

    vet_other_resp = client.get(f'/cases/{other_case.id}')
    assert vet_other_resp.status_code == 403
    vet_other_body = vet_other_resp.get_json()

    # Verify response matches what a normal user gets for someone else's case
    third_user = make_user(username='third_user', role='user')
    _login(client, third_user.username)
    normal_other_resp = client.get(f'/cases/{other_case.id}')
    assert normal_other_resp.status_code == vet_other_resp.status_code
    assert normal_other_resp.get_json() == vet_other_body


def test_normal_user_own_and_other_case(client, db, make_user):
    alice = make_user(username='alice', role='user')
    bob = make_user(username='bob', role='user')

    alice_case = _create_case(db, alice.id, filename='https://res.cloudinary.com/demo/alice.jpg')
    bob_case = _create_case(db, bob.id, filename='https://res.cloudinary.com/demo/bob.jpg')

    _login(client, 'alice')

    list_resp = client.get('/cases')
    assert list_resp.status_code == 200
    data = list_resp.get_json()
    assert [c['id'] for c in data] == [alice_case.id]
    assert 'model_version' not in data[0]
    assert 'ood_distance' not in data[0]

    own_resp = client.get(f'/cases/{alice_case.id}')
    assert own_resp.status_code == 200
    own_data = own_resp.get_json()
    assert own_data['id'] == alice_case.id
    assert 'model_version' not in own_data
    assert 'ood_distance' not in own_data

    other_resp = client.get(f'/cases/{bob_case.id}')
    assert other_resp.status_code == 403
    assert other_resp.get_json() == {"error": "You don't have access to this case"}


def test_revoked_vet_loses_read_access_immediately_with_existing_jwt(client, db, make_user):
    owner = make_user(username='owner', role='user')
    vet = make_user(username='vet_revoked', role='vet', is_verified=True)
    other_case = _create_case(db, owner.id)

    _login(client, 'vet_revoked')

    # Initially verified: can read other user's case
    assert client.get('/cases').status_code == 200
    assert len(client.get('/cases').get_json()) == 1
    assert client.get(f'/cases/{other_case.id}').status_code == 200

    # Revoke verification directly in DB without issuing a new JWT
    db_vet = db.session.get(User, vet.id)
    db_vet.is_verified = False
    db.session.commit()

    # Takes effect immediately on both list and detail
    list_after = client.get('/cases')
    assert list_after.status_code == 200
    assert list_after.get_json() == []
    assert client.get(f'/cases/{other_case.id}').status_code == 403

    # Also verify rejection (role demoted to user) takes effect immediately
    db_vet = db.session.get(User, vet.id)
    db_vet.role = 'user'
    db_vet.is_verified = False
    db.session.commit()

    assert client.get('/cases').get_json() == []
    assert client.get(f'/cases/{other_case.id}').status_code == 403


def test_rejected_vet_cannot_read_other_users_case(client, db, make_user):
    owner = make_user(username='owner', role='user')
    make_user(username='admin_user', role='admin', is_verified=True)
    pending_vet = make_user(username='vet_rejected', role='vet', is_verified=False)
    other_case = _create_case(db, owner.id)

    # Admin rejects vet (sets role='user', is_verified=False)
    admin_csrf = _login(client, 'admin_user')
    reject_resp = client.post(
        f'/admin/vets/{pending_vet.id}/reject',
        headers={'X-CSRF-TOKEN': admin_csrf},
    )
    assert reject_resp.status_code == 200

    _login(client, 'vet_rejected')
    assert client.get('/cases').status_code == 200
    assert client.get('/cases').get_json() == []
    assert client.get(f'/cases/{other_case.id}').status_code == 403
    assert client.get(f'/cases/{other_case.id}').get_json() == {"error": "You don't have access to this case"}


def _upload_image(client, valid_jpeg_bytes, csrf_token=None):
    from io import BytesIO
    from unittest.mock import patch

    fake_result = {
        'status': 'possible_condition',
        'message': 'mock message',
        'ood_distance': 12.34,
        'prediction': 'ringworm',
        'confidence': 0.91,
        'is_ambiguous': False,
        'second_prediction': None,
        'second_confidence': None,
    }
    headers = {'X-CSRF-TOKEN': csrf_token} if csrf_token else {}
    with patch('routes.cases.is_likely_dog', return_value=True), \
         patch('routes.cases.predict_image', return_value=fake_result), \
         patch('cloudinary.uploader.upload', return_value={'secure_url': 'https://res.cloudinary.com/demo/upload_test.jpg'}):
        return client.post(
            '/upload',
            data={'image': (BytesIO(valid_jpeg_bytes), 'dog.jpg')},
            content_type='multipart/form-data',
            headers=headers,
        )


def test_upload_anonymous_omits_internal_fields(client, valid_jpeg_bytes):
    resp = _upload_image(client, valid_jpeg_bytes)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body['case_id'] is None
    assert 'model_version' not in body
    assert 'ood_distance' not in body


def test_upload_admin_includes_internal_fields(client, db, make_user, valid_jpeg_bytes):
    make_user(username='admin_upload', role='admin', is_verified=True)
    csrf = _login(client, 'admin_upload')

    resp = _upload_image(client, valid_jpeg_bytes, csrf_token=csrf)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body['case_id'] is not None
    assert body['model_version'] == 'v2.0'
    assert body['ood_distance'] == 12.34


def test_upload_verified_vet_includes_internal_fields(client, db, make_user, valid_jpeg_bytes):
    make_user(username='vet_upload_ok', role='vet', is_verified=True)
    csrf = _login(client, 'vet_upload_ok')

    resp = _upload_image(client, valid_jpeg_bytes, csrf_token=csrf)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body['case_id'] is not None
    assert body['model_version'] == 'v2.0'
    assert body['ood_distance'] == 12.34


def test_upload_normal_user_omits_internal_fields(client, db, make_user, valid_jpeg_bytes):
    make_user(username='normal_upload', role='user')
    csrf = _login(client, 'normal_upload')

    resp = _upload_image(client, valid_jpeg_bytes, csrf_token=csrf)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body['case_id'] is not None
    assert 'model_version' not in body
    assert 'ood_distance' not in body


def test_upload_unverified_vet_matches_normal_user_response(client, db, make_user, valid_jpeg_bytes):
    make_user(username='normal_ref', role='user')
    normal_csrf = _login(client, 'normal_ref')
    normal_resp = _upload_image(client, valid_jpeg_bytes, csrf_token=normal_csrf)
    assert normal_resp.status_code == 200
    normal_body = normal_resp.get_json()

    make_user(username='vet_upload_pending', role='vet', is_verified=False)
    vet_csrf = _login(client, 'vet_upload_pending')
    vet_resp = _upload_image(client, valid_jpeg_bytes, csrf_token=vet_csrf)
    assert vet_resp.status_code == 200
    vet_body = vet_resp.get_json()

    assert vet_body['case_id'] is not None
    assert 'model_version' not in vet_body
    assert 'ood_distance' not in vet_body
    assert set(vet_body.keys()) == set(normal_body.keys())


def test_upload_rejected_vet_matches_normal_user_response(client, db, make_user, valid_jpeg_bytes):
    make_user(username='admin_rejector', role='admin', is_verified=True)
    pending_vet = make_user(username='vet_upload_rejected', role='vet', is_verified=False)

    admin_csrf = _login(client, 'admin_rejector')
    reject_resp = client.post(
        f'/admin/vets/{pending_vet.id}/reject',
        headers={'X-CSRF-TOKEN': admin_csrf},
    )
    assert reject_resp.status_code == 200

    vet_csrf = _login(client, 'vet_upload_rejected')
    resp = _upload_image(client, valid_jpeg_bytes, csrf_token=vet_csrf)
    assert resp.status_code == 200
    body = resp.get_json()
    assert body['case_id'] is not None
    assert 'model_version' not in body
    assert 'ood_distance' not in body


def test_upload_revoked_vet_loses_internal_fields_immediately(client, db, make_user, valid_jpeg_bytes):
    vet = make_user(username='vet_upload_revoked', role='vet', is_verified=True)
    csrf = _login(client, 'vet_upload_revoked')

    before_resp = _upload_image(client, valid_jpeg_bytes, csrf_token=csrf)
    assert before_resp.status_code == 200
    assert before_resp.get_json()['model_version'] == 'v2.0'
    assert before_resp.get_json()['ood_distance'] == 12.34

    # Revoke verification directly in DB while keeping the same JWT cookie
    db_vet = db.session.get(User, vet.id)
    db_vet.is_verified = False
    db.session.commit()

    after_resp = _upload_image(client, valid_jpeg_bytes, csrf_token=csrf)
    assert after_resp.status_code == 200
    after_body = after_resp.get_json()
    assert after_body['case_id'] is not None
    assert 'model_version' not in after_body
    assert 'ood_distance' not in after_body
