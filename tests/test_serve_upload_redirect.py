"""Tests for locked-down GET /uploads/<filename>.

GET /uploads must:
- Require authentication (401 unauthenticated)
- Never redirect to any Cloudinary or external URL (404)
- Return 404 for unknown local filenames with no matching Case row
- Include Cache-Control: private, no-store and Vary: Cookie, Authorization
"""

VALID_CLOUDINARY_URL = "https://res.cloudinary.com/demo/image/upload/sample.jpg"


def _login(client, username='upload_tester', password='pass1234'):
    resp = client.post('/auth/login', json={'username': username, 'password': password})
    assert resp.status_code == 200
    return resp.get_json()['csrf_token']


def _assert_private_cache(resp):
    cache_control = resp.headers.get('Cache-Control', '')
    assert 'private' in cache_control
    assert 'no-store' in cache_control
    vary_tokens = {v.strip().lower() for v in resp.headers.get('Vary', '').split(',') if v.strip()}
    assert 'cookie' in vary_tokens
    assert 'authorization' in vary_tokens


def test_uploads_unauthenticated_returns_401(client):
    resp = client.get(f"/uploads/{VALID_CLOUDINARY_URL}", follow_redirects=False)
    assert resp.status_code == 401


def test_valid_cloudinary_url_never_redirects_and_returns_404(client, make_user):
    make_user(username='upload_tester', role='admin', is_verified=True)
    _login(client, 'upload_tester')
    resp = client.get(f"/uploads/{VALID_CLOUDINARY_URL}", follow_redirects=False)
    assert resp.status_code == 404
    assert 'Location' not in resp.headers
    _assert_private_cache(resp)


def test_http_scheme_returns_404(client, make_user):
    make_user(username='upload_tester', role='user')
    _login(client, 'upload_tester')
    resp = client.get("/uploads/http://res.cloudinary.com/demo/image/upload/sample.jpg", follow_redirects=False)
    assert resp.status_code == 404
    _assert_private_cache(resp)


def test_evil_dot_com_returns_404(client, make_user):
    make_user(username='upload_tester', role='user')
    _login(client, 'upload_tester')
    resp = client.get("/uploads/https://evil.com/phishing", follow_redirects=False)
    assert resp.status_code == 404
    _assert_private_cache(resp)


def test_subdomain_trick_returns_404(client, make_user):
    make_user(username='upload_tester', role='user')
    _login(client, 'upload_tester')
    resp = client.get("/uploads/https://res.cloudinary.com.evil.com/steal", follow_redirects=False)
    assert resp.status_code == 404
    _assert_private_cache(resp)


def test_userinfo_trick_returns_404(client, make_user):
    make_user(username='upload_tester', role='user')
    _login(client, 'upload_tester')
    resp = client.get("/uploads/https://res.cloudinary.com@evil.com/steal", follow_redirects=False)
    assert resp.status_code == 404
    _assert_private_cache(resp)


def test_protocol_relative_returns_404(client, make_user):
    user = make_user(username='upload_tester', role='user')
    _login(client, 'upload_tester')
    resp = client.get("/uploads///evil.com/steal", follow_redirects=True)
    assert resp.status_code == 404
    _assert_private_cache(resp)

    from flask_jwt_extended import create_access_token
    from routes.cases import serve_upload
    with client.application.app_context():
        token = create_access_token(identity=str(user.id))
    with client.application.test_request_context(headers={"Authorization": f"Bearer {token}"}):
        direct_resp = serve_upload("//evil.com/steal")
    assert direct_resp.status_code == 404
    _assert_private_cache(direct_resp)


def test_unknown_local_filename_returns_404(client, make_user):
    make_user(username='upload_tester', role='admin', is_verified=True)
    _login(client, 'upload_tester')
    resp = client.get("/uploads/does_not_exist.jpg", follow_redirects=False)
    assert resp.status_code == 404
    _assert_private_cache(resp)
