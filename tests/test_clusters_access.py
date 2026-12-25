from datetime import datetime, timedelta
from unittest.mock import patch

from clustering import detect_clusters as real_detect_clusters
from models import Case, User


def _login(client, username, password='pass1234'):
    resp = client.post('/auth/login', json={'username': username, 'password': password})
    assert resp.status_code == 200
    return resp.get_json()['csrf_token']


def _seed_cluster(
    db,
    owner_id,
    location='42 MG Road, Indiranagar, Bengaluru, Karnataka',
    coords=((12.97161, 77.59461), (12.97211, 77.59511)),
    disease='ringworm',
):
    now = datetime.utcnow()
    cases = []
    for idx, (lat, lon) in enumerate(coords):
        case = Case(
            filename=f'https://res.cloudinary.com/demo/cluster_{idx}.jpg',
            prediction=disease,
            confidence=0.92,
            is_uncertain=False,
            status='vet_confirmed',
            vet_confirmed_label=disease,
            location=location,
            latitude=lat,
            longitude=lon,
            reported_by_id=owner_id,
            created_at=now,
            model_version='v2.0',
            ood_distance=11.0,
        )
        db.session.add(case)
        cases.append(case)
    db.session.commit()
    return cases


def _assert_cache_headers(resp):
    cache_control = resp.headers.get('Cache-Control', '')
    assert 'private' in cache_control
    assert 'no-store' in cache_control
    vary_tokens = {v.strip().lower() for v in resp.headers.get('Vary', '').split(',') if v.strip()}
    assert 'cookie' in vary_tokens
    assert 'authorization' in vary_tokens


def _assert_public_cluster(cluster, expected_lat, expected_lon, expected_location):
    assert 'case_ids' not in cluster
    assert cluster['center_lat'] == round(expected_lat, 2)
    assert cluster['center_lon'] == round(expected_lon, 2)
    assert cluster['center_lat'] != expected_lat
    assert cluster['center_lon'] != expected_lon
    if expected_location is None:
        assert 'location_name' not in cluster
    else:
        assert cluster['location_name'] == expected_location
    assert set(cluster.keys()).issubset({
        'disease',
        'case_count',
        'center_lat',
        'center_lon',
        'location_name',
        'weighted_score',
        'vet_confirmed_count',
        'cluster_type',
        'title',
        'confidence_level',
    })


def _assert_full_cluster(cluster, expected_ids, expected_lat, expected_lon, expected_location):
    assert set(cluster['case_ids']) == set(expected_ids)
    assert abs(cluster['center_lat'] - expected_lat) < 1e-6
    assert abs(cluster['center_lon'] - expected_lon) < 1e-6
    assert cluster['location_name'] == expected_location


def test_clusters_guest_gets_redacted_response_and_cache_headers(client, db, make_user):
    owner = make_user(username='cluster_owner', role='user')
    _seed_cluster(db, owner.id)

    expected_lat = (12.97161 + 12.97211) / 2
    expected_lon = (77.59461 + 77.59511) / 2

    resp = client.get('/clusters')
    assert resp.status_code == 200
    _assert_cache_headers(resp)
    data = resp.get_json()
    assert len(data) == 1
    _assert_public_cluster(data[0], expected_lat, expected_lon, 'Bengaluru, Karnataka')


def test_clusters_normal_user_gets_redacted_response(client, db, make_user):
    owner = make_user(username='cluster_owner_u', role='user')
    _seed_cluster(db, owner.id)
    _login(client, 'cluster_owner_u')

    expected_lat = (12.97161 + 12.97211) / 2
    expected_lon = (77.59461 + 77.59511) / 2

    resp = client.get('/clusters')
    assert resp.status_code == 200
    _assert_cache_headers(resp)
    data = resp.get_json()
    assert len(data) == 1
    _assert_public_cluster(data[0], expected_lat, expected_lon, 'Bengaluru, Karnataka')


def test_clusters_unverified_vet_gets_redacted_response(client, db, make_user):
    owner = make_user(username='cluster_owner_uv', role='user')
    make_user(username='vet_unverified_c', role='vet', is_verified=False)
    _seed_cluster(db, owner.id)
    _login(client, 'vet_unverified_c')

    expected_lat = (12.97161 + 12.97211) / 2
    expected_lon = (77.59461 + 77.59511) / 2

    resp = client.get('/clusters')
    assert resp.status_code == 200
    _assert_cache_headers(resp)
    data = resp.get_json()
    assert len(data) == 1
    _assert_public_cluster(data[0], expected_lat, expected_lon, 'Bengaluru, Karnataka')


def test_clusters_rejected_vet_gets_redacted_response(client, db, make_user):
    owner = make_user(username='cluster_owner_rj', role='user')
    make_user(username='admin_rj', role='admin', is_verified=True)
    pending_vet = make_user(username='vet_rejected_c', role='vet', is_verified=False)
    _seed_cluster(db, owner.id)

    admin_csrf = _login(client, 'admin_rj')
    reject_resp = client.post(
        f'/admin/vets/{pending_vet.id}/reject',
        headers={'X-CSRF-TOKEN': admin_csrf},
    )
    assert reject_resp.status_code == 200

    _login(client, 'vet_rejected_c')
    expected_lat = (12.97161 + 12.97211) / 2
    expected_lon = (77.59461 + 77.59511) / 2

    resp = client.get('/clusters')
    assert resp.status_code == 200
    _assert_cache_headers(resp)
    data = resp.get_json()
    assert len(data) == 1
    _assert_public_cluster(data[0], expected_lat, expected_lon, 'Bengaluru, Karnataka')


def test_clusters_verified_vet_and_admin_get_full_response(client, db, make_user):
    owner = make_user(username='cluster_owner_full', role='user')
    make_user(username='vet_verified_c', role='vet', is_verified=True)
    make_user(username='admin_c', role='admin', is_verified=True)
    full_loc = '42 MG Road, Indiranagar, Bengaluru, Karnataka'
    cases = _seed_cluster(db, owner.id, location=full_loc)

    expected_ids = [c.id for c in cases]
    expected_lat = (12.97161 + 12.97211) / 2
    expected_lon = (77.59461 + 77.59511) / 2

    for username in ('vet_verified_c', 'admin_c'):
        _login(client, username)
        resp = client.get('/clusters')
        assert resp.status_code == 200
        _assert_cache_headers(resp)
        data = resp.get_json()
        assert len(data) == 1
        _assert_full_cluster(data[0], expected_ids, expected_lat, expected_lon, full_loc)


def test_clusters_revoked_vet_drops_to_redacted_immediately(client, db, make_user):
    owner = make_user(username='cluster_owner_rev', role='user')
    vet = make_user(username='vet_revoked_c', role='vet', is_verified=True)
    full_loc = '42 MG Road, Indiranagar, Bengaluru, Karnataka'
    cases = _seed_cluster(db, owner.id, location=full_loc)

    expected_ids = [c.id for c in cases]
    expected_lat = (12.97161 + 12.97211) / 2
    expected_lon = (77.59461 + 77.59511) / 2

    _login(client, 'vet_revoked_c')
    before = client.get('/clusters')
    assert before.status_code == 200
    _assert_full_cluster(before.get_json()[0], expected_ids, expected_lat, expected_lon, full_loc)

    # Revoke verification in DB without issuing a new JWT
    db_vet = db.session.get(User, vet.id)
    db_vet.is_verified = False
    db.session.commit()

    after = client.get('/clusters')
    assert after.status_code == 200
    _assert_cache_headers(after)
    _assert_public_cluster(after.get_json()[0], expected_lat, expected_lon, 'Bengaluru, Karnataka')


def test_clusters_omits_unreliable_public_location_names(client, db, make_user):
    owner = make_user(username='cluster_owner_omit', role='user')
    unreliable_locations = [
        '42 MG Road, Apt 5B',
        'Behind Apollo Hospital',
        '12, MG Road, Indiranagar, Bengaluru, Bengaluru Urban, Karnataka, 560038, India',
        'Near Central Park, Koramangala',
    ]

    for idx, loc in enumerate(unreliable_locations):
        base_lat = 12.97 + idx * 0.2
        base_lon = 77.59 + idx * 0.2
        _seed_cluster(
            db,
            owner.id,
            location=loc,
            coords=((base_lat + 0.0011, base_lon + 0.0011), (base_lat + 0.0016, base_lon + 0.0016)),
        )

    resp = client.get('/clusters')
    assert resp.status_code == 200
    data = resp.get_json()
    assert len(data) == len(unreliable_locations)
    for cl in data:
        assert 'location_name' not in cl
        assert 'case_ids' not in cl


def test_clusters_public_reverse_geocode_uses_rounded_coords(client, db, make_user):
    from services import geocoding

    geocoding.GEOCODE_CACHE.clear()
    owner = make_user(username='cluster_owner_geo', role='user')
    _seed_cluster(db, owner.id, location=None)

    expected_lat = (12.97161 + 12.97211) / 2
    expected_lon = (77.59461 + 77.59511) / 2

    with patch(
        'routes.cases.resolve_coordinates_to_address',
        return_value='MG Road, Indiranagar, Bengaluru, Karnataka',
    ) as mock_geo:
        resp = client.get('/clusters')

    assert resp.status_code == 200
    mock_geo.assert_called_once_with(round(expected_lat, 2), round(expected_lon, 2))
    data = resp.get_json()
    assert len(data) == 1
    _assert_public_cluster(data[0], expected_lat, expected_lon, 'Bengaluru, Karnataka')


def test_clusters_db_filter_preserves_qualifying_cases_and_deduplicates(client, db, make_user):
    owner = make_user(username='cluster_filter_owner', role='user')
    make_user(username='cluster_filter_admin', role='admin', is_verified=True)
    now = datetime.utcnow()

    def _add(prediction, lat=12.97161, lon=77.59461, location='Bengaluru, Karnataka',
             vet_label=None, created_at=None, image_hash=None):
        c = Case(
            filename='https://res.cloudinary.com/demo/filter.jpg',
            prediction=prediction,
            confidence=0.92,
            is_uncertain=False,
            status='vet_confirmed' if vet_label else 'pending',
            vet_confirmed_label=vet_label,
            location=location,
            latitude=lat,
            longitude=lon,
            reported_by_id=owner.id,
            created_at=created_at if created_at is not None else now,
            image_hash=image_hash,
        )
        db.session.add(c)
        return c

    # Should be excluded by SQL filter before reaching detect_clusters
    old_case = _add('ringworm', created_at=now - timedelta(days=15))
    no_coords_case = _add('ringworm', lat=None, lon=None, location=None)
    single_token_loc_case = _add('ringworm', lat=None, lon=None, location='Bengaluru')
    healthy_ai_case = _add('Healthy')
    vet_healthy_case = _add('ringworm', vet_label='Healthy')
    null_label_case = _add(None, vet_label=None)

    # Passes conservative comma check in SQL but still excluded by _parse_location in Python
    free_text_comma_case = _add('ringworm', lat=None, lon=None, location='Bengaluru, Karnataka')

    # Should still qualify in SQL filter
    legacy_str_coords = _add('ringworm', lat=None, lon=None, location='12.97170,77.59470', image_hash='legacy-hash')
    healthy_overridden_to_disease = _add('Healthy', vet_label='ringworm', image_hash='override-hash')
    dup_ai = _add('ringworm', image_hash='dup-hash')
    dup_vet = _add('ringworm', vet_label='ringworm', image_hash='dup-hash')
    db.session.commit()

    captured_ids = []

    def _spy(cases, *args, **kwargs):
        captured_ids.extend(c['id'] for c in cases)
        return real_detect_clusters(cases, *args, **kwargs)

    _login(client, 'cluster_filter_admin')
    with patch('routes.cases.detect_clusters', side_effect=_spy):
        resp = client.get('/clusters')

    assert resp.status_code == 200
    assert set(captured_ids) == {
        free_text_comma_case.id,
        legacy_str_coords.id,
        healthy_overridden_to_disease.id,
        dup_ai.id,
        dup_vet.id,
    }
    for excluded in (old_case, no_coords_case, single_token_loc_case, healthy_ai_case, vet_healthy_case, null_label_case):
        assert excluded.id not in captured_ids

    data = resp.get_json()
    assert len(data) == 1
    assert data[0]['disease'] == 'ringworm'
    # 4 candidate rows -> dup_ai collapsed into dup_vet -> 3 distinct cases (2 vet-confirmed + 1 AI confident)
    assert data[0]['case_count'] == 3
    assert set(data[0]['case_ids']) == {
        legacy_str_coords.id,
        healthy_overridden_to_disease.id,
        dup_vet.id,
    }
    assert data[0]['vet_confirmed_count'] == 2
    assert data[0]['weighted_score'] == 2.6
    assert data[0]['cluster_type'] == 'confirmed_outbreak'


def test_clusters_limits_uncached_geocoding_and_falls_back_to_coarse_label(client, db, make_user):
    from services import geocoding

    geocoding.GEOCODE_CACHE.clear()
    owner = make_user(username='cluster_budget_owner', role='user')
    for idx in range(3):
        base_lat = 12.97 + idx * 0.25
        base_lon = 77.59 + idx * 0.25
        _seed_cluster(
            db,
            owner.id,
            location=None,
            coords=((base_lat + 0.0011, base_lon + 0.0011), (base_lat + 0.0016, base_lon + 0.0016)),
        )

    with patch('routes.cases.resolve_coordinates_to_address', return_value=None) as mock_geo:
        resp = client.get('/clusters')

    assert resp.status_code == 200
    _assert_cache_headers(resp)
    # Only 1 uncached lookup is allowed per request instead of looping one by one
    assert mock_geo.call_count == 1
    data = resp.get_json()
    assert len(data) == 3
    for cl in data:
        assert 'case_ids' not in cl
        expected_coarse = f"Approx. {cl['center_lat']:.2f}, {cl['center_lon']:.2f}"
        assert cl['location_name'] == expected_coarse


def test_clusters_uses_cached_geocode_without_network_calls(client, db, make_user):
    from services import geocoding

    geocoding.GEOCODE_CACHE.clear()
    owner = make_user(username='cluster_cache_owner', role='user')
    now = datetime.utcnow()
    bases = [(12.97, 77.59), (13.22, 77.84)]
    for base_lat, base_lon in bases:
        c_lat = (base_lat + 0.0011 + base_lat + 0.0016) / 2
        c_lon = (base_lon + 0.0011 + base_lon + 0.0016) / 2
        cache_key = (round(round(c_lat, 2), 4), round(round(c_lon, 2), 4))
        geocoding.GEOCODE_CACHE[cache_key] = (now, 'MG Road, Indiranagar, Bengaluru, Karnataka')
        _seed_cluster(
            db,
            owner.id,
            location=None,
            coords=((base_lat + 0.0011, base_lon + 0.0011), (base_lat + 0.0016, base_lon + 0.0016)),
        )

    with patch('routes.cases.resolve_coordinates_to_address') as mock_geo:
        resp = client.get('/clusters')

    assert resp.status_code == 200
    mock_geo.assert_not_called()
    data = resp.get_json()
    assert len(data) == 2
    for cl in data:
        assert 'case_ids' not in cl
        assert cl['location_name'] == 'Bengaluru, Karnataka'

    geocoding.GEOCODE_CACHE.clear()


def test_geocode_deadline_prevents_http_calls_when_exhausted():
    import time
    from services import geocoding

    geocoding.GEOCODE_CACHE.clear()
    with patch('services.geocoding.urllib.request.urlopen') as mock_urlopen:
        with geocoding.geocode_deadline(time.monotonic() - 1.0):
            result = geocoding.resolve_coordinates_to_address(12.97, 77.59)

    assert result is None
    mock_urlopen.assert_not_called()
