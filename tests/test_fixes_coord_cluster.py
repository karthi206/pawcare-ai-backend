from datetime import datetime
from io import BytesIO
from unittest.mock import patch

import pytest

from clustering import detect_clusters
from utils.geo import parse_location_coordinates, validate_coordinates


def _fake_result():
    return {
        "status": "possible_condition",
        "message": "mock",
        "ood_distance": 10.0,
        "prediction": "ringworm",
        "confidence": 0.9,
        "is_ambiguous": False,
        "second_prediction": None,
        "second_confidence": None,
    }


def _upload(client, valid_jpeg_bytes, extra_data=None):
    data = {'image': (BytesIO(valid_jpeg_bytes), 'dog.jpg')}
    if extra_data:
        data.update(extra_data)
    with patch('routes.cases.is_likely_dog', return_value=True), \
         patch('routes.cases.predict_image', return_value=_fake_result()), \
         patch('routes.cases.resolve_coordinates_to_address', return_value='Bengaluru, Karnataka'):
        return client.post('/upload', data=data, content_type='multipart/form-data')


@pytest.mark.parametrize("lat,lng", [
    (-90.0, -180.0),
    (90.0, 180.0),
    (0.0, 0.0),
    ("12.9716", "77.5946"),
])
def test_validate_coordinates_accepts_valid_and_boundaries(lat, lng):
    parsed_lat, parsed_lng, err = validate_coordinates(lat, lng, required=True)
    assert err is None
    assert parsed_lat == float(lat)
    assert parsed_lng == float(lng)


@pytest.mark.parametrize("lat,lng", [
    ("abc", "77.5"),
    ("12.9", "xyz"),
    ("nan", "77.5"),
    ("12.9", "NaN"),
    ("inf", "77.5"),
    ("-inf", "77.5"),
    ("12.9", "Infinity"),
    ("90.0001", "0"),
    ("-90.0001", "0"),
    ("0", "180.0001"),
    ("0", "-180.0001"),
    ("12.9", None),
    (None, "77.5"),
    ("12.9", ""),
    ("  ", "77.5"),
    (True, 77.5),
    (12.9, False),
])
def test_validate_coordinates_rejects_invalid_and_incomplete(lat, lng):
    parsed_lat, parsed_lng, err = validate_coordinates(lat, lng, required=False)
    assert parsed_lat is None
    assert parsed_lng is None
    assert err is not None


def test_validate_coordinates_allows_missing_when_optional():
    assert validate_coordinates(None, None, required=False) == (None, None, None)
    assert validate_coordinates("", "   ", required=False) == (None, None, None)
    assert validate_coordinates(None, None, required=True)[2] is not None


@pytest.mark.parametrize("location_str,expected_err", [
    ("Indiranagar, Bengaluru", False),
    ("12 MG Road, Bengaluru", False),
    ("", False),
    ("90.5, 77.5", True),
    ("12.9, 181", True),
    ("nan, 77.5", True),
    ("12.9, inf", True),
    ("12.9, abc", True),
    ("12.9,", True),
    ("12.9", True),
    ("inf", True),
])
def test_parse_location_coordinates(location_str, expected_err):
    lat, lng, err = parse_location_coordinates(location_str)
    if expected_err:
        assert err is not None
        assert lat is None and lng is None
    else:
        assert err is None


def test_upload_accepts_no_coords_and_valid_boundaries(client, valid_jpeg_bytes):
    assert _upload(client, valid_jpeg_bytes).status_code == 200
    assert _upload(client, valid_jpeg_bytes, {'location': 'Indiranagar, Bengaluru'}).status_code == 200
    assert _upload(client, valid_jpeg_bytes, {'latitude': '-90', 'longitude': '180'}).status_code == 200
    assert _upload(client, valid_jpeg_bytes, {'latitude': '0', 'longitude': '0'}).status_code == 200
    assert _upload(client, valid_jpeg_bytes, {'location': '90, -180'}).status_code == 200


@pytest.mark.parametrize("extra_data", [
    {'latitude': '12.97'},
    {'longitude': '77.59'},
    {'latitude': 'nan', 'longitude': '77.59'},
    {'latitude': '12.97', 'longitude': 'inf'},
    {'latitude': '91', 'longitude': '77.59'},
    {'latitude': '12.97', 'longitude': '-181'},
    {'latitude': 'abc', 'longitude': '77.59'},
    {'location': '91, 77.59'},
    {'location': '12.97, inf'},
    {'location': 'nan, 77.59'},
    {'location': '12.97, abc'},
    {'location': '12.97'},
    {'location': '12.97,'},
])
def test_upload_rejects_invalid_coordinates_with_400(client, valid_jpeg_bytes, extra_data):
    resp = _upload(client, valid_jpeg_bytes, extra_data)
    assert resp.status_code == 400
    assert resp.get_json()['error'] == 'invalid_coordinates'


def test_geocode_and_ngo_endpoints_use_shared_validator(client, make_user):
    # /geocode/reverse
    with patch('routes.geocode.resolve_coordinates_to_address', return_value='Test Place'):
        assert client.get('/geocode/reverse?lat=-90&lng=180').status_code == 200
    for qs in ('lat=12.9', 'lat=nan&lng=77', 'lat=12&lng=inf', 'lat=95&lng=0', 'lat=0&lng=185'):
        assert client.get(f'/geocode/reverse?{qs}').status_code == 400

    # /ngos/nearby
    assert client.get('/ngos/nearby?lat=0&lng=0').status_code == 200
    for qs in ('lat=12.9', 'lat=nan&lng=77', 'lat=12&lng=inf', 'lat=-91&lng=0'):
        assert client.get(f'/ngos/nearby?{qs}').status_code == 400

    # /ngos/live-nearby
    with patch('routes.ngos.get_live_nearby_places', return_value=[]):
        assert client.get('/ngos/live-nearby?lat=90&lng=-180').status_code == 200
    for qs in ('lng=77', 'lat=inf&lng=0', 'lat=0&lng=181'):
        assert client.get(f'/ngos/live-nearby?{qs}').status_code == 400

    # POST /ngos (rejects bool, NaN, inf, out-of-range, incomplete)
    make_user(username='ngo_coord_admin', role='admin', is_verified=True)
    csrf = client.post('/auth/login', json={'username': 'ngo_coord_admin', 'password': 'pass1234'}).get_json()['csrf_token']
    headers = {'X-CSRF-TOKEN': csrf}
    base = {'name': 'Boundary NGO', 'phone': '123456', 'address': 'Addr'}
    for bad_lat, bad_lng in ((True, 77.5), (91, 0), (0, -181), (None, 77.5), ('nan', 0), ('inf', 0)):
        payload = {**base, 'lat': bad_lat, 'lng': bad_lng}
        resp = client.post('/ngos', json=payload, headers=headers)
        assert resp.status_code == 400
        assert resp.get_json()['error'] == 'invalid_input'

    ok = client.post('/ngos', json={**base, 'lat': -90, 'lng': 180}, headers=headers)
    assert ok.status_code == 201


def _make_cluster_case(case_id, confirmed=False, offset=0.0, now=None):
    return {
        'id': case_id,
        'prediction': 'ringworm',
        'vet_confirmed_label': 'ringworm' if confirmed else None,
        'is_uncertain': False,
        'latitude': 12.9716 + offset,
        'longitude': 77.5946 + offset,
        'location': 'Bengaluru, Karnataka',
        'created_at': (now or datetime.utcnow()).isoformat(),
    }


def test_cluster_label_requires_two_distinct_vet_confirmed_cases():
    now = datetime.utcnow()

    # 0 confirmed (4 AI confident -> weighted_score = 2.4 >= 2.0) -> possible_cluster / low
    zero = detect_clusters([
        _make_cluster_case(1, confirmed=False, offset=0.0001, now=now),
        _make_cluster_case(2, confirmed=False, offset=0.0002, now=now),
        _make_cluster_case(3, confirmed=False, offset=0.0003, now=now),
        _make_cluster_case(4, confirmed=False, offset=0.0004, now=now),
    ], now=now)
    assert len(zero) == 1
    assert zero[0]['vet_confirmed_count'] == 0
    assert zero[0]['cluster_type'] == 'possible_cluster'
    assert zero[0]['title'] == 'Possible ringworm Cluster'
    assert zero[0]['confidence_level'] == 'low'
    assert zero[0]['weighted_score'] == 2.4

    # 1 confirmed + 2 AI confident -> weighted_score = 2.2, still possible_cluster / low
    one = detect_clusters([
        _make_cluster_case(1, confirmed=True, offset=0.0001, now=now),
        _make_cluster_case(2, confirmed=False, offset=0.0002, now=now),
        _make_cluster_case(3, confirmed=False, offset=0.0003, now=now),
    ], now=now)
    assert len(one) == 1
    assert one[0]['vet_confirmed_count'] == 1
    assert one[0]['cluster_type'] == 'possible_cluster'
    assert one[0]['title'] == 'Possible ringworm Cluster'
    assert one[0]['confidence_level'] == 'low'
    assert one[0]['weighted_score'] == 2.2

    # 1 confirmed + 3 AI confident -> weighted_score = 2.8, possible_cluster / moderate
    one_mod = detect_clusters([
        _make_cluster_case(1, confirmed=True, offset=0.0001, now=now),
        _make_cluster_case(2, confirmed=False, offset=0.0002, now=now),
        _make_cluster_case(3, confirmed=False, offset=0.0003, now=now),
        _make_cluster_case(4, confirmed=False, offset=0.0004, now=now),
    ], now=now)
    assert len(one_mod) == 1
    assert one_mod[0]['cluster_type'] == 'possible_cluster'
    assert one_mod[0]['confidence_level'] == 'moderate'

    # Duplicate case ID confirmed twice -> only 1 distinct confirmed case -> possible_cluster
    dup_id = detect_clusters([
        _make_cluster_case(99, confirmed=True, offset=0.0001, now=now),
        _make_cluster_case(99, confirmed=True, offset=0.0001, now=now),
    ], now=now)
    assert len(dup_id) == 1
    assert dup_id[0]['cluster_type'] == 'possible_cluster'
    assert dup_id[0]['title'] == 'Possible ringworm Cluster'

    # 2 distinct confirmed -> confirmed_outbreak / high
    two = detect_clusters([
        _make_cluster_case(10, confirmed=True, offset=0.0001, now=now),
        _make_cluster_case(11, confirmed=True, offset=0.0002, now=now),
    ], now=now)
    assert len(two) == 1
    assert two[0]['vet_confirmed_count'] == 2
    assert two[0]['cluster_type'] == 'confirmed_outbreak'
    assert two[0]['title'] == 'Confirmed ringworm Outbreak'
    assert two[0]['confidence_level'] == 'high'
    assert two[0]['weighted_score'] == 2.0


def test_cluster_deduplicates_by_image_hash_and_effective_label():
    now = datetime.utcnow()

    def _case(case_id, image_hash=None, prediction='ringworm', vet_label=None, uncertain=False, offset=0.0001):
        return {
            'id': case_id,
            'image_hash': image_hash,
            'prediction': prediction,
            'vet_confirmed_label': vet_label,
            'is_uncertain': uncertain,
            'latitude': 12.9716 + offset,
            'longitude': 77.5946 + offset,
            'location': 'Bengaluru, Karnataka',
            'created_at': now.isoformat(),
        }

    # 4 duplicate confident AI reports with same hash & label -> collapsed to 1 -> no cluster
    assert detect_clusters([
        _case(1, image_hash='same-hash-ai'),
        _case(2, image_hash='same-hash-ai', offset=0.0002),
        _case(3, image_hash='same-hash-ai', offset=0.0003),
        _case(4, image_hash='same-hash-ai', offset=0.0004),
    ], now=now) == []

    # 2 duplicate vet-confirmed reports with same hash & label -> collapsed to 1 -> no cluster
    assert detect_clusters([
        _case(10, image_hash='same-hash-vet', vet_label='ringworm'),
        _case(11, image_hash='same-hash-vet', vet_label='ringworm', offset=0.0002),
    ], now=now) == []

    # Duplicate hash with AI first and vet-confirmed second keeps the vet-confirmed record
    ai_then_vet = detect_clusters([
        _case(20, image_hash='dup-keep-vet', vet_label=None),
        _case(21, image_hash='dup-keep-vet', vet_label='ringworm', offset=0.0002),
        _case(22, image_hash='other-vet', vet_label='ringworm', offset=0.0003),
    ], now=now)
    assert len(ai_then_vet) == 1
    assert ai_then_vet[0]['case_count'] == 2
    assert set(ai_then_vet[0]['case_ids']) == {21, 22}
    assert ai_then_vet[0]['vet_confirmed_count'] == 2
    assert ai_then_vet[0]['weighted_score'] == 2.0
    assert ai_then_vet[0]['cluster_type'] == 'confirmed_outbreak'

    # Reversed order (vet first, AI second) produces the same result
    vet_then_ai = detect_clusters([
        _case(21, image_hash='dup-keep-vet', vet_label='ringworm', offset=0.0002),
        _case(20, image_hash='dup-keep-vet', vet_label=None),
        _case(22, image_hash='other-vet', vet_label='ringworm', offset=0.0003),
    ], now=now)
    assert len(vet_then_ai) == 1
    assert vet_then_ai[0]['case_count'] == 2
    assert set(vet_then_ai[0]['case_ids']) == {21, 22}
    assert vet_then_ai[0]['cluster_type'] == 'confirmed_outbreak'

    # Same image_hash with AI uncertain + confident keeps higher-weight confident record
    unc_vs_conf = detect_clusters([
        _case(30, image_hash='dup-conf', uncertain=True),
        _case(31, image_hash='dup-conf', uncertain=False, offset=0.0002),
        _case(32, image_hash='other-conf-a', offset=0.0003),
        _case(33, image_hash='other-conf-b', offset=0.0004),
        _case(34, image_hash='other-conf-c', offset=0.0005),
    ], now=now)
    assert len(unc_vs_conf) == 1
    assert unc_vs_conf[0]['case_count'] == 4
    assert 31 in unc_vs_conf[0]['case_ids']
    assert 30 not in unc_vs_conf[0]['case_ids']
    assert unc_vs_conf[0]['weighted_score'] == 2.4

    # Same image_hash with different effective labels remain distinct per label
    diff_labels = detect_clusters([
        _case(40, image_hash='shared-hash', prediction='Dermatitis', vet_label=None),
        _case(41, image_hash='shared-hash', prediction='Dermatitis', vet_label='ringworm'),
        _case(42, image_hash='derm-2', prediction='Dermatitis', vet_label='Dermatitis', offset=0.0002),
        _case(43, image_hash='derm-3', prediction='Dermatitis', vet_label='Dermatitis', offset=0.0003),
        _case(44, image_hash='ring-2', prediction='ringworm', vet_label='ringworm', offset=0.0002),
    ], now=now)
    by_disease = {c['disease']: c for c in diff_labels}
    assert set(by_disease.keys()) == {'Dermatitis', 'ringworm'}
    assert set(by_disease['Dermatitis']['case_ids']) == {40, 42, 43}
    assert set(by_disease['ringworm']['case_ids']) == {41, 44}

    # Missing or blank image_hash counts individually
    no_hash = detect_clusters([
        _case(50, image_hash=None, vet_label='ringworm'),
        _case(51, image_hash='', vet_label='ringworm', offset=0.0002),
        _case(52, image_hash='   ', vet_label='ringworm', offset=0.0003),
    ], now=now)
    assert len(no_hash) == 1
    assert no_hash[0]['case_count'] == 3
    assert set(no_hash[0]['case_ids']) == {50, 51, 52}
    assert no_hash[0]['cluster_type'] == 'confirmed_outbreak'
