import sys
import time
from unittest.mock import patch

import ml
from extensions import db as _db, limiter


def _assert_no_store_and_minimal_body(resp, expected_status):
    assert resp.headers.get("Cache-Control") == "no-store"
    body = resp.get_json()
    assert body == {"status": expected_status}
    # Never expose versions, config, or error details
    assert set(body.keys()) == {"status"}


def test_health_is_unauthenticated_no_store_and_skips_deps(client):
    def _fail(*args, **kwargs):
        raise AssertionError("health must not touch db, models, or cloudinary")

    with patch.object(_db.engine, "connect", _fail), \
         patch.object(ml, "predict_image", _fail), \
         patch.object(ml, "is_likely_dog", _fail):
        for path in ("/health", "/api/health"):
            resp = client.get(path)
            assert resp.status_code == 200
            _assert_no_store_and_minimal_body(resp, "ok")


def test_ready_returns_200_when_db_and_models_usable(client):
    with patch.object(ml, "predict_image", side_effect=AssertionError("no inference")), \
         patch.object(ml, "is_likely_dog", side_effect=AssertionError("no inference")):
        for path in ("/ready", "/api/ready"):
            resp = client.get(path)
            assert resp.status_code == 200
            _assert_no_store_and_minimal_body(resp, "ready")


def test_ready_returns_503_when_database_down(client):
    def _boom():
        raise RuntimeError("secret postgres://user:pass@host/db error")

    with patch.object(_db.engine, "connect", _boom):
        resp = client.get("/ready")

    assert resp.status_code == 503
    _assert_no_store_and_minimal_body(resp, "unavailable")
    assert "secret" not in resp.get_data(as_text=True).lower()
    assert "postgres" not in resp.get_data(as_text=True).lower()


def test_ready_returns_503_when_database_times_out(client, monkeypatch):
    import app as app_mod

    monkeypatch.setattr(app_mod, "_READINESS_DB_TIMEOUT_SECONDS", 0.05)

    def _slow_connect():
        time.sleep(0.5)
        raise RuntimeError("late failure")

    with patch.object(_db.engine, "connect", _slow_connect):
        start = time.monotonic()
        resp = client.get("/ready")
        elapsed = time.monotonic() - start

    assert resp.status_code == 503
    _assert_no_store_and_minimal_body(resp, "unavailable")
    assert elapsed < 0.4


def test_ready_returns_503_when_models_unavailable(client, monkeypatch):
    # Disease model missing
    monkeypatch.setattr(ml, "model", None)
    resp = client.get("/ready")
    assert resp.status_code == 503
    _assert_no_store_and_minimal_body(resp, "unavailable")
    monkeypatch.undo()

    # General dog-gate model missing
    monkeypatch.setattr(ml, "general_model", None)
    resp = client.get("/ready")
    assert resp.status_code == 503
    _assert_no_store_and_minimal_body(resp, "unavailable")
    monkeypatch.undo()

    # OOD reference missing
    monkeypatch.setattr(ml, "class_means", None)
    resp = client.get("/ready")
    assert resp.status_code == 503
    _assert_no_store_and_minimal_body(resp, "unavailable")
    monkeypatch.undo()

    # ml module not loaded at all (must not trigger import/loading)
    original_ml = sys.modules.pop("ml")
    try:
        resp = client.get("/ready")
        assert resp.status_code == 503
        _assert_no_store_and_minimal_body(resp, "unavailable")
        assert "ml" not in sys.modules
    finally:
        sys.modules["ml"] = original_ml


def test_health_and_ready_are_exempt_from_rate_limiting(client):
    assert any(k.endswith(".health") for k in limiter.limit_manager._route_exemptions)
    assert any(k.endswith(".ready") for k in limiter.limit_manager._route_exemptions)

    for _ in range(30):
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
