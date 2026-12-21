import json
import os
import subprocess
import sys
from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

import clean_duplicate_cases
from models import Case


@pytest.fixture
def memory_session():
    """Provide an isolated in-memory SQLite session with only the Case table."""
    engine = create_engine("sqlite:///:memory:")
    Case.__table__.create(engine)
    session = Session(engine)
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


def _make_case(
    id_,
    filename="https://res.cloudinary.com/demo/image/upload/v1/dog.jpg",
    prediction="ringworm",
    confidence=0.91234,
    reported_by_id=10,
    location="Indiranagar, Bengaluru",
    latitude=12.9716,
    longitude=77.5946,
    created_at=None,
):
    return Case(
        id=id_,
        filename=filename,
        prediction=prediction,
        confidence=confidence,
        is_uncertain=False,
        status="pending",
        location=location,
        latitude=latitude,
        longitude=longitude,
        created_at=created_at or datetime(2026, 12, 1, 10, 0, 0),
        reported_by_id=reported_by_id,
        image_hash="abc123",
        model_version="v2.0",
        ood_distance=42.5,
    )


def test_standalone_import_does_not_load_app_or_ml():
    """Importing clean_duplicate_cases must not import app.py, startup, or ml."""
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    code = (
        "import sys; "
        f"sys.path.insert(0, {backend_dir!r}); "
        "import clean_duplicate_cases; "
        "assert 'app' not in sys.modules; "
        "assert 'startup' not in sys.modules; "
        "assert 'ml' not in sys.modules"
    )
    env = os.environ.copy()
    env.pop("DATABASE_URL", None)
    env.pop("JWT_SECRET_KEY", None)
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_different_users_same_image_are_not_duplicates(memory_session):
    """Identical uploads by two different reported_by_id values must stay separate."""
    t0 = datetime(2026, 12, 1, 10, 0, 30)
    memory_session.add_all([
        _make_case(1, reported_by_id=101, created_at=t0),
        _make_case(2, reported_by_id=202, created_at=t0 + timedelta(seconds=2)),
    ])
    memory_session.commit()

    cases = memory_session.scalars(select(Case).order_by(Case.id.asc())).all()
    clusters = clean_duplicate_cases.find_duplicate_clusters(cases, window_seconds=60)
    assert clusters == []


def test_different_location_or_coords_are_not_duplicates(memory_session):
    """Same user and image with different location strings or GPS coords must not merge."""
    t0 = datetime(2026, 12, 1, 10, 0, 30)
    memory_session.add_all([
        _make_case(1, location="Site A", latitude=12.9716, longitude=77.5946, created_at=t0),
        _make_case(2, location="Site B", latitude=12.9716, longitude=77.5946, created_at=t0 + timedelta(seconds=3)),
        _make_case(3, location=None, latitude=12.9716, longitude=77.5946, created_at=t0 + timedelta(seconds=4)),
        _make_case(4, location=None, latitude=13.0000, longitude=77.6000, created_at=t0 + timedelta(seconds=5)),
    ])
    memory_session.commit()

    cases = memory_session.scalars(select(Case).order_by(Case.id.asc())).all()
    clusters = clean_duplicate_cases.find_duplicate_clusters(cases, window_seconds=60)
    assert clusters == []


def test_time_window_catches_minute_boundary_and_excludes_outside_60s(memory_session):
    """A :59 -> :01 race (2s apart) is caught; 60s boundary is caught; 61s apart is separate."""
    c1 = _make_case(1, created_at=datetime(2026, 12, 1, 10, 0, 59))
    c2 = _make_case(2, created_at=datetime(2026, 12, 1, 10, 1, 1))   # +2s across minute boundary
    c3 = _make_case(3, created_at=datetime(2026, 12, 1, 10, 1, 59))  # +60s exact boundary from c1
    c4 = _make_case(4, created_at=datetime(2026, 12, 1, 10, 2, 0))   # +61s from c1 -> new cluster
    memory_session.add_all([c1, c2, c3, c4])
    memory_session.commit()

    cases = memory_session.scalars(select(Case).order_by(Case.id.asc())).all()
    clusters = clean_duplicate_cases.find_duplicate_clusters(cases, window_seconds=60)
    assert len(clusters) == 1
    canonical, dups = clusters[0]
    assert canonical.id == 1
    assert [d.id for d in dups] == [2, 3]


def test_dry_run_is_read_only_sanitizes_output_and_writes_backup(
    memory_session, tmp_path, capsys
):
    """Dry-run enforces read-only SQLite pragma, writes backup JSON, and omits PII/URLs."""
    t0 = datetime(2026, 12, 1, 10, 0, 59)
    secret_url = "https://res.cloudinary.com/secret-cloud/image/upload/v1/private_dog.jpg"
    secret_location = "42 Secret Street, Personal Ward"
    memory_session.add_all([
        _make_case(10, filename=secret_url, location=secret_location, latitude=12.123456, longitude=77.654321, created_at=t0),
        _make_case(11, filename=secret_url, location=secret_location, latitude=12.123456, longitude=77.654321, created_at=t0 + timedelta(seconds=2)),
    ])
    memory_session.commit()

    summary = clean_duplicate_cases.find_and_clean_duplicates(
        execute=False,
        backup_dir=str(tmp_path),
        session_override=memory_session,
    )

    assert summary["cluster_count"] == 1
    assert summary["duplicate_count"] == 1
    assert summary["ids_to_delete"] == [11]
    assert summary["deleted_count"] == 0
    assert summary["backup_path"] and os.path.isfile(summary["backup_path"])

    # Verify backup contains full serialized row for restore
    with open(summary["backup_path"], "r", encoding="utf-8") as f:
        backup_data = json.load(f)
    assert backup_data["row_count"] == 1
    assert backup_data["rows"][0]["id"] == 11
    assert backup_data["rows"][0]["filename"] == secret_url
    assert backup_data["rows"][0]["location"] == secret_location

    # Verify both rows remain in DB
    remaining_ids = [c.id for c in memory_session.scalars(select(Case).order_by(Case.id.asc())).all()]
    assert remaining_ids == [10, 11]

    # Verify SQLite PRAGMA query_only = ON is active on dry-run session
    with pytest.raises(OperationalError):
        memory_session.add(_make_case(99, created_at=t0))
        memory_session.flush()
    memory_session.rollback()

    # Verify stdout never prints filenames, URLs, locations, or coordinates
    out = capsys.readouterr().out
    assert "Cluster #1" in out
    assert "keep_id=10" in out
    assert "11" in out
    assert secret_url not in out
    assert "res.cloudinary.com" not in out
    assert secret_location not in out
    assert "12.123456" not in out
    assert "77.654321" not in out


def test_execute_refuses_without_confirm_flag_and_without_backup(memory_session, tmp_path):
    """--execute must refuse without --confirm-delete and without a same-session backup."""
    t0 = datetime(2026, 12, 1, 10, 0, 0)
    memory_session.add_all([
        _make_case(1, created_at=t0),
        _make_case(2, created_at=t0 + timedelta(seconds=5)),
    ])
    memory_session.commit()

    # Missing confirm_delete
    with pytest.raises(ValueError, match="--confirm-delete"):
        clean_duplicate_cases.find_and_clean_duplicates(
            execute=True,
            confirm_delete=False,
            backup_dir=str(tmp_path),
            session_override=memory_session,
        )

    # Missing same-session backup
    with pytest.raises(RuntimeError, match="same-session backup"):
        clean_duplicate_cases.find_and_clean_duplicates(
            execute=True,
            confirm_delete=True,
            create_backup=False,
            session_override=memory_session,
        )

    # Rows still intact
    remaining = memory_session.scalars(select(Case).order_by(Case.id.asc())).all()
    assert [c.id for c in remaining] == [1, 2]


def test_execute_with_confirm_and_backup_deletes_only_duplicates(memory_session, tmp_path):
    """--execute + --confirm-delete deletes duplicate rows after verified backup."""
    t0 = datetime(2026, 12, 1, 10, 0, 58)
    memory_session.add_all([
        _make_case(1, created_at=t0),
        _make_case(2, created_at=t0 + timedelta(seconds=3)),
        _make_case(3, reported_by_id=99, created_at=t0 + timedelta(seconds=4)),
    ])
    memory_session.commit()

    summary = clean_duplicate_cases.find_and_clean_duplicates(
        execute=True,
        confirm_delete=True,
        backup_dir=str(tmp_path),
        session_override=memory_session,
    )

    assert summary["deleted_count"] == 1
    assert summary["ids_to_delete"] == [2]
    assert os.path.isfile(summary["backup_path"])

    remaining = [c.id for c in memory_session.scalars(select(Case).order_by(Case.id.asc())).all()]
    assert remaining == [1, 3]


def test_backup_patterns_are_gitignored():
    """Ensure backend/.gitignore ignores export/ and backup filenames."""
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gitignore_path = os.path.join(backend_dir, ".gitignore")
    with open(gitignore_path, "r", encoding="utf-8") as f:
        lines = {line.strip() for line in f if line.strip() and not line.startswith("#")}
    assert "export/" in lines
    assert "duplicate_cases_backup_*.json" in lines
