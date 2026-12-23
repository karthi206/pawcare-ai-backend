import os
import subprocess
import sys

import pytest
from alembic import command
from alembic.config import Config as AlembicConfig
from flask import Flask
from sqlalchemy import Boolean, Column, Float, Integer, MetaData, String, Table, create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

from manage_db import (
    ALEMBIC_INI_PATH,
    BASELINE_REVISION,
    MIGRATIONS_DIR,
    compare_schema_with_metadata,
    run_seed_admin,
    stamp_baseline,
    upgrade_database,
)
from models import Case, User, db as model_db
from startup import seed_fixed_admin_session


def _alembic_cfg(url):
    cfg = AlembicConfig(ALEMBIC_INI_PATH)
    cfg.set_main_option("script_location", MIGRATIONS_DIR)
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    return cfg


def _get_version(engine):
    if "alembic_version" not in inspect(engine).get_table_names():
        return None
    with engine.connect() as conn:
        row = conn.execute(text("SELECT version_num FROM alembic_version")).first()
        return row[0] if row else None


def test_importing_app_is_side_effect_free_and_exposes_factory(tmp_path):
    backend_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_file = tmp_path / "empty_import.db"
    db_url = f"sqlite:///{db_file}"

    env = os.environ.copy()
    env.update({
        "DATABASE_URL": db_url,
        "JWT_SECRET_KEY": "test-secret-key-for-subprocess-32bytes",
        "JWT_COOKIE_SECURE": "false",
        "FIXED_ADMIN_USERNAME": "should_not_exist",
        "FIXED_ADMIN_PASSWORD": "should-not-be-seeded",
        "FIXED_ADMIN_EMAIL": "noseed@example.com",
    })

    script = (
        "import app; "
        "from flask import Flask; "
        "assert isinstance(app.app, Flask); "
        "assert callable(app.create_app); "
        "rules = {r.rule for r in app.app.url_map.iter_rules()}; "
        "assert '/health' in rules and '/ready' in rules"
    )
    proc = subprocess.run([sys.executable, "-c", script], cwd=backend_dir, env=env, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr

    # Importing app must not create any tables or seed any users
    if db_file.exists():
        engine = create_engine(db_url)
        try:
            assert inspect(engine).get_table_names() == []
        finally:
            engine.dispose()


HEAD_REVISION = "0002_case_created_at_idx"


def test_fresh_database_upgrade_rerun_and_downgrade(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'fresh.db'}"

    assert upgrade_database(db_url) == 0

    engine = create_engine(db_url)
    try:
        assert _get_version(engine) == HEAD_REVISION
        assert compare_schema_with_metadata(engine) == []
        case_indexes = {idx["name"] for idx in inspect(engine).get_indexes("case")}
        assert "ix_case_created_at" in case_indexes

        # Insert data and verify rerun preserves it
        SessionLocal = sessionmaker(bind=engine)
        session = SessionLocal()
        user = User(username="u1", email="u1@example.com", password_hash="hash", role="user", is_fixed_admin=False)
        session.add(user)
        session.commit()
        session.add(Case(filename="cld_auth:jpg:abc", reported_by_id=user.id))
        session.commit()
        session.close()

        assert upgrade_database(db_url) == 0

        with engine.connect() as conn:
            assert conn.execute(text('SELECT COUNT(*) FROM "user"')).scalar() == 1
            assert conn.execute(text('SELECT COUNT(*) FROM "case"')).scalar() == 1

        # Verify downgrade to baseline drops only the new index while preserving data
        cfg = _alembic_cfg(db_url)
        command.downgrade(cfg, BASELINE_REVISION)
        assert _get_version(engine) == BASELINE_REVISION
        case_indexes_after_down = {idx["name"] for idx in inspect(engine).get_indexes("case")}
        assert "ix_case_created_at" not in case_indexes_after_down
        with engine.connect() as conn:
            assert conn.execute(text('SELECT COUNT(*) FROM "case"')).scalar() == 1

        # Verify full downgrade to base + re-upgrade to head restores schema and index
        command.downgrade(cfg, "base")
        assert set(inspect(engine).get_table_names()) <= {"alembic_version"}
        assert upgrade_database(db_url) == 0
        assert _get_version(engine) == HEAD_REVISION
        assert compare_schema_with_metadata(engine) == []
        assert "ix_case_created_at" in {idx["name"] for idx in inspect(engine).get_indexes("case")}
    finally:
        engine.dispose()


def test_legacy_mismatched_schema_refuses_stamp_and_upgrade(tmp_path, capsys):
    db_url = f"sqlite:///{tmp_path / 'legacy_mismatch.db'}"
    engine = create_engine(db_url)
    try:
        legacy_meta = MetaData()
        Table(
            "user",
            legacy_meta,
            Column("id", Integer, primary_key=True),
            Column("username", String(80), nullable=False, unique=True),
            Column("email", String(120), nullable=False, unique=True),
            Column("password_hash", String(255), nullable=False),
            # Missing is_fixed_admin and other columns
        )
        Table(
            "case",
            legacy_meta,
            Column("id", Integer, primary_key=True),
            Column("filename", String(255), nullable=False),
            # Legacy NOT NULL prediction (should be nullable in baseline)
            Column("prediction", String(100), nullable=False),
            Column("confidence", Float, nullable=True),
        )
        legacy_meta.create_all(engine)

        mismatches = compare_schema_with_metadata(engine)
        assert any("user.is_fixed_admin" in m for m in mismatches)
        assert any("case.prediction" in m and "Nullability" in m for m in mismatches)
        assert any("Missing table: token_blocklist" in m for m in mismatches)

        # Must refuse to stamp even with allow_auto_stamp=True
        assert stamp_baseline(db_url) == 1
        assert _get_version(engine) is None
        assert upgrade_database(db_url, allow_auto_stamp=True) == 1
        assert _get_version(engine) is None
    finally:
        engine.dispose()


def test_legacy_matching_schema_stamps_without_losing_data(tmp_path):
    db_url = f"sqlite:///{tmp_path / 'legacy_match.db'}"
    engine = create_engine(db_url)
    try:
        model_db.metadata.create_all(engine)

        SessionLocal = sessionmaker(bind=engine)
        session = SessionLocal()
        user = User(username="keep_me", email="keep@example.com", password_hash="hash", role="user", is_fixed_admin=False)
        session.add(user)
        session.commit()
        case = Case(filename="cld_auth:jpg:keep", prediction="ringworm", reported_by_id=user.id)
        session.add(case)
        session.commit()
        session.close()

        # Without auto-stamp flag, upgrade stops safely on unversioned DB
        assert upgrade_database(db_url, allow_auto_stamp=False) == 1
        assert _get_version(engine) is None

        # Explicit stamp verifies schema and stamps baseline without touching data
        assert stamp_baseline(db_url) == 0
        assert _get_version(engine) == BASELINE_REVISION

        # Rerunning stamp and upgrade are clean no-ops preserving data
        assert stamp_baseline(db_url) == 0
        assert upgrade_database(db_url) == 0

        with engine.connect() as conn:
            assert conn.execute(text('SELECT username FROM "user"')).scalar() == "keep_me"
            assert conn.execute(text('SELECT filename FROM "case"')).scalar() == "cld_auth:jpg:keep"
    finally:
        engine.dispose()


def test_seed_admin_command_idempotent_and_prints_no_credentials(tmp_path, monkeypatch, capsys):
    db_url = f"sqlite:///{tmp_path / 'admin_seed.db'}"
    assert upgrade_database(db_url) == 0

    secret_user = "super_secret_admin_user"
    secret_email = "super-secret-admin@example.com"
    secret_pass = "UltraSecretAdminPass!999"

    monkeypatch.setenv("FIXED_ADMIN_USERNAME", secret_user)
    monkeypatch.setenv("FIXED_ADMIN_EMAIL", secret_email)
    monkeypatch.setenv("FIXED_ADMIN_PASSWORD", secret_pass)

    # First run creates admin
    assert run_seed_admin(db_url) == 0
    out1 = capsys.readouterr().out
    assert secret_user not in out1
    assert secret_email not in out1
    assert secret_pass not in out1

    # Rerun updates/syncs without creating duplicates or printing secrets
    new_pass = "RotatedSecretAdminPass!888"
    monkeypatch.setenv("FIXED_ADMIN_USERNAME", "rotated_admin_user")
    monkeypatch.setenv("FIXED_ADMIN_PASSWORD", new_pass)
    assert run_seed_admin(db_url) == 0
    out2 = capsys.readouterr().out
    assert "rotated_admin_user" not in out2
    assert secret_email not in out2
    assert new_pass not in out2

    engine = create_engine(db_url)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        admins = session.query(User).filter_by(is_fixed_admin=True).all()
        assert len(admins) == 1
        assert admins[0].username == "rotated_admin_user"
        assert admins[0].role == "admin"
        assert admins[0].is_verified is True
        assert admins[0].check_password(new_pass)

        # Missing password fails loudly
        monkeypatch.delenv("FIXED_ADMIN_PASSWORD", raising=False)
        with pytest.raises(RuntimeError, match="FIXED_ADMIN_PASSWORD"):
            seed_fixed_admin_session(session)
    finally:
        session.close()
        engine.dispose()


def test_flask_cli_seed_admin_command(app, db, monkeypatch):
    secret_user = "cli_admin_user"
    secret_email = "cli_admin@example.com"
    secret_pass = "CliAdminSecret!777"
    monkeypatch.setenv("FIXED_ADMIN_USERNAME", secret_user)
    monkeypatch.setenv("FIXED_ADMIN_EMAIL", secret_email)
    monkeypatch.setenv("FIXED_ADMIN_PASSWORD", secret_pass)

    runner = app.test_cli_runner()
    result = runner.invoke(args=["seed-admin"])
    assert result.exit_code == 0
    assert secret_user not in result.output
    assert secret_email not in result.output
    assert secret_pass not in result.output

    with app.app_context():
        admins = db.session.query(User).filter_by(is_fixed_admin=True).all()
        assert len(admins) == 1
        assert admins[0].check_password(secret_pass)
