"""Database migration, baseline verification, and admin seeding CLI.

Standalone: never imports app.py or loads ML models.

Commands:
  python manage_db.py check           Compare DB schema against models (read-only)
  python manage_db.py stamp-baseline  Verify schema matches baseline, then stamp 0001_baseline
  python manage_db.py upgrade         Run Alembic migrations to head (stops on unversioned legacy DB)
  python manage_db.py seed-admin      Idempotently create/sync fixed admin from env (no secrets printed)
"""

import argparse
import os
import sys

from alembic import command
from alembic.config import Config as AlembicConfig
from sqlalchemy import Boolean, DateTime, Float, Integer, String, create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import load_dotenv_if_present  # noqa: E402
from models import db  # noqa: E402
from startup import seed_fixed_admin_session  # noqa: E402

BASELINE_REVISION = "0001_baseline"
ALEMBIC_INI_PATH = os.path.join(BASE_DIR, "alembic.ini")
MIGRATIONS_DIR = os.path.join(BASE_DIR, "migrations")


def _get_database_url(explicit_url=None):
    load_dotenv_if_present()
    url = explicit_url or os.environ.get("DATABASE_URL")
    if not url:
        raise RuntimeError("DATABASE_URL is not set.")
    if url.startswith("postgres://"):
        url = url.replace("postgres://", "postgresql://", 1)
    return url


def _build_alembic_config(database_url):
    cfg = AlembicConfig(ALEMBIC_INI_PATH)
    cfg.set_main_option("script_location", MIGRATIONS_DIR)
    cfg.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    return cfg


def _normalize_type(sql_type):
    if isinstance(sql_type, Boolean):
        return ("bool", None)
    if isinstance(sql_type, Integer):
        return ("int", None)
    if isinstance(sql_type, Float):
        return ("float", None)
    if isinstance(sql_type, DateTime):
        return ("datetime", None)
    if isinstance(sql_type, String):
        return ("string", getattr(sql_type, "length", None))

    text_type = str(sql_type).upper()
    if "BOOL" in text_type:
        return ("bool", None)
    if "INT" in text_type:
        return ("int", None)
    if any(k in text_type for k in ("FLOAT", "DOUBLE", "REAL", "NUMERIC")):
        return ("float", None)
    if "TIMESTAMP" in text_type or "DATETIME" in text_type:
        return ("datetime", None)
    if "CHAR" in text_type or "TEXT" in text_type:
        length = getattr(sql_type, "length", None)
        return ("string", length)
    return (text_type, None)


def compare_schema_with_metadata(engine, metadata=None):
    """Return a list of schema mismatches between the live DB and SQLAlchemy metadata."""
    target_meta = metadata or db.metadata
    inspector = inspect(engine)
    existing_tables = set(inspector.get_table_names())
    mismatches = []

    for table_name, table in sorted(target_meta.tables.items()):
        if table_name not in existing_tables:
            mismatches.append(f"Missing table: {table_name}")
            continue

        actual_cols = {col["name"]: col for col in inspector.get_columns(table_name)}
        expected_cols = {col.name: col for col in table.columns}

        for col_name, expected_col in expected_cols.items():
            if col_name not in actual_cols:
                mismatches.append(f"Missing column: {table_name}.{col_name}")
                continue
            actual_col = actual_cols[col_name]

            exp_family, exp_len = _normalize_type(expected_col.type)
            act_family, act_len = _normalize_type(actual_col["type"])
            if exp_family != act_family:
                mismatches.append(
                    f"Type mismatch: {table_name}.{col_name} expected {exp_family}, got {act_family}"
                )
            elif exp_family == "string" and exp_len and act_len and act_len != exp_len:
                mismatches.append(
                    f"Length mismatch: {table_name}.{col_name} expected {exp_len}, got {act_len}"
                )

            # Skip nullability mismatch for primary keys (SQLite reports INTEGER PK as nullable)
            if not expected_col.primary_key:
                exp_null = bool(expected_col.nullable)
                act_null = bool(actual_col.get("nullable", True))
                if exp_null != act_null:
                    mismatches.append(
                        f"Nullability mismatch: {table_name}.{col_name} expected nullable={exp_null}, got {act_null}"
                    )

        # Unique constraints / unique indexes
        actual_unique_sets = set()
        for uc in inspector.get_unique_constraints(table_name):
            cols = tuple(uc.get("column_names") or [])
            if cols:
                actual_unique_sets.add(cols)
        actual_index_sets = set()
        for idx in inspector.get_indexes(table_name):
            cols = tuple(idx.get("column_names") or [])
            if cols:
                actual_index_sets.add(cols)
                if idx.get("unique"):
                    actual_unique_sets.add(cols)

        for col in table.columns:
            if col.unique and (col.name,) not in actual_unique_sets:
                mismatches.append(f"Missing unique constraint: {table_name}({col.name})")

        for constraint in table.constraints:
            if constraint.__class__.__name__ == "UniqueConstraint":
                cols = tuple(c.name for c in constraint.columns)
                if cols and cols not in actual_unique_sets:
                    mismatches.append(f"Missing unique constraint: {table_name}({', '.join(cols)})")

        for index in table.indexes:
            cols = tuple(c.name for c in index.columns)
            if index.unique:
                if cols and cols not in actual_unique_sets:
                    mismatches.append(f"Missing unique index: {table_name}({', '.join(cols)})")
            else:
                if cols and cols not in actual_index_sets:
                    mismatches.append(f"Missing index: {table_name}({', '.join(cols)})")

    return mismatches


def _get_alembic_version(engine):
    inspector = inspect(engine)
    if "alembic_version" not in inspector.get_table_names():
        return None
    with engine.connect() as conn:
        row = conn.execute(text("SELECT version_num FROM alembic_version")).first()
        return row[0] if row else None


def _has_any_app_table(engine):
    inspector = inspect(engine)
    existing = set(inspector.get_table_names())
    return bool(existing.intersection(db.metadata.tables.keys()))


def stamp_baseline(database_url=None):
    url = _get_database_url(database_url)
    engine = create_engine(url, pool_pre_ping=True)
    try:
        current_rev = _get_alembic_version(engine)
        if current_rev:
            print(f"Database is already versioned at {current_rev}; skipping stamp.")
            return 0

        mismatches = compare_schema_with_metadata(engine)
        if mismatches:
            print("Schema mismatch detected; refusing to stamp baseline:", file=sys.stderr)
            for item in mismatches:
                print(f"  - {item}", file=sys.stderr)
            return 1

        cfg = _build_alembic_config(url)
        command.stamp(cfg, BASELINE_REVISION)
        print(f"Schema matches baseline. Stamped database at {BASELINE_REVISION}.")
        return 0
    finally:
        engine.dispose()


def upgrade_database(database_url=None, allow_auto_stamp=False):
    url = _get_database_url(database_url)
    engine = create_engine(url, pool_pre_ping=True)
    try:
        current_rev = _get_alembic_version(engine)
        has_app_tables = _has_any_app_table(engine)

        if not current_rev and has_app_tables:
            mismatches = compare_schema_with_metadata(engine)
            if mismatches:
                print(
                    "Existing unversioned database schema does not match baseline; stopping.",
                    file=sys.stderr,
                )
                for item in mismatches:
                    print(f"  - {item}", file=sys.stderr)
                return 1
            if not allow_auto_stamp:
                print(
                    "Existing unversioned database matches baseline but has no alembic_version. "
                    "Run 'python manage_db.py stamp-baseline' (or set ALLOW_AUTO_STAMP_BASELINE=true once).",
                    file=sys.stderr,
                )
                return 1
            cfg = _build_alembic_config(url)
            command.stamp(cfg, BASELINE_REVISION)
            print(f"Stamped matching unversioned database at {BASELINE_REVISION}.")

        cfg = _build_alembic_config(url)
        command.upgrade(cfg, "head")
        print("Database migrations applied to head.")
        return 0
    finally:
        engine.dispose()


def run_seed_admin(database_url=None):
    url = _get_database_url(database_url)
    engine = create_engine(url, pool_pre_ping=True)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        action = seed_fixed_admin_session(session)
        print(f"Admin account {action}.")
        return 0
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
        engine.dispose()


def main(argv=None):
    parser = argparse.ArgumentParser(description="PawCare database management CLI")
    parser.add_argument(
        "command",
        choices=["check", "stamp-baseline", "upgrade", "seed-admin"],
        help="Database operation to perform.",
    )
    args = parser.parse_args(argv)

    if args.command == "check":
        url = _get_database_url()
        engine = create_engine(url, pool_pre_ping=True)
        try:
            mismatches = compare_schema_with_metadata(engine)
            if mismatches:
                print("Schema mismatches found:", file=sys.stderr)
                for item in mismatches:
                    print(f"  - {item}", file=sys.stderr)
                return 1
            print("Schema matches baseline metadata.")
            return 0
        finally:
            engine.dispose()

    if args.command == "stamp-baseline":
        return stamp_baseline()

    if args.command == "upgrade":
        allow_auto_stamp = os.environ.get("ALLOW_AUTO_STAMP_BASELINE", "").strip().lower() == "true"
        return upgrade_database(allow_auto_stamp=allow_auto_stamp)

    if args.command == "seed-admin":
        return run_seed_admin()

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
