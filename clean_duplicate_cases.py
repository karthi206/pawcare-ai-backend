"""
PawCare AI - Duplicate Case Cleanup Utility
Sentinel (Security & QA) Runbook Script

Standalone SQLAlchemy utility that identifies and optionally removes duplicate
Case rows in SQLite or PostgreSQL without importing app.py (no create_all,
startup migrations, admin seeding, or ONNX model loading).

Usage:
  Dry run (strictly read-only inspection + local backup export):
    python clean_duplicate_cases.py

  Execute removal (requires BOTH --execute and --confirm-delete):
    python clean_duplicate_cases.py --execute --confirm-delete
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone

from sqlalchemy import create_engine, delete, select, text
from sqlalchemy.orm import Session

# Add backend directory to path so `from models import Case` works from any cwd
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from models import Case  # noqa: E402

DEFAULT_WINDOW_SECONDS = 60
DEFAULT_BACKUP_DIR = os.path.join(BACKEND_DIR, "export")


def _load_database_url_from_dotenv_if_needed():
    """Populate DATABASE_URL from backend/.env only if absent from os.environ.

    Never reads or prints secret values; returns None when unset.
    """
    if os.environ.get("DATABASE_URL"):
        return os.environ["DATABASE_URL"]

    env_path = os.path.join(BACKEND_DIR, ".env")
    if os.path.isfile(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped and not stripped.startswith("#") and "=" in stripped:
                    key, val = stripped.split("=", 1)
                    if key.strip() == "DATABASE_URL":
                        cleaned = val.strip().strip('"').strip("'")
                        if cleaned:
                            return cleaned
    return None


def normalize_database_url(database_url: str) -> str:
    """Normalize legacy postgres:// URLs for SQLAlchemy 2.x."""
    if not database_url:
        raise RuntimeError(
            "DATABASE_URL is not set. Refusing to run without an explicit target database."
        )
    if database_url.startswith("postgres://"):
        return database_url.replace("postgres://", "postgresql://", 1)
    return database_url


def create_standalone_engine(database_url: str):
    """Create a standalone SQLAlchemy engine without touching Flask app state."""
    normalized = normalize_database_url(database_url)
    engine_kwargs = {"pool_pre_ping": True}
    if normalized.startswith("postgresql://"):
        engine_kwargs["pool_recycle"] = 280
    return create_engine(normalized, **engine_kwargs)


def configure_read_only_session(session: Session, dialect_name: str):
    """Enforce read-only mode on the session where supported by the dialect."""
    if dialect_name == "postgresql":
        session.execute(text("SET TRANSACTION READ ONLY"))
    elif dialect_name == "sqlite":
        session.execute(text("PRAGMA query_only = ON"))


def build_case_group_key(case: Case) -> tuple:
    """Build the duplicate-identity tuple for a Case row.

    Requires matching image filename, prediction, rounded confidence,
    reported_by_id, and location fields (location string, latitude, longitude)
    so distinct users or distinct locations are never merged.
    """
    conf = round(case.confidence, 4) if case.confidence is not None else None
    lat = round(case.latitude, 6) if case.latitude is not None else None
    lng = round(case.longitude, 6) if case.longitude is not None else None
    return (
        case.filename,
        case.prediction,
        conf,
        case.reported_by_id,
        case.location,
        lat,
        lng,
    )


def find_duplicate_clusters(cases, window_seconds: int = DEFAULT_WINDOW_SECONDS):
    """Group Case rows into duplicate clusters using a rolling time window.

    Cases with identical non-time identity fields are sorted chronologically
    and grouped if created_at falls within `window_seconds` of the cluster's
    earliest record. Returns a list of (canonical_case, [duplicate_cases...]).
    """
    buckets = defaultdict(list)
    for case in cases:
        buckets[build_case_group_key(case)].append(case)

    duplicate_clusters = []
    for group in buckets.values():
        if len(group) < 2:
            continue

        no_date_rows = [c for c in group if c.created_at is None]
        dated_rows = sorted(
            [c for c in group if c.created_at is not None],
            key=lambda c: (c.created_at, c.id),
        )

        # Sub-cluster dated rows by time window relative to cluster anchor
        if dated_rows:
            current_cluster = [dated_rows[0]]
            for candidate in dated_rows[1:]:
                delta_s = (candidate.created_at - current_cluster[0].created_at).total_seconds()
                if delta_s <= window_seconds:
                    current_cluster.append(candidate)
                else:
                    if len(current_cluster) > 1:
                        duplicate_clusters.append((current_cluster[0], current_cluster[1:]))
                    current_cluster = [candidate]
            if len(current_cluster) > 1:
                duplicate_clusters.append((current_cluster[0], current_cluster[1:]))

        # Rows missing created_at cannot be compared by timestamp; group only among themselves
        if len(no_date_rows) > 1:
            no_date_sorted = sorted(no_date_rows, key=lambda c: c.id)
            duplicate_clusters.append((no_date_sorted[0], no_date_sorted[1:]))

    # Sort final clusters deterministically by canonical ID
    duplicate_clusters.sort(key=lambda pair: pair[0].id)
    return duplicate_clusters


def serialize_case_row(case: Case) -> dict:
    """Serialize a Case row to a JSON-safe dictionary for local backup export."""
    return {
        "id": case.id,
        "filename": case.filename,
        "prediction": case.prediction,
        "confidence": case.confidence,
        "is_uncertain": case.is_uncertain,
        "status": case.status,
        "location": case.location,
        "latitude": case.latitude,
        "longitude": case.longitude,
        "created_at": case.created_at.isoformat() if case.created_at else None,
        "vet_confirmed_label": case.vet_confirmed_label,
        "reviewed_by_id": case.reviewed_by_id,
        "reported_by_id": case.reported_by_id,
        "image_hash": case.image_hash,
        "model_version": case.model_version,
        "ood_distance": case.ood_distance,
    }


def export_backup(rows_to_delete, backup_path: str) -> str:
    """Write rows scheduled for deletion to a local plain-text JSON backup."""
    os.makedirs(os.path.dirname(os.path.abspath(backup_path)), exist_ok=True)
    payload = {
        "exported_at_utc": datetime.now(timezone.utc).isoformat(),
        "row_count": len(rows_to_delete),
        "rows": [serialize_case_row(row) for row in rows_to_delete],
    }
    with open(backup_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return backup_path


def verify_same_session_backup(backup_path: str, expected_ids: list[int]) -> bool:
    """Confirm a valid backup from the current session exists and covers all IDs."""
    if not backup_path or not os.path.isfile(backup_path):
        return False
    try:
        with open(backup_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        backed_up_ids = {row["id"] for row in data.get("rows", [])}
        return set(expected_ids).issubset(backed_up_ids) and len(expected_ids) > 0
    except Exception:
        return False


def _fmt_ts(dt) -> str:
    return dt.isoformat() if dt else "no-date"


def find_and_clean_duplicates(
    database_url: str = None,
    execute: bool = False,
    confirm_delete: bool = False,
    window_seconds: int = DEFAULT_WINDOW_SECONDS,
    backup_dir: str = DEFAULT_BACKUP_DIR,
    backup_path: str = None,
    create_backup: bool = True,
    session_override: Session = None,
) -> dict:
    """Inspect and optionally delete duplicate Case rows safely.

    Console output prints only cluster IDs, row IDs, timestamps, and counts
    (never filenames, Cloudinary URLs, locations, coordinates, or secrets).
    """
    if execute and not confirm_delete:
        raise ValueError(
            "Refusing to execute deletion: --execute requires --confirm-delete."
        )

    owns_session = session_override is None
    engine = None
    if owns_session:
        db_url = database_url or _load_database_url_from_dotenv_if_needed()
        engine = create_standalone_engine(db_url)
        session = Session(engine)
    else:
        session = session_override

    try:
        if not execute:
            dialect_name = session.bind.dialect.name if session.bind else ""
            configure_read_only_session(session, dialect_name)

        cases = session.scalars(select(Case).order_by(Case.id.asc())).all()
        print(f"[*] Total cases inspected: {len(cases)}")

        clusters = find_duplicate_clusters(cases, window_seconds=window_seconds)
        rows_to_delete = [dup for _, dups in clusters for dup in dups]
        ids_to_delete = [dup.id for dup in rows_to_delete]

        for cluster_idx, (canonical, dups) in enumerate(clusters, start=1):
            dup_summary = ", ".join(f"{d.id} ({_fmt_ts(d.created_at)})" for d in dups)
            print(
                f"[!] Cluster #{cluster_idx}: "
                f"keep_id={canonical.id} ({_fmt_ts(canonical.created_at)}) | "
                f"delete_ids=[{dup_summary}] | count={len(dups)}"
            )

        print("=" * 50)
        print(
            f"Summary: Found {len(ids_to_delete)} duplicate row(s) "
            f"across {len(clusters)} cluster(s)."
        )

        if not ids_to_delete:
            print("[+] Database is clean. No duplicate cases found.")
            if not execute:
                session.rollback()
            return {
                "total_cases": len(cases),
                "cluster_count": 0,
                "duplicate_count": 0,
                "ids_to_delete": [],
                "backup_path": None,
                "deleted_count": 0,
            }

        resolved_backup_path = None
        if create_backup:
            if backup_path is None:
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                backup_path = os.path.join(
                    backup_dir, f"duplicate_cases_backup_{stamp}.json"
                )
            resolved_backup_path = export_backup(rows_to_delete, backup_path)
            print(f"[*] Exported backup of {len(rows_to_delete)} row(s) to: {resolved_backup_path}")

        if not execute:
            session.rollback()
            print("[?] Dry-run mode completed (read-only, no commit). No records deleted.")
            print("    To delete, pass both --execute and --confirm-delete.")
            return {
                "total_cases": len(cases),
                "cluster_count": len(clusters),
                "duplicate_count": len(ids_to_delete),
                "ids_to_delete": ids_to_delete,
                "backup_path": resolved_backup_path,
                "deleted_count": 0,
            }

        # Refuse --execute unless a verified backup from this same session exists
        if not verify_same_session_backup(resolved_backup_path, ids_to_delete):
            session.rollback()
            raise RuntimeError(
                "Refusing to delete: a verified same-session backup file is required."
            )

        result = session.execute(delete(Case).where(Case.id.in_(ids_to_delete)))
        session.commit()
        deleted_count = int(result.rowcount or len(ids_to_delete))
        print(f"[+] Deleted {deleted_count} duplicate row(s) from database.")
        return {
            "total_cases": len(cases),
            "cluster_count": len(clusters),
            "duplicate_count": len(ids_to_delete),
            "ids_to_delete": ids_to_delete,
            "backup_path": resolved_backup_path,
            "deleted_count": deleted_count,
        }
    finally:
        if owns_session:
            session.close()
            if engine is not None:
                engine.dispose()


def main():
    parser = argparse.ArgumentParser(
        description="Safely inspect and deduplicate Case records."
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Delete duplicate rows (must be paired with --confirm-delete).",
    )
    parser.add_argument(
        "--confirm-delete",
        action="store_true",
        help="Explicit confirmation required to permit deletion with --execute.",
    )
    parser.add_argument(
        "--window-seconds",
        type=int,
        default=DEFAULT_WINDOW_SECONDS,
        help="Max seconds between duplicate timestamps (default: 60).",
    )
    parser.add_argument(
        "--backup-dir",
        default=DEFAULT_BACKUP_DIR,
        help="Directory to write plain-text backup JSON (default: backend/export).",
    )
    args = parser.parse_args()

    try:
        find_and_clean_duplicates(
            execute=args.execute,
            confirm_delete=args.confirm_delete,
            window_seconds=args.window_seconds,
            backup_dir=args.backup_dir,
        )
    except Exception as exc:
        print(f"[!] Aborted: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
