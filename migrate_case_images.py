"""Migrate existing PawCare case images to Cloudinary authenticated delivery.

Standalone script (does not import app.py or trigger startup migrations/ML loading).
Dry-run by default: sets the database session to read-only and makes zero
Cloudinary or database mutations unless --execute and --confirm-migrate are passed.

Usage:
  python migrate_case_images.py
  python migrate_case_images.py --execute --confirm-migrate
"""

import argparse
import os
import sys
from collections import defaultdict
from urllib.parse import urlparse

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from config import UPLOAD_FOLDER, load_dotenv_if_present
from models import Case
from utils.case_media import (
    extract_legacy_cloudinary_public_id,
    format_authenticated_case_ref,
    is_authenticated_case_ref,
)


def _set_session_read_only(session, engine):
    dialect = engine.dialect.name
    if dialect == "postgresql":
        session.execute(text("SET TRANSACTION READ ONLY"))
    elif dialect == "sqlite":
        session.execute(text("PRAGMA query_only = ON"))


def _group_cases_by_filename(cases):
    grouped = defaultdict(list)
    for case in cases:
        if case.filename:
            grouped[case.filename].append(case)
    return grouped


def migrate_case_images(
    session,
    *,
    execute=False,
    upload_folder=UPLOAD_FOLDER,
    cloud_name=None,
    cloudinary_uploader=None,
    cloudinary_api=None,
    not_found_exc=None,
):
    """Inspect or migrate Case.filename references to authenticated Cloudinary assets.

    Returns a summary dict containing only counts and case IDs (never raw URLs,
    filenames, or credentials).
    """
    summary = {
        "dry_run": not execute,
        "already_migrated_cases": 0,
        "cloudinary_assets_planned": 0,
        "cloudinary_assets_migrated": 0,
        "cloudinary_assets_already_authenticated": 0,
        "local_files_planned": 0,
        "local_files_migrated": 0,
        "local_files_missing": 0,
        "skipped_unknown_cases": 0,
        "updated_cases": 0,
        "failed_groups": [],
    }

    cases = session.query(Case).order_by(Case.id.asc()).all()
    grouped = _group_cases_by_filename(cases)

    for stored_ref, group_cases in grouped.items():
        case_ids = [c.id for c in group_cases]

        if is_authenticated_case_ref(stored_ref):
            summary["already_migrated_cases"] += len(group_cases)
            continue

        extracted = extract_legacy_cloudinary_public_id(stored_ref, expected_cloud_name=cloud_name)
        if extracted:
            public_id, fmt = extracted
            new_ref = format_authenticated_case_ref(public_id, fmt)
            if not execute:
                summary["cloudinary_assets_planned"] += 1
                print(f"[DRY-RUN] Would migrate public Cloudinary asset for case(s) {case_ids} (invalidate=True)")
                continue

            try:
                already_auth = False
                try:
                    cloudinary_uploader.rename(
                        public_id,
                        public_id,
                        resource_type="image",
                        type="upload",
                        to_type="authenticated",
                        invalidate=True,
                    )
                except Exception as exc:
                    is_not_found = (
                        not_found_exc is not None and isinstance(exc, not_found_exc)
                    ) or exc.__class__.__name__ == "NotFound"
                    if not is_not_found:
                        raise
                    # Safe rerun: asset may already have been renamed to authenticated
                    # in an earlier interrupted run.
                    cloudinary_api.resource(
                        public_id,
                        resource_type="image",
                        type="authenticated",
                    )
                    already_auth = True

                for case in group_cases:
                    case.filename = new_ref
                session.commit()

                if already_auth:
                    summary["cloudinary_assets_already_authenticated"] += 1
                else:
                    summary["cloudinary_assets_migrated"] += 1
                summary["updated_cases"] += len(group_cases)
                print(f"[MIGRATED] Updated case(s) {case_ids} to authenticated Cloudinary asset")
            except Exception as exc:
                session.rollback()
                summary["failed_groups"].append({"case_ids": case_ids, "reason": exc.__class__.__name__})
                print(f"[ERROR] Failed migrating Cloudinary asset for case(s) {case_ids}: {exc.__class__.__name__}")
            continue

        parsed = urlparse(stored_ref)
        if not parsed.scheme and not parsed.netloc:
            local_path = os.path.join(upload_folder, os.path.basename(stored_ref))
            if not os.path.isfile(local_path):
                summary["local_files_missing"] += 1
                print(f"[MISSING] Local file missing for case(s) {case_ids}; left unchanged")
                continue

            if not execute:
                summary["local_files_planned"] += 1
                print(f"[DRY-RUN] Would upload local file as authenticated asset for case(s) {case_ids}")
                continue

            try:
                with open(local_path, "rb") as f:
                    upload_result = cloudinary_uploader.upload(
                        f,
                        folder="pawcare/cases",
                        resource_type="image",
                        type="authenticated",
                    )
                public_id = upload_result.get("public_id")
                fmt = upload_result.get("format") or ""
                if not public_id:
                    raise RuntimeError("Missing public_id in upload response")
                new_ref = format_authenticated_case_ref(public_id, fmt)
                for case in group_cases:
                    case.filename = new_ref
                session.commit()
                summary["local_files_migrated"] += 1
                summary["updated_cases"] += len(group_cases)
                print(f"[MIGRATED] Uploaded local file for case(s) {case_ids} as authenticated asset")
            except Exception as exc:
                session.rollback()
                summary["failed_groups"].append({"case_ids": case_ids, "reason": exc.__class__.__name__})
                print(f"[ERROR] Failed migrating local file for case(s) {case_ids}: {exc.__class__.__name__}")
            continue

        summary["skipped_unknown_cases"] += len(group_cases)
        print(f"[SKIP] Unsupported reference format for case(s) {case_ids}")

    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Migrate existing PawCare case images to Cloudinary authenticated delivery."
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Perform actual Cloudinary and database changes (requires --confirm-migrate).",
    )
    parser.add_argument(
        "--confirm-migrate",
        action="store_true",
        help="Explicit confirmation flag required alongside --execute.",
    )
    args = parser.parse_args(argv)

    if args.execute and not args.confirm_migrate:
        print("Refusing to execute without --confirm-migrate.", file=sys.stderr)
        return 2

    load_dotenv_if_present()
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        print("DATABASE_URL is not set.", file=sys.stderr)
        return 1
    if database_url.startswith("postgres://"):
        database_url = database_url.replace("postgres://", "postgresql://", 1)

    cloud_name = os.environ.get("CLOUDINARY_CLOUD_NAME")
    cloudinary_uploader = None
    cloudinary_api = None
    not_found_exc = None

    if args.execute:
        if not (cloud_name and os.environ.get("CLOUDINARY_API_KEY") and os.environ.get("CLOUDINARY_API_SECRET")):
            print("Cloudinary credentials are required for --execute.", file=sys.stderr)
            return 1
        import cloudinary
        import cloudinary.api
        import cloudinary.exceptions
        import cloudinary.uploader

        cloudinary.config(
            cloud_name=cloud_name,
            api_key=os.environ.get("CLOUDINARY_API_KEY"),
            api_secret=os.environ.get("CLOUDINARY_API_SECRET"),
        )
        cloudinary_uploader = cloudinary.uploader
        cloudinary_api = cloudinary.api
        not_found_exc = cloudinary.exceptions.NotFound

    engine = create_engine(database_url, pool_pre_ping=True)
    SessionLocal = sessionmaker(bind=engine)
    session = SessionLocal()
    try:
        if not args.execute:
            _set_session_read_only(session, engine)
        summary = migrate_case_images(
            session,
            execute=args.execute,
            upload_folder=UPLOAD_FOLDER,
            cloud_name=cloud_name,
            cloudinary_uploader=cloudinary_uploader,
            cloudinary_api=cloudinary_api,
            not_found_exc=not_found_exc,
        )
        print("Summary:", summary)
        if args.execute:
            print("Note: Cloudinary CDN invalidation is asynchronous; cached public copies may briefly remain reachable until edge purge finishes.")
        return 1 if summary["failed_groups"] else 0
    finally:
        session.close()
        engine.dispose()


if __name__ == "__main__":
    raise SystemExit(main())
