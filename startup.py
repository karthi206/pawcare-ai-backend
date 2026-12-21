import os

from models import User


def seed_fixed_admin_session(session):
    """Create or sync the permanent admin account using a SQLAlchemy session.

    Reads credentials exclusively from environment variables and never prints
    any username, email, or password. Safe to rerun (idempotent).
    Returns 'created' or 'synchronized'.
    """
    fixed_username = os.environ.get("FIXED_ADMIN_USERNAME", "admin")
    fixed_password = os.environ.get("FIXED_ADMIN_PASSWORD")
    fixed_email = os.environ.get("FIXED_ADMIN_EMAIL", "admin@pawcare.local")

    if not fixed_password:
        raise RuntimeError("FIXED_ADMIN_PASSWORD must be configured")

    existing_admin = session.query(User).filter_by(is_fixed_admin=True).first()

    if not existing_admin:
        legacy_match = session.query(User).filter(
            (User.username == fixed_username) | (User.email == fixed_email)
        ).first()
        if legacy_match:
            legacy_match.username = fixed_username
            legacy_match.email = fixed_email
            legacy_match.role = "admin"
            legacy_match.is_verified = True
            legacy_match.is_fixed_admin = True
            legacy_match.set_password(fixed_password)
            session.commit()
            return "synchronized"

        new_admin = User(
            username=fixed_username,
            email=fixed_email,
            role="admin",
            is_verified=True,
            is_fixed_admin=True,
        )
        new_admin.set_password(fixed_password)
        session.add(new_admin)
        session.commit()
        return "created"

    existing_admin.username = fixed_username
    existing_admin.email = fixed_email
    existing_admin.role = "admin"
    existing_admin.is_verified = True
    existing_admin.set_password(fixed_password)
    session.commit()
    return "synchronized"


def seed_fixed_admin(db):
    """Create or sync the permanent admin account using Flask-SQLAlchemy db."""
    return seed_fixed_admin_session(db.session)
