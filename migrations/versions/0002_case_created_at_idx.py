"""Add index on case.created_at for time-windowed cluster queries.

Revision ID: 0002_case_created_at_idx
Revises: 0001_baseline
Create Date: 2026-12-23
"""

from alembic import op

revision = "0002_case_created_at_idx"
down_revision = "0001_baseline"
branch_labels = None
depends_on = None


def upgrade():
    op.create_index("ix_case_created_at", "case", ["created_at"], unique=False, if_not_exists=True)


def downgrade():
    op.drop_index("ix_case_created_at", table_name="case", if_exists=True)
