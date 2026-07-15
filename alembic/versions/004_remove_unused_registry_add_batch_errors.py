"""Persist terminal batch failure summaries."""

from alembic import op
import sqlalchemy as sa

revision = "004_add_batch_error_summary"
down_revision = "003_add_score_kind"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("batch_jobs", sa.Column("error_summary", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("batch_jobs", "error_summary")
