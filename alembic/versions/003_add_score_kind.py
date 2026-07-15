"""Add score semantics to persisted classifications."""

from alembic import op
import sqlalchemy as sa

revision = "003_add_score_kind"
down_revision = "002_add_provenance"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("logs", sa.Column("score_kind", sa.String(80), nullable=True))


def downgrade() -> None:
    op.drop_column("logs", "score_kind")
