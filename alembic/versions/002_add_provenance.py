"""Add detector provenance columns to logs.

Records *which* detector classified each log and the specific validator/rule that
fired, so the decision is auditable in the DB and surfaceable in the UI. Previously
these were computed in the classifier but dropped before persistence.
"""

from alembic import op
import sqlalchemy as sa

revision = '002_add_provenance'
down_revision = '001_initial_schema'
branch_labels = None
depends_on = None


def upgrade():
    op.add_column('logs', sa.Column('classified_by', sa.String(40), nullable=True))
    op.add_column('logs', sa.Column('rule_name', sa.String(120), nullable=True))
    op.create_index('idx_logs_classified_by', 'logs', ['classified_by'])


def downgrade():
    op.drop_index('idx_logs_classified_by', table_name='logs')
    op.drop_column('logs', 'rule_name')
    op.drop_column('logs', 'classified_by')
