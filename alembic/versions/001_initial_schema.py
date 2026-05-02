"""Initial schema migration for ContextWatch."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB, UUID
from pgvector.sqlalchemy import Vector

revision = '001_initial_schema'
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    # Create extensions
    op.execute('CREATE EXTENSION IF NOT EXISTS vector')
    op.execute('CREATE EXTENSION IF NOT EXISTS "uuid-ossp"')

    # batch_jobs table
    op.create_table(
        'batch_jobs',
        sa.Column('id', UUID(as_uuid=True), primary_key=True, server_default=sa.text('uuid_generate_v4()')),
        sa.Column('file_name', sa.String(255), nullable=True),
        sa.Column('total_logs', sa.Integer(), nullable=False, server_default=sa.text('0')),
        sa.Column('processed_logs', sa.Integer(), nullable=False, server_default=sa.text('0')),
        sa.Column('failed_logs', sa.Integer(), nullable=False, server_default=sa.text('0')),
        sa.Column('status', sa.String(20), nullable=False, server_default=sa.text("'PENDING'")),
        sa.Column('started_at', sa.TIMESTAMP(timezone=True), nullable=False, server_default=sa.text('NOW()')),
        sa.Column('completed_at', sa.TIMESTAMP(timezone=True), nullable=True),
    )

    # logs table
    op.create_table(
        'logs',
        sa.Column('id', UUID(as_uuid=True), primary_key=True, server_default=sa.text('uuid_generate_v4()')),
        sa.Column('raw_log', JSONB(), nullable=False),
        sa.Column('normalized_text', sa.Text(), nullable=False),
        sa.Column('source_system', sa.String(10), nullable=False),
        sa.Column('session_id', sa.String(255), nullable=True),
        sa.Column('log_timestamp', sa.TIMESTAMP(timezone=True), nullable=True),
        sa.Column('embedding', Vector(128), nullable=True),
        sa.Column('anomaly_class', sa.String(40), nullable=False),
        sa.Column('confidence', sa.Float(), nullable=True),
        sa.Column('class_probs', JSONB(), nullable=True),
        sa.Column('batch_job_id', UUID(as_uuid=True), nullable=True),
        sa.Column('created_at', sa.TIMESTAMP(timezone=True), nullable=False, server_default=sa.text('NOW()')),
        sa.ForeignKeyConstraint(['batch_job_id'], ['batch_jobs.id'], ondelete='SET NULL'),
    )

    # model_registry table
    op.create_table(
        'model_registry',
        sa.Column('id', UUID(as_uuid=True), primary_key=True, server_default=sa.text('uuid_generate_v4()')),
        sa.Column('model_name', sa.String(255), nullable=False),
        sa.Column('base_model', sa.String(255), nullable=False),
        sa.Column('adapter_path', sa.String(500), nullable=False),
        sa.Column('lora_rank', sa.Integer(), nullable=True),
        sa.Column('lora_alpha', sa.Float(), nullable=True),
        sa.Column('f1_score', sa.Float(), nullable=True),
        sa.Column('accuracy', sa.Float(), nullable=True),
        sa.Column('precision_score', sa.Float(), nullable=True),
        sa.Column('recall_score', sa.Float(), nullable=True),
        sa.Column('is_active', sa.Boolean(), nullable=False, server_default=sa.text('false')),
        sa.Column('trained_at', sa.TIMESTAMP(timezone=True), nullable=False, server_default=sa.text('NOW()')),
    )

    # Indexes
    op.create_index('idx_logs_anomaly_class', 'logs', ['anomaly_class'])
    op.create_index('idx_logs_source_system', 'logs', ['source_system'])
    op.create_index('idx_logs_batch_job_id', 'logs', ['batch_job_id'])
    op.execute('CREATE INDEX idx_logs_created_at_desc ON logs (created_at DESC)')

    # ivfflat index on embedding vector
    op.execute("CREATE INDEX idx_logs_embedding ON logs USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)")


def downgrade():
    op.execute('DROP INDEX IF EXISTS idx_logs_created_at_desc')
    op.drop_index('idx_logs_embedding')
    op.drop_index('idx_logs_batch_job_id')
    op.drop_index('idx_logs_source_system')
    op.drop_index('idx_logs_anomaly_class')
    op.drop_table('model_registry')
    op.drop_table('logs')
    op.drop_table('batch_jobs')
    op.execute('DROP EXTENSION IF EXISTS vector')
    op.execute('DROP EXTENSION IF EXISTS "uuid-ossp"')
