"""Initial API tables.

Revision ID: 001_initial
"""
from alembic import op
import sqlalchemy as sa

revision = "001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table("datasets", sa.Column("id", sa.String(36), primary_key=True), sa.Column("path", sa.String(100), nullable=False, unique=True), sa.Column("sha256", sa.String(64), nullable=False), sa.Column("size_bytes", sa.Integer(), nullable=False), sa.Column("created_at", sa.DateTime(), nullable=False))
    op.create_index("ix_datasets_sha256", "datasets", ["sha256"])
    op.create_table("experiments", sa.Column("id", sa.String(36), primary_key=True), sa.Column("dataset_id", sa.String(36), sa.ForeignKey("datasets.id"), nullable=False), sa.Column("status", sa.String(16), nullable=False), sa.Column("config_json", sa.Text(), nullable=False), sa.Column("result_json", sa.Text()), sa.Column("error", sa.Text()), sa.Column("created_at", sa.DateTime(), nullable=False), sa.Column("updated_at", sa.DateTime(), nullable=False), sa.CheckConstraint("status IN ('queued', 'running', 'completed', 'failed', 'interrupted')", name="ck_experiment_status"))
    op.create_index("ix_experiments_dataset_id", "experiments", ["dataset_id"])
    op.create_index("ix_experiments_status", "experiments", ["status"])
    op.create_table("active_experiment", sa.Column("id", sa.Integer(), primary_key=True, autoincrement=False), sa.Column("experiment_id", sa.String(36), sa.ForeignKey("experiments.id"), nullable=False, unique=True), sa.CheckConstraint("id = 1", name="ck_single_active_slot"))
    op.create_table("model_artifacts", sa.Column("id", sa.String(80), primary_key=True), sa.Column("experiment_id", sa.String(36), sa.ForeignKey("experiments.id"), nullable=False, unique=True), sa.Column("created_at", sa.DateTime(), nullable=False))
    op.create_index("ix_model_artifacts_experiment_id", "model_artifacts", ["experiment_id"], unique=True)
    op.create_table("prediction_events", sa.Column("id", sa.String(36), primary_key=True), sa.Column("model_id", sa.String(80), sa.ForeignKey("model_artifacts.id"), nullable=False), sa.Column("row_count", sa.Integer(), nullable=False), sa.Column("duration_ms", sa.Float(), nullable=False), sa.Column("created_at", sa.DateTime(), nullable=False))
    op.create_index("ix_prediction_events_model_id", "prediction_events", ["model_id"])


def downgrade():
    for name in ("prediction_events", "model_artifacts", "active_experiment", "experiments", "datasets"):
        op.drop_table(name)
