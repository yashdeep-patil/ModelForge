"""Add model-version reference profiles and aggregate observation history."""
from alembic import op
import sqlalchemy as sa

revision = "004_monitoring"
down_revision = "003_model_checksum"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("prediction_events", sa.Column("status", sa.String(16), nullable=False, server_default="success"))
    op.create_table("monitoring_references", sa.Column("model_id", sa.String(80), sa.ForeignKey("model_artifacts.id"), primary_key=True), sa.Column("dataset_hash", sa.String(64), nullable=False), sa.Column("split_hash", sa.String(64), nullable=False), sa.Column("profile_json", sa.Text(), nullable=False), sa.Column("created_at", sa.DateTime(), nullable=False))
    op.create_table("monitoring_observations", sa.Column("id", sa.String(36), primary_key=True), sa.Column("model_id", sa.String(80), sa.ForeignKey("model_artifacts.id"), nullable=False), sa.Column("row_count", sa.Integer(), nullable=False), sa.Column("counts_json", sa.Text(), nullable=False), sa.Column("created_at", sa.DateTime(), nullable=False))
    op.create_index("ix_monitoring_observations_model_id", "monitoring_observations", ["model_id"])
    op.create_index("ix_monitoring_observations_created_at", "monitoring_observations", ["created_at"])


def downgrade():
    op.drop_table("monitoring_observations")
    op.drop_table("monitoring_references")
    if op.get_bind().dialect.name == "mssql":
        op.execute("""DECLARE @constraint_name sysname;
        SELECT @constraint_name = dc.name FROM sys.default_constraints AS dc
        JOIN sys.columns AS c ON c.default_object_id = dc.object_id
        WHERE dc.parent_object_id = OBJECT_ID('prediction_events') AND c.name = 'status';
        IF @constraint_name IS NOT NULL
            EXEC('ALTER TABLE prediction_events DROP CONSTRAINT ' + QUOTENAME(@constraint_name));""")
    op.drop_column("prediction_events", "status")
