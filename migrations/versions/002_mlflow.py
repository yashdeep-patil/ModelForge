"""MLflow references and explicit registry aliases.

Revision ID: 002_mlflow
"""
from alembic import op
import sqlalchemy as sa

revision = "002_mlflow"
down_revision = "001_initial"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("experiments", sa.Column("mlflow_run_id", sa.String(64), nullable=True))
    op.add_column("model_artifacts", sa.Column("registry_name", sa.String(100), nullable=True))
    op.add_column("model_artifacts", sa.Column("registry_version", sa.String(32), nullable=True))
    op.add_column("model_artifacts", sa.Column("bundle_sha256", sa.String(64), nullable=True))
    op.create_table("registry_aliases", sa.Column("registry_name", sa.String(100), primary_key=True), sa.Column("alias", sa.String(16), primary_key=True), sa.Column("model_id", sa.String(80), sa.ForeignKey("model_artifacts.id"), nullable=False), sa.Column("updated_at", sa.DateTime(), nullable=False), sa.CheckConstraint("alias IN ('candidate', 'champion')", name="ck_registry_alias"))
    op.create_index("ix_registry_aliases_model_id", "registry_aliases", ["model_id"])


def downgrade():
    op.drop_table("registry_aliases")
    op.drop_column("model_artifacts", "bundle_sha256")
    op.drop_column("model_artifacts", "registry_version")
    op.drop_column("model_artifacts", "registry_name")
    op.drop_column("experiments", "mlflow_run_id")
