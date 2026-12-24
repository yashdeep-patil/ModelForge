"""Persist the independent MLflow model checksum.

Revision ID: 003_model_checksum
"""
from alembic import op
import sqlalchemy as sa

revision = "003_model_checksum"
down_revision = "002_mlflow"
branch_labels = None
depends_on = None


def upgrade():
    # Early local 002 deployments already contained this column.
    if "model_sha256" not in {column["name"] for column in sa.inspect(op.get_bind()).get_columns("model_artifacts")}:
        op.add_column("model_artifacts", sa.Column("model_sha256", sa.String(64), nullable=True))


def downgrade():
    op.drop_column("model_artifacts", "model_sha256")
