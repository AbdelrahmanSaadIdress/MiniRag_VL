"""add semantic cache embedding

Revision ID: b7c4d2e8f1a9
Revises: a3f1c2d9b7e4
Create Date: 2026-11-25 14:00:00.000000

"""
from typing import Sequence, Union

from alembic import op

revision: str = 'b7c4d2e8f1a9'
down_revision: Union[str, Sequence[str], None] = '422f8208bddf'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    # no fixed dimension: it follows whatever embedding model is configured
    op.execute("ALTER TABLE chat_questions ADD COLUMN standalone_embedding vector")


def downgrade() -> None:
    op.execute("ALTER TABLE chat_questions DROP COLUMN standalone_embedding")