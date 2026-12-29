"""corrections

Revision ID: 0003
Revises: 0002
"""

import sqlalchemy as sa
from alembic import op

revision = '0003'
down_revision = '0002'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('turns', sa.Column('correction', sa.String(), nullable=True))
    op.add_column('sessions', sa.Column('corrected_at', sa.DateTime(), nullable=True))


def downgrade() -> None:
    op.drop_column('sessions', 'corrected_at')
    op.drop_column('turns', 'correction')
