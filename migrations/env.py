from alembic import context
from sqlalchemy import create_engine

from app.core.config import settings
from app.core.db import Base, UtcDateTime
from app.modules import tables  # noqa: F401


def render_item(kind, item, _context):
    """Migrations use plain SQLAlchemy types and never import the application."""
    return "sa.DateTime()" if kind == "type" and isinstance(item, UtcDateTime) else False


path = context.config.attributes.get("path") or settings.data_dir / "fluye.db"
engine = create_engine(f"sqlite:///{path.as_posix()}")
with engine.connect() as connection:
    # Batch mode: SQLite cannot alter columns in place.
    context.configure(
        connection=connection, target_metadata=Base.metadata, render_as_batch=True, render_item=render_item
    )
    with context.begin_transaction():
        context.run_migrations()
engine.dispose()
