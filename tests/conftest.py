import pytest

from app.core.db import Base, create_database


@pytest.fixture
async def database(tmp_path):
    """A real SQLite file with every table."""
    from app.modules import tables  # noqa: F401

    db = create_database(tmp_path / "test.db")
    async with db.engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    yield db
    await db.engine.dispose()


@pytest.fixture
async def db(database):
    async with database.session() as session:
        yield session
