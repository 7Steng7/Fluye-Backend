from alembic import command

from app.core.migrations import config, upgrade


def test_migrations_create_exactly_the_tables_of_the_code(tmp_path):
    path = tmp_path / "fluye.db"
    upgrade(path)
    command.check(config(path))  # fails if a table changed without a migration
