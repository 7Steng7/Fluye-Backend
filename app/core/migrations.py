from pathlib import Path

from alembic import command
from alembic.config import Config

SCRIPTS = Path(__file__).resolve().parents[2] / "migrations"


def config(path: Path) -> Config:
    result = Config()
    result.set_main_option("script_location", str(SCRIPTS))
    result.attributes["path"] = path
    return result


def upgrade(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    command.upgrade(config(path), "head")
