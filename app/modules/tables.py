"""Imports every table, so that Base.metadata is complete for migrations and tests."""

from app.modules.pronunciation.models import PronunciationWord
from app.modules.sessions.models import Session, Turn
from app.modules.settings.models import UserSettings

__all__ = ["PronunciationWord", "Session", "Turn", "UserSettings"]
