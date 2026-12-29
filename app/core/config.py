from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Technical settings. What the user can change lives in the settings module."""

    model_config = SettingsConfigDict(env_prefix="FLUYE_")

    data_dir: Path = ROOT / "data"
    models_dir: Path = ROOT / "models"
    # The built interface. Without it, a test page is served.
    frontend_dir: Path = ROOT.parent / "frontend" / "dist"
    ollama_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3.5:4b"
    llm_context: int = 2048
    whisper_model: str = "large-v3-turbo"


settings = Settings()
