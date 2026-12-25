from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[3]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="FLUYE_")

    models_dir: Path = ROOT / "models"
    ollama_url: str = "http://127.0.0.1:11434"
    llm_model: str = "qwen3.5:4b"
    llm_context: int = 2048
    whisper_model: str = "large-v3-turbo"
    tutor_voice: str = "af_heart"
    level: str = "B1"
    # Longest silence accepted when Smart Turn thinks the sentence is not finished.
    unfinished_turn_secs: float = 1.2


settings = Settings()
