"""Application settings loaded from environment variables and defaults."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime configuration for SkillAudit AI."""

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    llm_provider: str = "gemini"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2:3b"

    embedding_model: str = "all-MiniLM-L6-v2"

    sqlite_db_path: str = str(BASE_DIR / "outputs" / "skillaudit.db")
    rag_index_dir: str = str(BASE_DIR / "outputs" / "rag_index")

    policy_version: str = "1.0.0"
    kb_version: str = "1.0.0"
    prompt_version: str = "1.0.0"
    max_reconciliation_attempts: int = 2
    max_repair_retries: int = 2


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
