from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    main_llm_provider: str = "groq"
    groq_api_key: str = ""
    groq_main_model: str = "openai/gpt-oss-20b"
    groq_reasoning_effort: str = "low"
    gemini_api_key: str = ""
    gemini_main_model: str = "gemini-3.5-flash"

    groq_supervisor_model: str = ""
    groq_research_model: str = ""
    gemini_writer_model: str = ""
    gemini_reviewer_model: str = ""
    gemini_guardrail_model: str = ""

    sqlite_db_path: Path = PROJECT_ROOT / "chat_history.db"
    database_url: str = ""

    max_retries: int = 3
    max_react_iterations: int = 5
    max_call_tokens: int = 1024

    search_mcp_enabled: bool = False
    linkedin_mcp_enabled: bool = False
    search_mcp_url: str = ""
    linkedin_mcp_url: str = ""

    langfuse_secret_key: str = ""
    langfuse_public_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"

    @property
    def langfuse_enabled(self) -> bool:
        return bool(self.langfuse_secret_key and self.langfuse_public_key)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    if settings.langfuse_enabled:
        from langfuse import get_client

        get_client()
    return settings
