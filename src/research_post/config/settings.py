from functools import lru_cache
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
load_dotenv(PROJECT_ROOT / ".env")

_HTTP_SCHEMES = frozenset({"http", "https"})
_DB_SCHEMES = frozenset({"postgresql", "postgresql+psycopg"})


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

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    api_base_url: str = "http://127.0.0.1:8000"

    default_user_id: str = "local-user"
    user_agent: str = "research-post/0.1 (+https://github.com/03dipak/research_post)"

    max_retries: int = 3
    max_react_iterations: int = 5
    max_call_tokens: int = 1024

    tavily_api_key: str = ""
    tavily_search_url: str = "https://api.tavily.com/search"
    hn_search_url: str = "https://hn.algolia.com/api/v1/search"
    hn_item_url_base: str = "https://news.ycombinator.com/item?id="
    devto_search_url: str = "https://dev.to/api/articles"
    tavily_enabled: bool = True
    hn_enabled: bool = True
    devto_enabled: bool = True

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

    def validate_urls(self) -> None:
        _check_http_url("API_BASE_URL", self.api_base_url, reject_wildcard=True)
        _check_http_url("TAVILY_SEARCH_URL", self.tavily_search_url)
        _check_http_url("HN_SEARCH_URL", self.hn_search_url)
        _check_http_url("HN_ITEM_URL_BASE", self.hn_item_url_base)
        _check_http_url("DEVTO_SEARCH_URL", self.devto_search_url)
        if self.langfuse_enabled:
            _check_http_url("LANGFUSE_BASE_URL", self.langfuse_base_url)
        if self.search_mcp_enabled:
            _check_http_url("SEARCH_MCP_URL", self.search_mcp_url)
        if self.linkedin_mcp_enabled:
            _check_http_url("LINKEDIN_MCP_URL", self.linkedin_mcp_url)
        if self.database_url:
            _check_db_url("DATABASE_URL", self.database_url)


def _check_http_url(name: str, value: str, *, reject_wildcard: bool = False) -> None:
    parsed = urlparse(value)
    if parsed.scheme not in _HTTP_SCHEMES or not parsed.netloc:
        raise ValueError(f"{name} must be a valid http(s) URL")
    if reject_wildcard and parsed.hostname == "0.0.0.0":
        raise ValueError(f"{name} must not use a wildcard bind address")


def _check_db_url(name: str, value: str) -> None:
    parsed = urlparse(value)
    if parsed.scheme not in _DB_SCHEMES or not parsed.netloc:
        raise ValueError(f"{name} must be a valid postgresql database URL")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.validate_urls()
    if settings.langfuse_enabled:
        from langfuse import get_client

        get_client()
    return settings
