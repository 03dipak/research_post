import importlib

import pytest

from research_post.config import Settings, get_settings

_BASE = {
    "api_host": "127.0.0.1",
    "api_port": 8000,
    "api_base_url": "http://127.0.0.1:8000",
    "database_url": "",
    "search_mcp_enabled": False,
    "linkedin_mcp_enabled": False,
    "search_mcp_url": "",
    "linkedin_mcp_url": "",
    "langfuse_secret_key": "",
    "langfuse_public_key": "",
    "langfuse_base_url": "https://cloud.langfuse.com",
}


@pytest.fixture
def make_settings(monkeypatch):
    monkeypatch.setitem(Settings.model_config, "env_file", None)

    def _make(**overrides) -> Settings:
        return Settings(**{**_BASE, **overrides})

    return _make


def test_defaults_start_with_all_optional_features_off(make_settings):
    settings = make_settings()
    assert settings.api_host == "127.0.0.1"
    assert settings.api_port == 8000
    assert settings.api_base_url == "http://127.0.0.1:8000"
    assert settings.langfuse_enabled is False
    assert settings.search_mcp_enabled is False
    assert settings.linkedin_mcp_enabled is False
    settings.validate_urls()


def test_api_host_and_api_base_url_are_independent(make_settings):
    settings = make_settings(api_host="0.0.0.0", api_base_url="http://example.test:8000")
    settings.validate_urls()
    assert settings.api_host == "0.0.0.0"
    assert "0.0.0.0" not in settings.api_base_url


def test_api_base_url_must_be_http(make_settings):
    settings = make_settings(api_base_url="ftp://127.0.0.1:8000")
    with pytest.raises(ValueError, match="API_BASE_URL") as exc:
        settings.validate_urls()
    assert "ftp://" not in str(exc.value)


def test_api_base_url_rejects_wildcard_bind_address(make_settings):
    settings = make_settings(api_base_url="http://0.0.0.0:8000")
    with pytest.raises(ValueError, match="API_BASE_URL") as exc:
        settings.validate_urls()
    assert "0.0.0.0" not in str(exc.value)


@pytest.mark.parametrize(
    "overrides,var",
    [
        ({"langfuse_enabled": True, "langfuse_secret_key": "s", "langfuse_public_key": "p", "langfuse_base_url": "ftp://example.test"}, "LANGFUSE_BASE_URL"),
        ({"search_mcp_enabled": True, "search_mcp_url": "ftp://example.test"}, "SEARCH_MCP_URL"),
        ({"linkedin_mcp_enabled": True, "linkedin_mcp_url": "ftp://example.test"}, "LINKEDIN_MCP_URL"),
    ],
)
def test_enabled_external_http_urls_are_validated(make_settings, overrides, var):
    settings = make_settings(**overrides)
    with pytest.raises(ValueError, match=var) as exc:
        settings.validate_urls()
    assert "ftp://" not in str(exc.value)


def test_disabled_external_urls_are_not_checked(make_settings):
    settings = make_settings(
        langfuse_base_url="not-a-url",
        search_mcp_url="not-a-url",
        linkedin_mcp_url="not-a-url",
    )
    settings.validate_urls()


def test_database_url_requires_db_scheme_and_hides_value_on_error(make_settings):
    settings = make_settings(database_url="http://user:secret@db-host:5432/app")
    with pytest.raises(ValueError, match="DATABASE_URL") as exc:
        settings.validate_urls()
    assert "secret" not in str(exc.value)
    assert "db-host" not in str(exc.value)


def test_database_url_accepts_postgresql(make_settings):
    settings = make_settings(database_url="postgresql+psycopg://user:secret@localhost:5432/app")
    settings.validate_urls()


def test_env_override_changes_ui_api_base(monkeypatch):
    monkeypatch.setenv("API_BASE_URL", "http://127.0.0.1:9999")
    get_settings.cache_clear()
    import research_post.interfaces.streamlit_app as ui

    try:
        reloaded = importlib.reload(ui)
        assert reloaded.API_BASE == "http://127.0.0.1:9999"
    finally:
        get_settings.cache_clear()
        importlib.reload(ui)
