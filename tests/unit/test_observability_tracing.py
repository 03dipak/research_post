import pytest

from research_post.config import Settings
from research_post.observability.tracing import (
    flush_tracing,
    get_langfuse_client,
    is_tracing_enabled,
    mask_sensitive,
    observe_span,
    reset_tracing_for_tests,
    resolve_user_id,
    workflow_trace_config,
)


def _settings(**kw):
    base = {
        "gemini_api_key": "g",
        "default_user_id": "local-user",
        "langfuse_secret_key": "",
        "langfuse_public_key": "",
        "langfuse_base_url": "https://cloud.langfuse.com",
    }
    base.update(kw)
    return Settings(**base)


def test_resolve_user_id_defaults_and_rejects_empty():
    s = _settings(default_user_id="dipak")
    assert resolve_user_id(None, s) == "dipak"
    assert resolve_user_id("alice", s) == "alice"
    with pytest.raises(ValueError):
        resolve_user_id("", s)
    with pytest.raises(ValueError):
        resolve_user_id("   ", s)
    with pytest.raises(ValueError):
        resolve_user_id(None, _settings(default_user_id=""))


def test_workflow_trace_config_has_session_and_user():
    s = _settings()
    cfg = workflow_trace_config(thread_id="t1", user_id="u1", settings=s)
    assert cfg["configurable"]["thread_id"] == "t1"
    assert cfg["metadata"]["langfuse_session_id"] == "t1"
    assert cfg["metadata"]["langfuse_user_id"] == "u1"
    assert cfg["metadata"]["user_id"] == "u1"
    with pytest.raises(ValueError):
        workflow_trace_config(thread_id="", user_id="u1", settings=s)


def test_mask_sensitive_redacts_secrets_and_memory():
    secrets = {"gsk_SECRET123", "tvly-secret", "pk-lf-public", "sk-lf-secret"}
    payload = {
        "api_key": "abc",
        "nested": {"authorization": "Bearer x", "ok": "y"},
        "memory_context": {"preferences": {"tone": "x"}, "recent_posts": ["p"]},
        "prompt": "secret prompt",
        "messages": [{"content": "hi"}],
        "draft": "draft text",
        "note": "contains gsk_SECRET123 inside",
        "safe": "ok",
        "user_id": "dipak",
        "thread_id": "t1",
    }
    masked = mask_sensitive(payload, secrets=secrets)
    assert masked["api_key"] == "[REDACTED]"
    assert masked["nested"]["authorization"] == "[REDACTED]"
    assert masked["nested"]["ok"] == "y"
    assert masked["memory_context"] == "[REDACTED]"
    assert masked["prompt"] == "[REDACTED]"
    assert masked["messages"] == "[REDACTED]"
    assert masked["draft"] == "[REDACTED]"
    assert "[REDACTED]" in masked["note"]
    assert masked["safe"] == "ok"
    assert masked["user_id"] == "dipak"


def test_tracing_off_is_noop(monkeypatch):
    reset_tracing_for_tests()
    s = _settings(langfuse_secret_key="", langfuse_public_key="")
    assert is_tracing_enabled(s) is False
    assert get_langfuse_client(s) is None
    with observe_span("llm.writer.draft", settings=s, metadata={"x": "y"}) as span:
        span.update(foo="bar")
    flush_tracing(s)  # should not raise


def test_span_context_failure_does_not_mask_source_error(monkeypatch):
    reset_tracing_for_tests()
    s = _settings(langfuse_secret_key="sk-lf-secret", langfuse_public_key="pk-lf-public")

    class BadSpan:
        def update(self, **kwargs):
            raise RuntimeError("span update failed")

    class BadSpanCM:
        def __enter__(self):
            return BadSpan()

        def __exit__(self, exc_type, exc, tb):
            raise RuntimeError("generator didn't stop after throw()")

    class BadClient:
        def start_as_current_observation(self, **kwargs):
            return BadSpanCM()

    monkeypatch.setattr("research_post.observability.tracing.get_langfuse_client", lambda settings=None: BadClient())
    monkeypatch.setattr("research_post.observability.tracing.is_tracing_enabled", lambda settings=None: True)
    with (
        pytest.raises(RuntimeError, match="HTTP Error 403: Forbidden Bots"),
        observe_span("search.devto", settings=s, metadata={"source": "devto"}, user_id="u", session_id="t"),
    ):
        raise RuntimeError("HTTP Error 403: Forbidden Bots")
    reset_tracing_for_tests()


def test_langfuse_failure_does_not_break(monkeypatch):
    reset_tracing_for_tests()
    s = _settings(langfuse_secret_key="sk-lf-secret", langfuse_public_key="pk-lf-public")

    class BadClient:
        def start_as_current_observation(self, **kwargs):
            raise RuntimeError("boom")

        def flush(self):
            raise RuntimeError("boom")

    monkeypatch.setattr("research_post.observability.tracing._CLIENT", BadClient())
    monkeypatch.setattr("research_post.observability.tracing._CLIENT_KEY", (s.langfuse_public_key, s.langfuse_secret_key, s.langfuse_base_url))
    with observe_span("search.tavily", settings=s, metadata={"source": "tavily"}) as span:
        span.update(status="ok")
    flush_tracing(s)  # should not raise
    reset_tracing_for_tests()
