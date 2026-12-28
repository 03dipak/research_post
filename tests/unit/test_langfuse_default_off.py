import pytest

from research_post.config import get_settings
from research_post.observability import tracing
from research_post.workflow.chat_graph import stream_reply, trace_config


class _ForbiddenExport:
    def __init__(self, *args, **kwargs):
        raise AssertionError("Langfuse client/callback/export must not be created when disabled")


@pytest.mark.asyncio
async def test_langfuse_default_off_with_keys_creates_no_client_callback_or_export(monkeypatch, graph_env):
    monkeypatch.delenv("LANGFUSE_ENABLED", raising=False)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-fake-secret-key")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-fake-public-key")
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://cloud.langfuse.com")
    get_settings.cache_clear()
    tracing.reset_tracing_for_tests()

    monkeypatch.setattr(tracing, "Langfuse", _ForbiddenExport)
    monkeypatch.setattr("langfuse.Langfuse", _ForbiddenExport)
    monkeypatch.setattr("langfuse.get_client", _ForbiddenExport)
    monkeypatch.setattr("langfuse.langchain.CallbackHandler", _ForbiddenExport)

    settings = get_settings()
    assert settings.langfuse_enabled is False
    assert tracing.is_tracing_enabled(settings) is False
    assert tracing.get_langfuse_client(settings) is None
    assert "callbacks" not in tracing.workflow_trace_config(thread_id="t1", user_id="u1")
    assert "callbacks" not in trace_config("t1")

    with (
        tracing.observe_root_run(name="workflow.run"),
        tracing.observe_span("node.test"),
        tracing.start_span("span.test"),
    ):
        pass
    tracing.flush_tracing(settings)

    graph, _ = graph_env
    reply = "".join([chunk async for chunk in stream_reply(graph, "thread-off", "hello")])
    assert reply == "echo: hello"
    tracing.reset_tracing_for_tests()
