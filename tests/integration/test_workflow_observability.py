import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from research_post.memory.store import SqliteMemoryStore
from research_post.observability.tracing import (
    bind_trace_context,
    observe_root_run,
    reset_tracing_for_tests,
    workflow_trace_config,
)
from research_post.services.publishing import FakePublisher
from research_post.workflow.graph import build_workflow_graph
from research_post.workflow.state import initial_workflow_state


class FakeSpan:
    def __init__(self, name, metadata=None):
        self.name = name
        self.metadata = metadata or {}
        self.updates = []

    def update(self, **kwargs):
        self.updates.append(kwargs)


class FakeSpanCM:
    def __init__(self, name, metadata=None, recorder=None):
        self.span = FakeSpan(name, metadata)
        self.recorder = recorder

    def __enter__(self):
        if self.recorder is not None:
            self.recorder.append(self.span)
        return self.span

    def __exit__(self, exc_type, exc, tb):
        return False


class FakeLangfuse:
    def __init__(self):
        self.spans = []
        self.flushed = False

    def start_as_current_observation(self, **kwargs):
        return FakeSpanCM(kwargs.get("name"), kwargs.get("metadata"), recorder=self.spans)

    def flush(self):
        self.flushed = True


class FakeWriter:
    async def ainvoke(self, messages, config=None):
        # ensure no sensitive memory payload leaked into prompt text; prompt does contain memory section by design
        # but tracing must not capture it. return fixed text.
        return AIMessage(content="POST")


@pytest.mark.asyncio
async def test_workflow_emits_named_spans_and_keeps_session(monkeypatch, tmp_path):
    reset_tracing_for_tests()
    fake = FakeLangfuse()
    monkeypatch.setattr("research_post.observability.tracing.get_langfuse_client", lambda settings=None: fake)
    monkeypatch.setattr("research_post.observability.tracing.is_tracing_enabled", lambda settings=None: True)

    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(
            checkpointer=saver,
            llm=FakeWriter(),
            publisher=FakePublisher(),
            memory_store=SqliteMemoryStore(tmp_path / "mem.db"),
            research_handlers={"tavily": lambda q: [{"source": "tavily", "url": "https://example.com/a", "title": "A", "text": "t"}]},
            research_llm=lambda state: ("enough", "summary https://example.com/a"),
        )
        config = workflow_trace_config(thread_id="thread-1", user_id="user-1")
        with bind_trace_context(user_id="user-1", session_id="thread-1"), observe_root_run(
            name="workflow.run", user_id="user-1", session_id="thread-1"
        ):
            chunks = [c async for c in graph.astream(
                initial_workflow_state(user_id="user-1", topic="topic", research_config={"enabled_sources": ["tavily"]}),
                config,
                stream_mode="updates",
            )]
        assert "__interrupt__" in chunks[-1]

    names = [s.name for s in fake.spans]
    assert "workflow.run" in names
    assert "node.load_memory" in names
    assert "node.supervisor" in names
    assert "node.research" in names
    assert "node.writer" in names
    assert "node.output_guardrail" in names
    assert "node.approval" in names
    assert "node.research.budget" in names
    assert "node.research.search" in names
    assert "node.research.collect" in names
    assert "node.research.verify" in names
    assert "node.research.summarize" in names
    assert "search.tavily" in names
    assert "llm.research.decide" in names
    assert "llm.writer.draft" in names
    # no memory/prompt content in metadata
    for s in fake.spans:
        blob = str(s.metadata)
        assert "recent_posts" not in blob
        assert "preferences" not in blob
        assert "gsk_" not in blob
        assert "draft" not in s.metadata
        assert "prompt" not in s.metadata
        assert "messages" not in s.metadata


@pytest.mark.asyncio
async def test_tracing_failure_does_not_break_workflow(monkeypatch, tmp_path):
    reset_tracing_for_tests()

    class BadLangfuse:
        def start_as_current_observation(self, **kwargs):
            raise RuntimeError("langfuse down")

        def flush(self):
            raise RuntimeError("flush down")

    monkeypatch.setattr("research_post.observability.tracing.get_langfuse_client", lambda settings=None: BadLangfuse())
    monkeypatch.setattr("research_post.observability.tracing.is_tracing_enabled", lambda settings=None: True)

    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(
            checkpointer=saver,
            llm=FakeWriter(),
            publisher=FakePublisher(),
            memory_store=SqliteMemoryStore(tmp_path / "mem.db"),
            research_handlers={"tavily": lambda q: [{"source": "tavily", "url": "https://example.com/a", "title": "A", "text": "t"}]},
            research_llm=lambda state: ("enough", "summary https://example.com/a"),
        )
        config = workflow_trace_config(thread_id="thread-2", user_id="user-2")
        with bind_trace_context(user_id="user-2", session_id="thread-2"):
            chunks = [c async for c in graph.astream(
                initial_workflow_state(user_id="user-2", topic="topic", research_config={"enabled_sources": ["tavily"]}),
                config,
                stream_mode="updates",
            )]
    assert "__interrupt__" in chunks[-1]
    reset_tracing_for_tests()
