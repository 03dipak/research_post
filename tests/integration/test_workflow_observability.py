import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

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
from tests.conftest import FakeGuardrailLLM


class FakeSpan:
    def __init__(self, name, metadata=None):
        self.name = name
        self.metadata = metadata or {}
        self.updates = []
        self.depth = 0

    def update(self, **kwargs):
        self.updates.append(kwargs)


class FakeSpanCM:
    def __init__(self, name, metadata=None, recorder=None, events=None):
        self.span = FakeSpan(name, metadata)
        self.recorder = recorder
        self.events = events

    def __enter__(self):
        if self.events is not None:
            self.span.depth = len(self.events)
            self.events.append(("enter", self.span.name))
        if self.recorder is not None:
            self.recorder.append(self.span)
        return self.span

    def __exit__(self, exc_type, exc, tb):
        if self.events is not None:
            self.events.append(("exit", self.span.name))
        return False


class FakeLangfuse:
    def __init__(self):
        self.spans = []
        self.events = []
        self.flushed = False

    def start_as_current_observation(self, **kwargs):
        return FakeSpanCM(
            kwargs.get("name"), kwargs.get("metadata"), recorder=self.spans, events=self.events
        )

    def flush(self):
        self.flushed = True


class FakeWriter:
    async def ainvoke(self, messages, config=None):
        return AIMessage(content="A clear practical draft with useful advice for teams and professionals.")


class FakeOutline:
    async def ainvoke(self, messages, config=None):
        return AIMessage(content='{"angles":[{"title":"A","rationale":"r","source_urls":["https://example.com/a"]},{"title":"B","rationale":"r2","source_urls":["https://example.com/a"]}]}')

class FakeReviewer:
    async def ainvoke(self, messages, config=None):
        return AIMessage(content='{"passed":true,"issues":[],"summary":"ok"}')


async def _drive_to_approval(graph, config, payload):
    from langgraph.types import Command
    current = payload
    for _ in range(10):
        chunks=[]
        async for c in graph.astream(current, config, stream_mode="updates"):
            chunks.append(c)
        intr=None
        for c in chunks:
            if "__interrupt__" in c:
                intr=c["__interrupt__"][0].value
        if isinstance(intr, dict) and intr.get("type") == "angle_choice":
            current = Command(resume={"decision":"accept","angle_index":0})
            continue
        return chunks
    return []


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
            outline_llm=FakeOutline(),
            reviewer_llm=FakeReviewer(), guardrail_llm=FakeGuardrailLLM(),
        )
        config = workflow_trace_config(thread_id="thread-1", user_id="user-1")
        with bind_trace_context(user_id="user-1", session_id="thread-1"), observe_root_run(
            name="workflow.run", user_id="user-1", session_id="thread-1"
        ):
            chunks = await _drive_to_approval(graph, config,
                initial_workflow_state(user_id="user-1", topic="topic", research_config={"enabled_sources": ["tavily"]}),
            )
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
    approval = next(s for s in fake.spans if s.name == "node.approval")
    paused_updates = [u for u in approval.updates if u.get("metadata", {}).get("status") == "paused"]
    assert paused_updates
    assert all(u.get("level") != "ERROR" for u in approval.updates)
    assert all("paused" not in u.get("status_message", "") for u in approval.updates)

    # spans nest: root > node.research > node.research.search > search.tavily
    depths = {s.name: s.depth for s in fake.spans}
    assert depths["workflow.run"] < depths["node.research"] < depths["node.research.search"] < depths["search.tavily"]
    stack = []
    for kind, name in fake.events:
        if kind == "enter":
            stack.append(name)
        else:
            assert stack.pop() == name
    assert stack == []

    # no memory/prompt/draft content in metadata or span updates
    for s in fake.spans:
        blobs = [str(s.metadata), *(str(u) for u in s.updates)]
        for blob in blobs:
            assert "recent_posts" not in blob
            assert "preferences" not in blob
            assert "memory_context" not in blob
            assert "gsk_" not in blob
            assert "approved_text" not in blob
            assert "edited_draft" not in blob
            assert "AI agents" not in blob
            assert "POST" not in blob
        assert "draft" not in s.metadata
        assert "prompt" not in s.metadata
        assert "messages" not in s.metadata


@pytest.mark.asyncio
async def test_resume_emits_spans_without_repeating_research(monkeypatch, tmp_path):
    reset_tracing_for_tests()
    fake = FakeLangfuse()
    monkeypatch.setattr("research_post.observability.tracing.get_langfuse_client", lambda settings=None: fake)
    monkeypatch.setattr("research_post.observability.tracing.is_tracing_enabled", lambda settings=None: True)

    search_calls = []

    def tavily(query):
        search_calls.append(query)
        return [{"source": "tavily", "url": "https://example.com/a", "title": "A", "text": "t"}]

    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(
            checkpointer=saver,
            llm=FakeWriter(),
            publisher=FakePublisher(),
            memory_store=SqliteMemoryStore(tmp_path / "mem.db"),
            research_handlers={"tavily": tavily},
            research_llm=lambda state: ("enough", "summary https://example.com/a"),
            outline_llm=FakeOutline(),
            reviewer_llm=FakeReviewer(), guardrail_llm=FakeGuardrailLLM(),
        )
        config = workflow_trace_config(thread_id="thread-resume", user_id="user-r")
        with bind_trace_context(user_id="user-r", session_id="thread-resume"):
            with observe_root_run(name="workflow.run", user_id="user-r", session_id="thread-resume"):
                first = await _drive_to_approval(graph, config,
                    initial_workflow_state(user_id="user-r", topic="topic", research_config={"enabled_sources": ["tavily"]}),
                )
            assert "__interrupt__" in first[-1]
            with observe_root_run(name="workflow.run", user_id="user-r", session_id="thread-resume"):
                [
                    c
                    async for c in graph.astream(
                        Command(resume={"decision": "approved"}), config, stream_mode="updates"
                    )
                ]

    assert search_calls == ["topic"]
    names = [s.name for s in fake.spans]
    assert names.count("workflow.run") == 2
    assert "node.publish" in names
    assert "node.save_memory" in names
    assert names.count("node.research") == 1
    assert names.count("node.writer") == 1
    assert all("POST" not in str(s.metadata) and "POST" not in str(s.updates) for s in fake.spans)


@pytest.mark.asyncio
async def test_error_spans_record_exception_type_only(monkeypatch, tmp_path):
    reset_tracing_for_tests()
    fake = FakeLangfuse()
    monkeypatch.setattr("research_post.observability.tracing.get_langfuse_client", lambda settings=None: fake)
    monkeypatch.setattr("research_post.observability.tracing.is_tracing_enabled", lambda settings=None: True)

    class FailingWriter:
        async def ainvoke(self, messages, config=None):
            raise RuntimeError("secret draft content must not be traced")

    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(
            checkpointer=saver,
            llm=FailingWriter(),
            publisher=FakePublisher(),
            memory_store=SqliteMemoryStore(tmp_path / "mem.db"),
            research_handlers={"tavily": lambda q: [{"source": "tavily", "url": "https://example.com/a", "title": "A", "text": "t"}]},
            research_llm=lambda state: ("enough", "summary https://example.com/a"),
            outline_llm=FakeOutline(),
            reviewer_llm=FakeReviewer(), guardrail_llm=FakeGuardrailLLM(),
        )
        config = workflow_trace_config(thread_id="thread-fail", user_id="user-f")
        with (
            bind_trace_context(user_id="user-f", session_id="thread-fail"),
            observe_root_run(name="workflow.run", user_id="user-f", session_id="thread-fail"),
            pytest.raises(RuntimeError, match="secret draft content must not be traced"),
        ):
            await _drive_to_approval(graph, config,
                initial_workflow_state(user_id="user-f", topic="topic", research_config={"enabled_sources": ["tavily"]}),
            )

    errors = [u for s in fake.spans for u in s.updates if u.get("level") == "ERROR"]
    assert any(u.get("status_message") == "RuntimeError" for u in errors)
    for s in fake.spans:
        for u in s.updates:
            assert "secret draft content" not in str(u)
            assert "draft" not in str(u.get("metadata", {}))
    reset_tracing_for_tests()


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
            outline_llm=FakeOutline(),
            reviewer_llm=FakeReviewer(), guardrail_llm=FakeGuardrailLLM(),
        )
        config = workflow_trace_config(thread_id="thread-2", user_id="user-2")
        with bind_trace_context(user_id="user-2", session_id="thread-2"):
            chunks = await _drive_to_approval(graph, config,
                initial_workflow_state(user_id="user-2", topic="topic", research_config={"enabled_sources": ["tavily"]}),
            )
    assert "__interrupt__" in chunks[-1]
    reset_tracing_for_tests()
