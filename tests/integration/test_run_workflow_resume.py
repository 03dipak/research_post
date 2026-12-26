import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from research_post.memory.store import SqliteMemoryStore
from research_post.services.publishing import FakePublisher
from research_post.workflow.graph import build_workflow_graph
from research_post.workflow.state import initial_workflow_state


class CountingWriter:
    def __init__(self):
        self.calls = 0
        self.configs = []

    async def ainvoke(self, messages, config=None):
        self.calls += 1
        self.configs.append(config)
        return AIMessage(content="draft")


@pytest.mark.asyncio
async def test_resume_from_approval_does_not_repeat_research_or_writer(tmp_path):
    research_calls = {"n": 0}

    def tavily(q):
        research_calls["n"] += 1
        return [{"source": "tavily", "url": "https://example.com/a", "title": "A", "text": "t"}]

    writer = CountingWriter()
    db = tmp_path / "wf.db"
    config = {"configurable": {"thread_id": "t-resume"}, "metadata": {"langfuse_session_id": "t-resume", "langfuse_user_id": "u1"}}

    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        graph = build_workflow_graph(
            checkpointer=saver,
            llm=writer,
            publisher=FakePublisher(),
            memory_store=SqliteMemoryStore(tmp_path / "mem.db"),
            research_handlers={"tavily": tavily},
            research_llm=lambda state, config=None: ("enough", "summary https://example.com/a"),
        )
        chunks = [c async for c in graph.astream(
            initial_workflow_state(user_id="u1", topic="topic", research_config={"enabled_sources": ["tavily"]}),
            config,
            stream_mode="updates",
        )]
        assert "__interrupt__" in chunks[-1]
    assert research_calls["n"] == 1
    assert writer.calls == 1
    assert writer.configs[0] is not None
    assert writer.configs[0].get("metadata", {}).get("langfuse_session_id") == "t-resume"

    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        graph = build_workflow_graph(
            checkpointer=saver,
            llm=writer,
            publisher=FakePublisher(),
            memory_store=SqliteMemoryStore(tmp_path / "mem.db"),
            research_handlers={"tavily": tavily},
            research_llm=lambda state, config=None: ("enough", "summary https://example.com/a"),
        )
        [c async for c in graph.astream(Command(resume={"decision": "approved"}), config, stream_mode="updates")]
        final = await graph.aget_state(config)

    assert research_calls["n"] == 1
    assert writer.calls == 1
    assert final.values["status"] == "completed"
