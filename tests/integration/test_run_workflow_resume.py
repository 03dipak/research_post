import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from research_post.memory.store import SqliteMemoryStore
from research_post.services.publishing import FakePublisher
from research_post.workflow.graph import build_workflow_graph
from research_post.workflow.state import initial_workflow_state
from tests.conftest import FakeGuardrailLLM, FakeOutlineLLM, FakeReviewLLM, drive_to_approval


class CountingWriter:
    def __init__(self):
        self.calls = 0
        self.configs = []

    async def ainvoke(self, messages, config=None):
        self.calls += 1
        self.configs.append(config)
        return AIMessage(content="A clear practical draft with useful advice for teams and professionals.")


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
            outline_llm=FakeOutlineLLM(),
            reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM(),
        )
        chunks = await drive_to_approval(graph, config,
            initial_workflow_state(user_id="u1", topic="topic", research_config={"enabled_sources": ["tavily"]}),
        )
        assert "__interrupt__" in chunks[-1]
    assert research_calls["n"] == 1
    # P5 default runs outline+reviewer through the provided llm when no dedicated LLM is passed.
    assert writer.calls >= 1
    writer_calls_before_resume = writer.calls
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
            outline_llm=FakeOutlineLLM(),
            reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM(),
        )
        [c async for c in graph.astream(Command(resume={"decision": "approved"}), config, stream_mode="updates")]
        final = await graph.aget_state(config)

    assert research_calls["n"] == 1
    # no extra research and no extra writer/outline/reviewer calls on approval resume
    assert writer.calls == writer_calls_before_resume
    assert final.values["status"] == "completed"
