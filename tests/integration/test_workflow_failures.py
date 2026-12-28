import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from research_post.memory.store import SqliteMemoryStore
from research_post.services.publishing import FakePublisher
from research_post.workflow.graph import build_workflow_graph
from research_post.workflow.state import initial_workflow_state
from tests.conftest import FakeGuardrailLLM, FakeOutlineLLM, FakeReviewLLM, drive_to_approval


class _FakeWriterLLM:
    def __init__(self, text="A clear practical draft with useful advice for teams and professionals."):
        self.text = text

    async def ainvoke(self, messages):
        return AIMessage(content=self.text)


class _EmptyThenTextLLM:
    def __init__(self):
        self.calls = 0

    async def ainvoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            return AIMessage(content="   ")
        return AIMessage(content="A clear practical draft with useful advice for teams and professionals.")


async def _run_until_interrupt(graph, config, state):
    return [chunk async for chunk in graph.astream(state, config, stream_mode="updates")]


async def _resume(graph, config, decision):
    return [chunk async for chunk in graph.astream(Command(resume=decision), config, stream_mode="updates")]


@pytest.mark.asyncio
async def test_rejection_budget_exhaustion_ends_failed_no_publish(tmp_path):
    db = tmp_path / "wf.db"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        pub = FakePublisher()
        graph = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM(), publisher=pub, memory_store=SqliteMemoryStore(tmp_path/'mem.db'), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        config = {"configurable": {"thread_id": "t-reject"}}
        await drive_to_approval(graph, config, initial_workflow_state(user_id="u1", topic="Topic"))

        for i in range(1, 4):
            chunks = await _resume(graph, config, {"decision": "rejected", "feedback": f"fix {i}"})
            final = await graph.aget_state(config)
            assert final.values["retry_count"] == i
            assert final.values["status"] == "awaiting_approval"
            assert "__interrupt__" in chunks[-1]

        chunks = await _resume(graph, config, {"decision": "rejected", "feedback": "fix 4"})
        final = await graph.aget_state(config)
        assert final.values["retry_count"] == 4
        assert final.values["status"] == "failed"
        assert final.values["error"] == "retry budget exhausted"
        assert not final.next
        assert all("__interrupt__" not in c for c in chunks)
        assert pub.calls == []


@pytest.mark.asyncio
async def test_failed_human_edit_returns_to_human_and_approve_refused(tmp_path):
    db = tmp_path / "wf.db"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        pub = FakePublisher()
        graph = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM("A clear practical draft with useful advice for teams and professionals."), publisher=pub, memory_store=SqliteMemoryStore(tmp_path/'mem.db'), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        config = {"configurable": {"thread_id": "t-edit"}}
        await drive_to_approval(graph, config, initial_workflow_state(user_id="u1", topic="Topic", max_retries=3))

        await _resume(graph, config, {"decision": "edit", "edited_draft": "   ", "feedback": "still bad"})
        final = await graph.aget_state(config)
        assert final.values["status"] == "awaiting_approval"
        assert final.values["output_guardrail"]["passed"] is False
        assert final.values["retry_count"] == 0

        chunks = await _resume(graph, config, {"decision": "approved"})
        final = await graph.aget_state(config)
        assert final.values["status"] == "awaiting_approval"
        assert "cannot approve" in (final.values.get("error") or "")
        assert final.values["approval"]["approved_text"] is None
        assert "__interrupt__" in chunks[-1]
        assert pub.calls == []


@pytest.mark.asyncio
async def test_normal_approval_publishes_exactly_once(tmp_path):
    db = tmp_path / "wf.db"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        pub = FakePublisher()
        graph = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM("A clear practical draft with useful advice for teams and professionals."), publisher=pub, outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        config = {"configurable": {"thread_id": "t-ok"}}
        await drive_to_approval(graph, config, initial_workflow_state(user_id="u1", topic="Topic"))
        await _resume(graph, config, {"decision": "approved"})
        final = await graph.aget_state(config)
        assert final.values["status"] == "completed"
        assert final.values["publish"]["status"] == "published"
        assert pub.calls == [{"text": "A clear practical draft with useful advice for teams and professionals.", "user_id": "u1"}]


@pytest.mark.asyncio
async def test_automatic_guardrail_failure_uses_retry_budget(tmp_path):
    db = tmp_path / "wf.db"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        pub = FakePublisher()
        graph = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM("   "), publisher=pub, outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        config = {"configurable": {"thread_id": "t-auto"}}
        await drive_to_approval(graph, config, initial_workflow_state(user_id="u1", topic="Topic", max_retries=1))
        final = await graph.aget_state(config)
        assert final.values["status"] == "failed"
        assert final.values["error"] == "retry budget exhausted"
        assert not final.next
        assert pub.calls == []
