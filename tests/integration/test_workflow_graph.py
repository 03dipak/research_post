import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from research_post.memory.store import SqliteMemoryStore
from research_post.services.publishing import FakePublisher
from research_post.workflow.graph import build_workflow_graph
from research_post.workflow.state import initial_workflow_state
from tests.conftest import FakeGuardrailLLM, drive_to_approval


class _P5OutlineLLM:
    async def ainvoke(self, messages, config=None):
        from langchain_core.messages import AIMessage
        return AIMessage(content='{"angles":[{"title":"Angle A","rationale":"r","source_urls":[]},{"title":"Angle B","rationale":"r","source_urls":[]}]}')

class _P5ReviewerLLM:
    async def ainvoke(self, messages, config=None):
        from langchain_core.messages import AIMessage
        return AIMessage(content='{"passed":true,"issues":[],"summary":"ok"}')
class _FakeWriterLLM:
    async def ainvoke(self, messages):
        last = messages[-1].content
        return AIMessage(content=f"POST: {last[:80]}")


async def _run_until_interrupt(graph, config, state):
    return [chunk async for chunk in graph.astream(state, config, stream_mode="updates")]


@pytest.mark.asyncio
async def test_approve_flow_marks_pending_then_publishes(tmp_path):
    db = tmp_path / "wf.db"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        pub = FakePublisher()
        graph = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM(), publisher=pub, memory_store=SqliteMemoryStore(tmp_path/'mem.db'), outline_llm=_P5OutlineLLM(), reviewer_llm=_P5ReviewerLLM(), guardrail_llm=FakeGuardrailLLM())
        config = {"configurable": {"thread_id": "t1"}}
        state = initial_workflow_state(user_id="u1", topic="LangGraph")
        chunks = await drive_to_approval(graph, config, state)
        assert "__interrupt__" in chunks[-1]
        [c async for c in graph.astream(Command(resume={"decision": "approved"}), config, stream_mode="updates")]
        final = await graph.aget_state(config)
        assert final.values["status"] == "completed"
        assert final.values["approval"]["approved_text"].startswith("POST:")
        assert final.values["publish"]["status"] == "published"
        assert final.values["publish"]["publish_attempt_id"]
        assert pub.calls == [{"text": final.values["approval"]["approved_text"], "user_id": "u1"}]


@pytest.mark.asyncio
async def test_edit_then_approve_uses_edited_text(tmp_path):
    db = tmp_path / "wf.db"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        pub = FakePublisher()
        graph = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM(), publisher=pub, memory_store=SqliteMemoryStore(tmp_path/'mem.db'), outline_llm=_P5OutlineLLM(), reviewer_llm=_P5ReviewerLLM(), guardrail_llm=FakeGuardrailLLM())
        config = {"configurable": {"thread_id": "t2"}}
        await drive_to_approval(graph, config, initial_workflow_state(user_id="u1", topic="Topic"))
        await _run_until_interrupt(graph, config, Command(resume={"decision": "edit", "edited_draft": "An edited practical post with clear advice for teams.", "feedback": "fix"}))
        [c async for c in graph.astream(Command(resume={"decision": "approved"}), config, stream_mode="updates")]
        final = await graph.aget_state(config)
        assert final.values["approval"]["approved_text"] == "An edited practical post with clear advice for teams."
        assert pub.calls[0]["text"] == "An edited practical post with clear advice for teams."
        assert final.values["status"] == "completed"


@pytest.mark.asyncio
async def test_reject_routes_back_to_supervisor_and_writes_new_draft(tmp_path):
    db = tmp_path / "wf.db"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM(), publisher=FakePublisher(), memory_store=SqliteMemoryStore(tmp_path/'mem.db'), outline_llm=_P5OutlineLLM(), reviewer_llm=_P5ReviewerLLM(), guardrail_llm=FakeGuardrailLLM())
        config = {"configurable": {"thread_id": "t3"}}
        await drive_to_approval(graph, config, initial_workflow_state(user_id="u1", topic="Topic"))
        chunks = [c async for c in graph.astream(Command(resume={"decision": "rejected", "feedback": "too generic"}), config, stream_mode="updates")]
        node_names = [name for chunk in chunks for name in chunk]
        assert "supervisor" in node_names
        assert "writer" in node_names
        final = await graph.aget_state(config)
        assert final.values["retry_count"] == 1
        assert final.values["draft"].startswith("POST:")
        assert "__interrupt__" in chunks[-1]

@pytest.mark.asyncio
async def test_restart_and_resume_from_sqlite_checkpoint(tmp_path):
    db = tmp_path / "wf_resume.db"
    config = {"configurable": {"thread_id": "resume-1"}}
    state = initial_workflow_state(user_id="u1", topic="LangGraph")

    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM(), publisher=FakePublisher(), memory_store=SqliteMemoryStore(tmp_path/'mem.db'), outline_llm=_P5OutlineLLM(), reviewer_llm=_P5ReviewerLLM(), guardrail_llm=FakeGuardrailLLM())
        await drive_to_approval(graph, config, state)

    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        pub = FakePublisher()
        graph = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM(), publisher=pub, memory_store=SqliteMemoryStore(tmp_path/'mem.db'), outline_llm=_P5OutlineLLM(), reviewer_llm=_P5ReviewerLLM(), guardrail_llm=FakeGuardrailLLM())
        resumed = await graph.aget_state(config)
        assert resumed.next
        [c async for c in graph.astream(Command(resume={"decision": "approved"}), config, stream_mode="updates")]
        final = await graph.aget_state(config)
        assert final.values["status"] == "completed"
        assert final.values["publish"]["status"] == "published"
        assert pub.calls and pub.calls[0]["text"] == final.values["approval"]["approved_text"]
