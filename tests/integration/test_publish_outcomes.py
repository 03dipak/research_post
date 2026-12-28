import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from research_post.memory.store import SqliteMemoryStore
from research_post.services.publishing import FakePublisher, PublishRejectedError
from research_post.workflow.graph import build_workflow_graph
from research_post.workflow.state import initial_workflow_state
from tests.conftest import FakeGuardrailLLM, FakeOutlineLLM, FakeReviewLLM, drive_to_approval


class _FakeWriterLLM:
    def __init__(self, text="A clear practical draft with useful advice for teams and professionals."):
        self.text = text

    async def ainvoke(self, messages):
        return AIMessage(content=self.text)


class _RaisingPublisher:
    def __init__(self, exc: Exception):
        self.exc = exc
        self.calls: list[dict[str, str]] = []

    async def publish(self, *, text: str, user_id: str) -> str:
        self.calls.append({"text": text, "user_id": user_id})
        raise self.exc


async def _run_until_interrupt(graph, config, state):
    return await drive_to_approval(graph, config, state)


async def _resume(graph, config, decision):
    return [c async for c in graph.astream(Command(resume=decision), config, stream_mode="updates")]


@pytest.mark.asyncio
async def test_approve_on_failed_draft_returns_to_approval_no_publish(tmp_path):
    db = tmp_path / "wf.db"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        pub = FakePublisher()
        graph = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM("A clear practical draft with useful advice for teams and professionals."), publisher=pub, memory_store=SqliteMemoryStore(tmp_path/'mem.db'), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        config = {"configurable": {"thread_id": "t1"}}
        await drive_to_approval(graph, config, initial_workflow_state(user_id="u1", topic="Topic"))

        await _resume(graph, config, {"decision": "edit", "edited_draft": "   ", "feedback": "bad"})
        final = await graph.aget_state(config)
        assert final.values["output_guardrail"]["passed"] is False
        draft_before = final.values["draft"]
        retry_before = final.values["retry_count"]

        chunks = await _resume(graph, config, {"decision": "approved"})
        final = await graph.aget_state(config)
        assert "__interrupt__" in chunks[-1]
        assert final.values["status"] == "awaiting_approval"
        assert final.values["draft"] == draft_before
        assert final.values["retry_count"] == retry_before
        assert final.values["approval"]["approved_text"] is None
        assert "cannot approve" in (final.values.get("error") or "")
        assert pub.calls == []


@pytest.mark.asyncio
async def test_timeout_after_pending_becomes_unknown_no_republish(tmp_path):
    db = tmp_path / "wf.db"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        pub = _RaisingPublisher(TimeoutError("linkedin timeout"))
        graph = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM("A clear practical draft with useful advice for teams and professionals."), publisher=pub, memory_store=SqliteMemoryStore(tmp_path/'mem.db'), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        config = {"configurable": {"thread_id": "t2"}}
        await drive_to_approval(graph, config, initial_workflow_state(user_id="u1", topic="Topic"))
        await _resume(graph, config, {"decision": "approved"})
        final = await graph.aget_state(config)
        assert final.values["status"] == "failed"
        assert final.values["publish"]["status"] == "unknown"
        assert "Ask user to check LinkedIn" in (final.values["error"] or "")
        assert len(pub.calls) == 1
        assert not final.next


@pytest.mark.asyncio
async def test_unrecognised_exception_after_pending_becomes_unknown(tmp_path):
    db = tmp_path / "wf.db"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        pub = _RaisingPublisher(RuntimeError("weird"))
        graph = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM("A clear practical draft with useful advice for teams and professionals."), publisher=pub, memory_store=SqliteMemoryStore(tmp_path/'mem.db'), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        config = {"configurable": {"thread_id": "t3"}}
        await drive_to_approval(graph, config, initial_workflow_state(user_id="u1", topic="Topic"))
        await _resume(graph, config, {"decision": "approved"})
        final = await graph.aget_state(config)
        assert final.values["status"] == "failed"
        assert final.values["publish"]["status"] == "unknown"
        assert len(pub.calls) == 1


@pytest.mark.asyncio
async def test_known_rejection_becomes_failed_not_unknown(tmp_path):
    db = tmp_path / "wf.db"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        pub = _RaisingPublisher(PublishRejectedError("403 forbidden"))
        graph = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM("A clear practical draft with useful advice for teams and professionals."), publisher=pub, memory_store=SqliteMemoryStore(tmp_path/'mem.db'), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        config = {"configurable": {"thread_id": "t4"}}
        await drive_to_approval(graph, config, initial_workflow_state(user_id="u1", topic="Topic"))
        await _resume(graph, config, {"decision": "approved"})
        final = await graph.aget_state(config)
        assert final.values["status"] == "failed"
        assert final.values["publish"]["status"] == "failed"
        assert "Ask user to check LinkedIn" not in (final.values["error"] or "")
        assert len(pub.calls) == 1


@pytest.mark.asyncio
async def test_value_error_after_pending_becomes_unknown(tmp_path):
    db = tmp_path / "wf.db"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        pub = _RaisingPublisher(ValueError("bad json shape"))
        graph = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM("A clear practical draft with useful advice for teams and professionals."), publisher=pub, memory_store=SqliteMemoryStore(tmp_path/'mem.db'), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        config = {"configurable": {"thread_id": "t4b"}}
        await drive_to_approval(graph, config, initial_workflow_state(user_id="u1", topic="Topic"))
        await _resume(graph, config, {"decision": "approved"})
        final = await graph.aget_state(config)
        assert final.values["status"] == "failed"
        assert final.values["publish"]["status"] == "unknown"
        assert "Ask user to check LinkedIn" in (final.values["error"] or "")
        assert len(pub.calls) == 1


@pytest.mark.asyncio
async def test_permission_error_after_pending_becomes_unknown(tmp_path):
    db = tmp_path / "wf.db"
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        pub = _RaisingPublisher(PermissionError("forbidden but unclear"))
        graph = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM("A clear practical draft with useful advice for teams and professionals."), publisher=pub, memory_store=SqliteMemoryStore(tmp_path/'mem.db'), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        config = {"configurable": {"thread_id": "t4c"}}
        await drive_to_approval(graph, config, initial_workflow_state(user_id="u1", topic="Topic"))
        await _resume(graph, config, {"decision": "approved"})
        final = await graph.aget_state(config)
        assert final.values["status"] == "failed"
        assert final.values["publish"]["status"] == "unknown"
        assert "Ask user to check LinkedIn" in (final.values["error"] or "")
        assert len(pub.calls) == 1


@pytest.mark.asyncio
async def test_restart_while_pending_does_not_call_publisher(tmp_path):
    db = tmp_path / "wf.db"
    config = {"configurable": {"thread_id": "t5"}}
    state = initial_workflow_state(user_id="u1", topic="Topic")
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        pub = FakePublisher()
        graph = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM("A clear practical draft with useful advice for teams and professionals."), publisher=pub, memory_store=SqliteMemoryStore(tmp_path/'mem.db'), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        await drive_to_approval(graph, config, state)
        await graph.aupdate_state(
            config,
            {
                "status": "running",
                "next_action": "publish",
                "approval": {
                    "decision": "approved",
                    "feedback": None,
                    "edited_draft": None,
                    "approved_text": "POST: ok",
                },
                "publish": {
                    "status": "pending",
                    "post_id": None,
                    "publish_attempt_id": "attempt-x",
                    "error": None,
                },
            },
            as_node="mark_pending",
        )

    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        pub2 = FakePublisher()
        graph2 = build_workflow_graph(checkpointer=saver, llm=_FakeWriterLLM("A clear practical draft with useful advice for teams and professionals."), publisher=pub2, memory_store=SqliteMemoryStore(tmp_path/'mem.db'), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        [c async for c in graph2.astream(None, config, stream_mode="updates")]
        final = await graph2.aget_state(config)
        assert final.values["status"] == "failed"
        assert final.values["publish"]["status"] == "unknown"
        assert "Ask user to check LinkedIn" in (final.values["error"] or "")
        assert pub2.calls == []
        assert not final.next
