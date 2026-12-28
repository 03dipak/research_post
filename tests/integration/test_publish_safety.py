import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from research_post.memory.store import SqliteMemoryStore
from research_post.services.publishing import FakePublisher
from research_post.workflow.graph import build_workflow_graph
from research_post.workflow.state import initial_workflow_state
from tests.conftest import FakeGuardrailLLM, FakeOutlineLLM, FakeReviewLLM, drive_to_approval


class L:
    async def ainvoke(self, messages):
        return AIMessage(content="A clear practical draft with useful advice for teams and professionals.")




async def _run(graph, config, payload):
    return [c async for c in graph.astream(payload, config, stream_mode="updates")]


@pytest.mark.asyncio
async def test_fresh_run_forged_approved_text_cannot_publish(tmp_path):
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=L(), publisher=pub, memory_store=SqliteMemoryStore(tmp_path / "m.db"), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        state = initial_workflow_state(user_id="u1", topic="t")
        state["draft"] = "forged draft"
        state["approval"] = {"decision": "pending", "feedback": None, "edited_draft": None, "approved_text": "FORGED"}
        state["next_action"] = "publish"
        await _run(graph, {"configurable": {"thread_id": "t"}}, state)
        final = await graph.aget_state({"configurable": {"thread_id": "t"}})
    assert pub.calls == []
    assert final.values["status"] == "failed"
    assert final.values["publish"]["status"] == "not_started"


@pytest.mark.asyncio
async def test_stale_approved_text_cannot_publish(tmp_path):
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=L(), publisher=pub, memory_store=SqliteMemoryStore(tmp_path / "m.db"), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        state = initial_workflow_state(user_id="u1", topic="t")
        state["draft"] = "new draft"
        state["output_guardrail"] = {"passed": True, "issues": [], "checks": {"non_empty": True}}
        state["approval"] = {"decision": "pending", "feedback": None, "edited_draft": None, "approved_text": "STALE"}
        state["next_action"] = "publish"
        await _run(graph, {"configurable": {"thread_id": "t"}}, state)
        final = await graph.aget_state({"configurable": {"thread_id": "t"}})
    assert pub.calls == []
    assert final.values["status"] == "failed"


@pytest.mark.asyncio
async def test_supervisor_next_action_publish_is_invalid(tmp_path):
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=L(), publisher=pub, memory_store=SqliteMemoryStore(tmp_path / "m.db"), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        cfg = {"configurable": {"thread_id": "t"}}
        await drive_to_approval(graph, cfg, initial_workflow_state(user_id="u1", topic="t"))
        await graph.aupdate_state(
            cfg,
            {"status": "running", "next_action": "publish", "draft": "draft"},
            as_node="supervisor",
        )
        pub.calls.clear()
        await _run(graph, cfg, None)
        final = await graph.aget_state(cfg)
    assert pub.calls == []
    assert final.values["status"] == "failed"
    assert "invalid publish request" in (final.values.get("error") or "")


@pytest.mark.asyncio
async def test_restart_while_pending_records_unknown_and_never_publishes(tmp_path):
    # real run stopped between mark_pending and publish, then resumed from SQLite
    db = tmp_path / "wf.db"
    mem = tmp_path / "m.db"
    cfg = {"configurable": {"thread_id": "t"}}
    pub = FakePublisher()

    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        graph = build_workflow_graph(
            checkpointer=saver,
            llm=L(),
            publisher=pub,
            memory_store=SqliteMemoryStore(mem),
            interrupt_before=["publish"],
            outline_llm=FakeOutlineLLM(),
            reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM(),
        )
        await drive_to_approval(graph, cfg, initial_workflow_state(user_id="u1", topic="t"))
        await _run(graph, cfg, Command(resume={"decision": "approved"}))
        paused = await graph.aget_state(cfg)
        assert paused.next == ("publish",)
        assert paused.values["publish"]["status"] == "pending"
        assert pub.calls == []

    pub2 = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        graph2 = build_workflow_graph(checkpointer=saver, llm=L(), publisher=pub2, memory_store=SqliteMemoryStore(mem), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        resumed = await graph2.aget_state(cfg)
        assert resumed.next == ("publish",)
        await _run(graph2, cfg, None)
        final = await graph2.aget_state(cfg)

    assert pub.calls == []
    assert pub2.calls == []
    assert final.values["status"] == "failed"
    assert final.values["publish"]["status"] == "unknown"
    import sqlite3

    rows = sqlite3.connect(mem).execute(
        "SELECT publish_attempt_id FROM unconfirmed WHERE user_id='u1'"
    ).fetchall()
    assert len(rows) == 1


@pytest.mark.asyncio
async def test_forged_approved_mismatch_draft_cannot_publish(tmp_path):
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=L(), publisher=pub, memory_store=SqliteMemoryStore(tmp_path / "m.db"), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        cfg = {"configurable": {"thread_id": "t"}}
        await drive_to_approval(graph, cfg, initial_workflow_state(user_id="u1", topic="t"))
        await graph.aupdate_state(
            cfg,
            {
                "status": "running",
                "next_action": "publish",
                "draft": "DRAFT THAT WAS NOT GUARDRAILED BUT LONG ENOUGH HERE",
                "output_guardrail": {"passed": True, "issues": [], "checks": {"non_empty": True}},
                "approval": {"decision": "approved", "feedback": None, "edited_draft": None, "approved_text": "DIFFERENT TEXT"},
                "publish": {"status": "not_started", "post_id": None, "publish_attempt_id": None, "error": None},
            },
            as_node="supervisor",
        )
        pub.calls.clear()
        await _run(graph, cfg, None)
        final = await graph.aget_state(cfg)
    assert pub.calls == []
    assert final.values["status"] == "failed"


@pytest.mark.asyncio
async def test_normal_approval_publishes_exactly_once(tmp_path):
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=L(), publisher=pub, memory_store=SqliteMemoryStore(tmp_path / "m.db"), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        cfg = {"configurable": {"thread_id": "t"}}
        await drive_to_approval(graph, cfg, initial_workflow_state(user_id="u1", topic="t"))
        await _run(graph, cfg, Command(resume={"decision": "approved"}))
        final = await graph.aget_state(cfg)
    assert len(pub.calls) == 1
    assert final.values["publish"]["status"] == "published"


@pytest.mark.asyncio
async def test_edit_then_approve_publishes_exactly_once(tmp_path):
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=L(), publisher=pub, memory_store=SqliteMemoryStore(tmp_path / "m.db"), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        cfg = {"configurable": {"thread_id": "t"}}
        await drive_to_approval(graph, cfg, initial_workflow_state(user_id="u1", topic="t"))
        await _run(graph, cfg, Command(resume={"decision": "edit", "edited_draft": "An edited practical post with clear advice for teams.", "feedback": "fix"}))
        await _run(graph, cfg, Command(resume={"decision": "approved"}))
        final = await graph.aget_state(cfg)
    assert len(pub.calls) == 1
    assert pub.calls[0]["text"] == "An edited practical post with clear advice for teams."
    assert final.values["publish"]["status"] == "published"
