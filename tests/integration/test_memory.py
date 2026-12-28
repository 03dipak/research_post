import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from research_post.memory.store import SqliteMemoryStore, load_memory, set_user_preferences
from tests.conftest import FakeGuardrailLLM, FakeOutlineLLM, FakeReviewLLM, drive_to_approval


def save_post(store, user_id, *, post_id, topic, text):
    store.save_post(user_id, post_id=post_id, topic=topic, text=text)
from research_post.services.publishing import FakePublisher
from research_post.workflow.graph import build_workflow_graph
from research_post.workflow.state import initial_workflow_state


class RecordingLLM:
    def __init__(self):
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content="A clear practical draft with useful advice for teams and professionals.")


class FlakySaveStore(SqliteMemoryStore):
    def __init__(self, db_path, *, fail_post_saves=0):
        super().__init__(db_path)
        self.fail_post_saves = fail_post_saves
        self.post_save_attempts = 0

    def save_post(self, user_id, *, post_id, topic, text):
        self.post_save_attempts += 1
        if self.post_save_attempts <= self.fail_post_saves:
            raise RuntimeError("simulated save failure")
        return super().save_post(user_id, post_id=post_id, topic=topic, text=text)


async def _run(graph, config, payload):
    return [c async for c in graph.astream(payload, config, stream_mode="updates")]


@pytest.mark.asyncio
async def test_1_new_user_gets_defaults(tmp_path):
    store = SqliteMemoryStore(tmp_path / "mem.db")
    assert load_memory(store, "alice") == {
        "tone": "neutral",
        "preferences": {},
        "recent_posts": [],
        "recent_feedback": [],
        "warning": None,
    }


@pytest.mark.asyncio
async def test_2_tone_used_in_next_run_and_not_other_user(tmp_path):
    mem_db = tmp_path / "mem.db"
    store = SqliteMemoryStore(mem_db)
    set_user_preferences(store, "alice", tone="direct, practical", preferences={"hashtags": ["#ai", "#python"]})

    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        alice_llm = RecordingLLM()
        graph = build_workflow_graph(checkpointer=saver, llm=alice_llm, publisher=FakePublisher(), memory_store=SqliteMemoryStore(mem_db), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        await drive_to_approval(graph, {"configurable": {"thread_id": "a"}}, initial_workflow_state(user_id="alice", topic="LangGraph tips"))

        bob_llm = RecordingLLM()
        graph2 = build_workflow_graph(checkpointer=saver, llm=bob_llm, publisher=FakePublisher(), memory_store=SqliteMemoryStore(mem_db), outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        await drive_to_approval(graph2, {"configurable": {"thread_id": "b"}}, initial_workflow_state(user_id="bob", topic="LangGraph tips"))

    alice_prompt = alice_llm.calls[0][-1].content
    bob_prompt = bob_llm.calls[0][-1].content
    assert "direct, practical" in alice_prompt
    assert "#ai" in alice_prompt and "#python" in alice_prompt
    assert "direct, practical" not in bob_prompt
    assert "#ai" not in bob_prompt


@pytest.mark.asyncio
async def test_3_second_user_sees_none_of_it(tmp_path):
    store = SqliteMemoryStore(tmp_path / "mem.db")
    set_user_preferences(store, "alice", tone="direct, practical")
    ctx = load_memory(store, "bob")
    assert ctx["tone"] == "neutral"
    assert ctx["preferences"] == {}
    assert load_memory(store, "alice")["tone"] == "direct, practical"


@pytest.mark.asyncio
async def test_4_empty_user_id_rejected(tmp_path):
    store = SqliteMemoryStore(tmp_path / "mem.db")
    with pytest.raises(ValueError):
        load_memory(store, "")
    with pytest.raises(ValueError):
        set_user_preferences(store, "   ", tone="x")

    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=RecordingLLM(), publisher=FakePublisher(), memory_store=store, outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        await _run(graph, {"configurable": {"thread_id": "e"}}, initial_workflow_state(user_id="", topic="t"))
        final = await graph.aget_state({"configurable": {"thread_id": "e"}})
    assert final.values["status"] == "failed"
    assert final.values["error"] == "empty user_id"


@pytest.mark.asyncio
async def test_5_load_failure_warns_and_keeps_stored_data(tmp_path):
    mem_db = tmp_path / "mem.db"
    good = SqliteMemoryStore(mem_db)
    set_user_preferences(good, "alice", tone="direct, practical", preferences={"k": "v"})

    class BrokenStore(SqliteMemoryStore):
        def get_preferences(self, user_id):
            raise RuntimeError("db unavailable")

    broken = BrokenStore(mem_db)
    ctx = load_memory(broken, "alice")
    assert ctx["warning"].startswith("load failed: RuntimeError")
    assert ctx["tone"] == "neutral"  # defaults used
    assert load_memory(good, "alice")["tone"] == "direct, practical"  # stored unchanged

    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=RecordingLLM(), publisher=FakePublisher(), memory_store=broken, outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        chunks = await drive_to_approval(graph, {"configurable": {"thread_id": "w"}}, initial_workflow_state(user_id="alice", topic="t"))
    assert "__interrupt__" in chunks[-1]
    assert "Warning:" in chunks[-1]["__interrupt__"][0].value["message"]


@pytest.mark.asyncio
async def test_6_rejection_feedback_saved_without_publish(tmp_path):
    mem_db = tmp_path / "mem.db"
    store = SqliteMemoryStore(mem_db)
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=RecordingLLM(), publisher=FakePublisher(), memory_store=store, outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        config = {"configurable": {"thread_id": "r"}}
        await drive_to_approval(graph, config, initial_workflow_state(user_id="alice", topic="LangGraph tips"))
        await _run(graph, config, Command(resume={"decision": "rejected", "feedback": "too generic"}))

    ctx = load_memory(SqliteMemoryStore(mem_db), "alice")
    assert ctx["recent_feedback"][0]["feedback"] == "too generic"
    assert ctx["recent_feedback"][0]["published"] is False
    assert ctx["recent_posts"] == []


@pytest.mark.asyncio
async def test_7_same_post_saved_twice_gives_one_record(tmp_path):
    store = SqliteMemoryStore(tmp_path / "mem.db")
    save_post(store, "alice", post_id="post-123", topic="t", text="v1")
    save_post(store, "alice", post_id="post-123", topic="t", text="v1 duplicate")
    ctx = load_memory(store, "alice")
    assert len(ctx["recent_posts"]) == 1
    assert ctx["recent_posts"][0]["post_id"] == "post-123"


@pytest.mark.asyncio
async def test_8_save_fails_3_times_after_publish_published_once_never_again(tmp_path):
    mem_db = tmp_path / "mem.db"
    store = FlakySaveStore(mem_db, fail_post_saves=3)
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=RecordingLLM(), publisher=pub, memory_store=store, outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        config = {"configurable": {"thread_id": "sf"}}
        await drive_to_approval(graph, config, initial_workflow_state(user_id="alice", topic="Published topic"))
        await _run(graph, config, Command(resume={"decision": "approved"}))
        final = await graph.aget_state(config)

    assert len(pub.calls) == 1
    assert store.post_save_attempts == 3
    assert final.values["publish"]["status"] == "published"
    assert final.values["status"] == "failed"
    assert final.values["publish"]["post_id"] == "fake-post-1"
    ctx = load_memory(SqliteMemoryStore(mem_db), "alice")
    assert ctx["recent_posts"] == []  # save never succeeded


@pytest.mark.asyncio
async def test_9_unknown_publish_recorded_as_unconfirmed_not_past_post(tmp_path):
    mem_db = tmp_path / "mem.db"
    store = SqliteMemoryStore(mem_db)

    class UnknownPublisher:
        async def publish(self, *, text, user_id):
            raise TimeoutError("linkedin timeout")

    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=RecordingLLM(), publisher=UnknownPublisher(), memory_store=store, outline_llm=FakeOutlineLLM(), reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM() )
        config = {"configurable": {"thread_id": "u"}}
        await drive_to_approval(graph, config, initial_workflow_state(user_id="alice", topic="Unknown outcome"))
        await _run(graph, config, Command(resume={"decision": "approved"}))
        final = await graph.aget_state(config)

    assert final.values["publish"]["status"] == "unknown"
    ctx = load_memory(SqliteMemoryStore(mem_db), "alice")
    assert ctx["recent_posts"] == []
    # verify unconfirmed row exists
    import sqlite3
    rows = sqlite3.connect(mem_db).execute("SELECT publish_attempt_id, reason FROM unconfirmed WHERE user_id='alice'").fetchall()
    assert len(rows) == 1
    assert rows[0][0]  # keyed by publish_attempt_id
    assert "unknown" in rows[0][1].lower() or "check LinkedIn" in rows[0][1]
