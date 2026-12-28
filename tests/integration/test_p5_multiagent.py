import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from research_post.memory.store import SqliteMemoryStore
from research_post.services.publishing import FakePublisher
from research_post.workflow.graph import build_workflow_graph
from research_post.workflow.state import initial_workflow_state
from tests.conftest import FakeGuardrailLLM


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def ainvoke(self, messages, config=None):
        self.calls.append(messages)
        text = self.replies.pop(0) if self.replies else "{}"
        return AIMessage(content=text)


class CountingSearch:
    def __init__(self, results):
        self.results = list(results)
        self.calls = []

    def __call__(self, query):
        self.calls.append(query)
        return list(self.results)


def _initial(topic="AI agents for LinkedIn research posts", *, sources=True):
    cfg = {"enabled_sources": ["tavily"] if sources else []}
    return initial_workflow_state(user_id="u1", topic=topic, research_config=cfg)


def _angles_json(titles=("Angle A", "Angle B"), *, urls=None):
    import json
    angles = []
    for t in titles:
        angles.append({"title": t, "rationale": f"why {t}", "source_urls": urls or []})
    return json.dumps({"angles": angles})


def _review_json(passed=True, issues=None, summary="ok"):
    import json
    return json.dumps({"passed": passed, "issues": issues or [], "summary": summary})


async def _run(graph, config, payload):
    return [c async for c in graph.astream(payload, config, stream_mode="updates")]


async def _interrupt(chunks):
    for c in chunks:
        if "__interrupt__" in c:
            return c["__interrupt__"][0].value
    return None


def _nodes(chunks):
    return [k for c in chunks for k in c if k != "__interrupt__"]


@pytest.mark.asyncio
async def test_case1_normal_path_to_one_publish(tmp_path):
    search = CountingSearch([{"source": "tavily", "url": "https://src.example/a", "title": "A", "text": "fact 1"}])
    outline = FakeLLM([_angles_json(urls=["https://src.example/a"])])
    writer = FakeLLM(["A clear practical post citing https://src.example/a for teams."])
    reviewer = FakeLLM([_review_json(True)])
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=writer, publisher=pub, memory_store=SqliteMemoryStore(tmp_path/"mem.db"), research_handlers={"tavily": search}, research_llm=lambda s, config=None: ("enough", "summary https://src.example/a"), outline_llm=outline, reviewer_llm=reviewer, guardrail_llm=FakeGuardrailLLM())
        cfg = {"configurable": {"thread_id": "c1"}}
        chunks = await _run(graph, cfg, _initial())
        intr = await _interrupt(chunks)
        assert intr["type"] == "angle_choice"
        assert [a["title"] for a in intr["angles"]] == ["Angle A", "Angle B"]
        chunks = await _run(graph, cfg, Command(resume={"decision": "accept", "angle_index": 0}))
        intr = await _interrupt(chunks)
        assert intr["type"] == "approval_required"
        assert "https://src.example/a" in intr["draft"]
        chunks = await _run(graph, cfg, Command(resume={"decision": "approved"}))
        final = await graph.aget_state(cfg)
    assert final.values["status"] == "completed"
    assert final.values["publish"]["status"] == "published"
    assert pub.calls == [{"text": final.values["approval"]["approved_text"], "user_id": "u1"}]
    assert len(search.calls) == 1
    assert len(outline.calls) == 1
    assert len(writer.calls) == 1
    assert len(reviewer.calls) == 1


@pytest.mark.asyncio
async def test_approval_shows_only_draft_sources_claims_and_review(tmp_path):
    search = CountingSearch([
        {"source": "tavily", "url": "https://src.example/a", "title": "A", "text": "Agents reduce review time by 30%."},
        {"source": "tavily", "url": "https://other.example/b", "title": "B", "text": "Unrelated coffee note."},
    ])
    outline = FakeLLM([_angles_json(["A1", "A2"], urls=["https://src.example/a"])])
    writer = FakeLLM(["Agents reduce review time by 30%. https://src.example/a\nTeams can adopt this today."])
    reviewer = FakeLLM([_review_json(True, summary="Grounded in the draft source")])
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=writer, publisher=pub, memory_store=SqliteMemoryStore(tmp_path/"mem.db"), research_handlers={"tavily": search}, research_llm=lambda s, config=None: ("enough", "summary https://src.example/a"), outline_llm=outline, reviewer_llm=reviewer, guardrail_llm=FakeGuardrailLLM())
        cfg = {"configurable": {"thread_id": "approval-view"}}
        await _run(graph, cfg, _initial())
        chunks = await _run(graph, cfg, Command(resume={"decision": "accept", "angle_index": 0}))
        intr = await _interrupt(chunks)
    assert intr["type"] == "approval_required"
    assert [s["url"] for s in intr["sources"]] == ["https://src.example/a"]
    assert intr["sources"][0]["text"] == "Agents reduce review time by 30%."
    assert intr["claims"][0]["claim"].startswith("Agents reduce review time by 30%.")
    assert intr["claims"][0]["sources"][0]["url"] == "https://src.example/a"
    assert intr["claims"][0]["sources"][0]["text"] == "Agents reduce review time by 30%."
    assert intr["review"] == {"passed": True, "issues": [], "summary": "Grounded in the draft source"}
    assert "https://other.example/b" not in str(intr)


@pytest.mark.asyncio
async def test_case2_no_sources_fail_and_continue_with_no_factual_claims(tmp_path):
    # fail path
    search = CountingSearch([])
    outline = FakeLLM([])
    writer = FakeLLM([])
    reviewer = FakeLLM([])
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf1.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=writer, publisher=pub, memory_store=SqliteMemoryStore(tmp_path/"m1.db"), research_handlers={"tavily": search}, research_llm=lambda s, config=None: ("enough", "none"), outline_llm=outline, reviewer_llm=reviewer, guardrail_llm=FakeGuardrailLLM())
        cfg = {"configurable": {"thread_id": "c2f"}}
        chunks = await _run(graph, cfg, _initial())
        intr = await _interrupt(chunks)
        assert intr["type"] == "research_no_sources"
        chunks = await _run(graph, cfg, Command(resume={"choice": "fail"}))
        final = await graph.aget_state(cfg)
    assert final.values["status"] == "failed"
    assert final.values["publish"]["status"] == "not_started"
    assert pub.calls == []

    # continue path: writer invents statistic -> reviewer must reject
    search = CountingSearch([])
    outline = FakeLLM([_angles_json(["Claim-free A", "Claim-free B"], urls=[])])
    writer = FakeLLM(["85% of teams use agents across every company today.", "A practical post with no numbers that still reads well for teams."])
    reviewer = FakeLLM([_review_json(False, ["stat bad"], "bad"), _review_json(True, [], "ok")])
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf2.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=writer, publisher=pub, memory_store=SqliteMemoryStore(tmp_path/"m2.db"), research_handlers={"tavily": search}, research_llm=lambda s, config=None: ("enough", "none"), outline_llm=outline, reviewer_llm=reviewer, guardrail_llm=FakeGuardrailLLM())
        cfg = {"configurable": {"thread_id": "c2c"}}
        chunks = await _run(graph, cfg, _initial())
        intr = await _interrupt(chunks)
        assert intr["type"] == "research_no_sources"
        chunks = await _run(graph, cfg, Command(resume={"choice": "continue"}))
        intr = await _interrupt(chunks)
        assert intr["type"] == "angle_choice"
        assert intr["angles"][0]["source_urls"] == []
        chunks = await _run(graph, cfg, Command(resume={"decision": "accept", "angle_index": 0}))
        intr = await _interrupt(chunks)
        assert intr["type"] == "approval_required"
        assert "85%" not in intr["draft"]
        chunks = await _run(graph, cfg, Command(resume={"decision": "approved"}))
        final = await graph.aget_state(cfg)
    assert final.values["status"] == "completed"
    assert final.values["no_factual_claims"] is True
    assert len(pub.calls) == 1
    assert "85%" not in pub.calls[0]["text"]

@pytest.mark.asyncio
async def test_case3_all_angles_rejected_then_failed_after_two_new_tries(tmp_path):
    search = CountingSearch([{"source":"tavily","url":"https://src.example/a","title":"A","text":"t"}])
    outline = FakeLLM([
        _angles_json(["A1","A2"], urls=["https://src.example/a"]),
        _angles_json(["B1","B2"], urls=["https://src.example/a"]),
        _angles_json(["C1","C2"], urls=["https://src.example/a"]),
    ])
    writer = FakeLLM([])
    reviewer = FakeLLM([])
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=writer, publisher=pub, memory_store=SqliteMemoryStore(tmp_path/"mem.db"), research_handlers={"tavily": search}, research_llm=lambda s, config=None: ("enough", "summary https://src.example/a"), outline_llm=outline, reviewer_llm=reviewer, guardrail_llm=FakeGuardrailLLM())
        cfg = {"configurable": {"thread_id": "c3"}}
        chunks = await _run(graph, cfg, _initial())
        assert (await _interrupt(chunks))["type"] == "angle_choice"
        # reject 1
        before = len(outline.calls)
        chunks = await _run(graph, cfg, Command(resume={"decision":"reject_all","feedback":"Focus on practical steps"}))
        intr = await _interrupt(chunks)
        assert intr["type"] == "angle_choice"
        assert len(outline.calls) == before + 1
        assert "Focus on practical steps" in outline.calls[-1][1].content
        # reject 2
        before = len(outline.calls)
        chunks = await _run(graph, cfg, Command(resume={"decision":"reject_all","feedback":"Prefer short bullets"}))
        intr = await _interrupt(chunks)
        assert intr["type"] == "angle_choice"
        assert len(outline.calls) == before + 1
        assert "Prefer short bullets" in outline.calls[-1][1].content
        # reject 3 -> failed
        before = len(outline.calls)
        chunks = await _run(graph, cfg, Command(resume={"decision":"reject_all","feedback":"still no"}))
        assert await _interrupt(chunks) is None
        final = await graph.aget_state(cfg)
    assert final.values["status"] == "failed"
    assert "2 new tries" in (final.values.get("error") or "")
    assert len(outline.calls) == 3
    assert len(search.calls) == 1
    assert pub.calls == []


@pytest.mark.asyncio
async def test_case4_reviewer_unsupported_claim_revised_then_passes(tmp_path):
    search = CountingSearch([{"source":"tavily","url":"https://src.example/a","title":"A","text":"fact 1"}])
    outline = FakeLLM([_angles_json(["A1","A2"], urls=["https://src.example/a"])])
    writer = FakeLLM(["A practical post citing https://src.example/a and https://bad.example/x for teams.", "A practical revised post citing https://src.example/a for busy teams."])
    reviewer = FakeLLM([_review_json(False, ["unsupported claim: https://bad.example/x"], "bad"), _review_json(True, [], "ok")])
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=writer, publisher=pub, memory_store=SqliteMemoryStore(tmp_path/"mem.db"), research_handlers={"tavily": search}, research_llm=lambda s, config=None: ("enough", "summary https://src.example/a"), outline_llm=outline, reviewer_llm=reviewer, guardrail_llm=FakeGuardrailLLM())
        cfg = {"configurable": {"thread_id": "c4"}}
        chunks = await _run(graph, cfg, _initial())
        await _interrupt(chunks)
        chunks = await _run(graph, cfg, Command(resume={"decision":"accept","angle_index":0}))
        intr = await _interrupt(chunks)
        final = await graph.aget_state(cfg)
    assert intr["type"] == "approval_required"
    assert "https://bad.example/x" not in intr["draft"]
    assert final.values["retry_count"] == 1
    assert final.values["review"]["passed"] is True
    assert len(writer.calls) == 2
    # writer saw only accepted outline sources (not the unsupported URL as a source)
    for call in writer.calls:
        assert "source_urls: ['https://src.example/a']" in call[1].content
        assert "Allowed sources only" in call[1].content
        assert "- https://bad.example/x" not in call[1].content
    # revision prompt includes reviewer issue
    assert "unsupported claim" in writer.calls[1][1].content.lower()


@pytest.mark.asyncio
async def test_case5_retries_exhausted_failed_never_published(tmp_path):
    search = CountingSearch([{"source":"tavily","url":"https://src.example/a","title":"A","text":"fact 1"}])
    outline = FakeLLM([_angles_json(["A1","A2"], urls=["https://src.example/a"])])
    # reviewer fails once (retry 1), then human rejects 3 times => retries 2,3,4 fail
    writer = FakeLLM([
        "A practical post citing https://src.example/a and https://bad.example/x for teams.",
        "A practical revised post citing https://src.example/a for busy teams.",
        "A practical version three post citing https://src.example/a for teams.",
        "A practical version four post citing https://src.example/a for teams.",
    ])
    reviewer = FakeLLM([
        _review_json(False, ["unsupported claim: https://bad.example/x"], "bad"),
        _review_json(True, [], "ok"),
        _review_json(True, [], "ok"),
        _review_json(True, [], "ok"),
    ])
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=writer, publisher=pub, memory_store=SqliteMemoryStore(tmp_path/"mem.db"), research_handlers={"tavily": search}, research_llm=lambda s, config=None: ("enough", "summary https://src.example/a"), outline_llm=outline, reviewer_llm=reviewer, guardrail_llm=FakeGuardrailLLM())
        cfg = {"configurable": {"thread_id": "c5"}}
        await _run(graph, cfg, _initial())
        await _run(graph, cfg, Command(resume={"decision":"accept","angle_index":0}))
        # approval 1
        intr = await _interrupt(await _run(graph, cfg, Command(resume={"decision":"reject","feedback":"r2"})))
        assert intr["type"] == "approval_required"
        intr = await _interrupt(await _run(graph, cfg, Command(resume={"decision":"reject","feedback":"r3"})))
        assert intr["type"] == "approval_required"
        chunks = await _run(graph, cfg, Command(resume={"decision":"reject","feedback":"r4"}))
        final = await graph.aget_state(cfg)
    assert await _interrupt(chunks) is None
    assert final.values["status"] == "failed"
    assert "retry budget exhausted" in (final.values.get("error") or "")
    assert final.values["retry_count"] == 4
    assert pub.calls == []

@pytest.mark.asyncio
async def test_case6_my_edit_never_goes_to_writer(tmp_path):
    search = CountingSearch([{"source":"tavily","url":"https://src.example/a","title":"A","text":"t"}])
    outline = FakeLLM([_angles_json(["A1","A2"], urls=["https://src.example/a"])])
    writer = FakeLLM(["A clear practical post citing https://src.example/a for teams."])
    reviewer = FakeLLM([_review_json(True)])
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=writer, publisher=pub, memory_store=SqliteMemoryStore(tmp_path/"mem.db"), research_handlers={"tavily": search}, research_llm=lambda s, config=None: ("enough", "summary https://src.example/a"), outline_llm=outline, reviewer_llm=reviewer, guardrail_llm=FakeGuardrailLLM())
        cfg = {"configurable": {"thread_id": "c6"}}
        await _run(graph, cfg, _initial())
        await _run(graph, cfg, Command(resume={"decision":"accept","angle_index":0}))
        intr = await _interrupt(await _run(graph, cfg, None)) if False else None
        # should be at approval
        final = await graph.aget_state(cfg)
        assert final.next
        # invalid edit
        chunks = await _run(graph, cfg, Command(resume={"decision":"edit","edited_draft":"   ","feedback":"bad"}))
        intr = await _interrupt(chunks)
        final = await graph.aget_state(cfg)
        assert intr["type"] == "approval_required"
        assert any("edited_draft is required" in i or "draft is empty" in i for i in intr["issues"])
        assert intr["rejected_edit"] == "   "
        assert intr["draft"] == "A clear practical post citing https://src.example/a for teams."  # previous draft kept
        assert final.values["draft"] == "A clear practical post citing https://src.example/a for teams."
        assert len(writer.calls) == 1
        assert len(reviewer.calls) == 1
        # valid edit
        chunks = await _run(graph, cfg, Command(resume={"decision":"edit","edited_draft":"MY EDIT with clear practical steps for teams https://src.example/a","feedback":"ok"}))
        intr = await _interrupt(chunks)
        assert intr["type"] == "approval_required"
        assert intr["draft"] == "MY EDIT with clear practical steps for teams https://src.example/a"
        assert len(writer.calls) == 1
        assert len(reviewer.calls) == 1
        # approve edited
        await _run(graph, cfg, Command(resume={"decision":"approved"}))
        final = await graph.aget_state(cfg)
    assert final.values["status"] == "completed"
    assert pub.calls == [{"text": "MY EDIT with clear practical steps for teams https://src.example/a", "user_id": "u1"}]
    assert len(writer.calls) == 1


@pytest.mark.asyncio
async def test_case7_resume_at_each_pause_repeats_no_llm_or_search_calls(tmp_path):
    search = CountingSearch([{"source":"tavily","url":"https://src.example/a","title":"A","text":"t"}])
    outline = FakeLLM([
        _angles_json(["A1","A2"], urls=["https://src.example/a"]),
        _angles_json(["B1","B2"], urls=["https://src.example/a"]),
    ])
    writer = FakeLLM(["A clear practical post citing https://src.example/a for teams.", "A clear practical post version two citing https://src.example/a today."])
    reviewer = FakeLLM([_review_json(True), _review_json(True)])
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=writer, publisher=pub, memory_store=SqliteMemoryStore(tmp_path/"mem.db"), research_handlers={"tavily": search}, research_llm=lambda s, config=None: ("enough", "summary https://src.example/a"), outline_llm=outline, reviewer_llm=reviewer, guardrail_llm=FakeGuardrailLLM())
        cfg = {"configurable": {"thread_id": "c7"}}
        # first run to angle_choice
        await _run(graph, cfg, _initial())
        s0,o0,w0,r0 = len(search.calls), len(outline.calls), len(writer.calls), len(reviewer.calls)
        # resume reject -> new outline (new try, allowed) but no search repeat
        await _run(graph, cfg, Command(resume={"decision":"reject_all","feedback":"new angle"}))
        assert len(search.calls) == s0
        assert len(outline.calls) == o0 + 1
        assert len(writer.calls) == w0
        assert len(reviewer.calls) == r0
        # resume accept -> writer+reviewer run, no outline/search repeat
        s1,o1,w1,r1 = len(search.calls), len(outline.calls), len(writer.calls), len(reviewer.calls)
        await _run(graph, cfg, Command(resume={"decision":"accept","angle_index":0}))
        assert len(search.calls) == s1
        assert len(outline.calls) == o1
        assert len(writer.calls) == w1 + 1
        assert len(reviewer.calls) == r1 + 1
        # invalid edit -> no llm/search
        s2,o2,w2,r2 = len(search.calls), len(outline.calls), len(writer.calls), len(reviewer.calls)
        await _run(graph, cfg, Command(resume={"decision":"edit","edited_draft":"   "}))
        assert (len(search.calls),len(outline.calls),len(writer.calls),len(reviewer.calls)) == (s2,o2,w2,r2)
        # valid edit -> no llm/search
        await _run(graph, cfg, Command(resume={"decision":"edit","edited_draft":"MY EDIT with clear practical steps for teams https://src.example/a"}))
        assert (len(search.calls),len(outline.calls),len(writer.calls),len(reviewer.calls)) == (s2,o2,w2,r2)
        # reject approval -> writer+reviewer rerun, no outline/search
        await _run(graph, cfg, Command(resume={"decision":"reject","feedback":"again"}))
        assert len(search.calls) == s2
        assert len(outline.calls) == o2
        assert len(writer.calls) == w2 + 1
        assert len(reviewer.calls) == r2 + 1
        # approve -> publish only
        s3,o3,w3,r3 = len(search.calls), len(outline.calls), len(writer.calls), len(reviewer.calls)
        await _run(graph, cfg, Command(resume={"decision":"approved"}))
        assert (len(search.calls),len(outline.calls),len(writer.calls),len(reviewer.calls)) == (s3,o3,w3,r3)
        final = await graph.aget_state(cfg)
    assert final.values["status"] == "completed"
    assert len(pub.calls) == 1


@pytest.mark.asyncio
async def test_case8_invalid_supervisor_route_ends_failed(tmp_path):
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=FakeLLM(["x"]), publisher=pub, memory_store=SqliteMemoryStore(tmp_path/"mem.db"), research_handlers={}, research_llm=lambda s, config=None: ("enough", "none"), outline_llm=FakeLLM([_angles_json()]), reviewer_llm=FakeLLM([_review_json(True)]), guardrail_llm=FakeGuardrailLLM())
        cfg = {"configurable": {"thread_id": "c8"}}
        # seed a running state then inject invalid route as supervisor result
        await _run(graph, cfg, initial_workflow_state(user_id="u1", topic="t"))
        # graph paused at research_no_sources; resume fail to clear, then test invalid route directly
    # direct routing check via update_state
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf2.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=FakeLLM(["x"]), publisher=pub, memory_store=SqliteMemoryStore(tmp_path/"m2.db"), research_handlers={}, research_llm=lambda s, config=None: ("enough", "none"), outline_llm=FakeLLM([_angles_json()]), reviewer_llm=FakeLLM([_review_json(True)]), guardrail_llm=FakeGuardrailLLM())
        cfg = {"configurable": {"thread_id": "c8b"}}
        await _run(graph, cfg, initial_workflow_state(user_id="u1", topic="t", research_config={"enabled_sources":[]}))
        await graph.aupdate_state(cfg, {"next_action": "teleport", "status": "running", "error": None, "verified_sources": True, "accepted_outline": {"title":"t","source_urls":[],"rationale":"r","no_factual_claims":True}, "draft":"d", "review":{"passed":True,"issues":[],"summary":"ok"}}, as_node="supervisor")
        await _run(graph, cfg, None)
        final = await graph.aget_state(cfg)
    assert final.values["status"] == "failed"
    assert "invalid supervisor route" in (final.values.get("error") or "")
    assert pub.calls == []

@pytest.mark.asyncio
async def test_outline_invalid_output_retries_then_fails(tmp_path):
    search = CountingSearch([{"source":"tavily","url":"https://src.example/a","title":"A","text":"t"}])
    outline = FakeLLM(["not json", "still bad"])
    writer = FakeLLM([])
    reviewer = FakeLLM([])
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=writer, publisher=pub, memory_store=SqliteMemoryStore(tmp_path/"mem.db"), research_handlers={"tavily": search}, research_llm=lambda s, config=None: ("enough", "summary https://src.example/a"), outline_llm=outline, reviewer_llm=reviewer, guardrail_llm=FakeGuardrailLLM())
        cfg = {"configurable": {"thread_id": "inv-outline"}}
        chunks = await _run(graph, cfg, _initial())
        assert await _interrupt(chunks) is None
        final = await graph.aget_state(cfg)
    assert final.values["status"] == "failed"
    assert "outline invalid structured output" in (final.values.get("error") or "")
    assert len(outline.calls) == 2  # one retry
    assert pub.calls == []


@pytest.mark.asyncio
async def test_reviewer_invalid_output_retries_then_fails(tmp_path):
    search = CountingSearch([{"source":"tavily","url":"https://src.example/a","title":"A","text":"t"}])
    outline = FakeLLM([_angles_json(["A1","A2"], urls=["https://src.example/a"])])
    writer = FakeLLM(["A clear practical post citing https://src.example/a for teams."])
    reviewer = FakeLLM(["bad", "also bad"])
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=writer, publisher=pub, memory_store=SqliteMemoryStore(tmp_path/"mem.db"), research_handlers={"tavily": search}, research_llm=lambda s, config=None: ("enough", "summary https://src.example/a"), outline_llm=outline, reviewer_llm=reviewer, guardrail_llm=FakeGuardrailLLM())
        cfg = {"configurable": {"thread_id": "inv-review"}}
        await _run(graph, cfg, _initial())
        await _run(graph, cfg, Command(resume={"decision":"accept","angle_index":0}))
        final = await graph.aget_state(cfg)
    assert final.values["status"] == "failed"
    assert "reviewer invalid structured output" in (final.values.get("error") or "")
    assert len(reviewer.calls) == 2
    assert pub.calls == []


@pytest.mark.asyncio
async def test_reviewer_rejects_invented_stat_even_when_llm_says_passed(tmp_path):
    search = CountingSearch([{"source":"tavily","url":"https://src.example/a","title":"A","text":"agents help teams"}])
    outline = FakeLLM([_angles_json(["A1","A2"], urls=["https://src.example/a"])])
    writer = FakeLLM(["85% of teams use agents https://src.example/a today.", "Agents help busy teams work faster https://src.example/a today."])
    reviewer = FakeLLM([_review_json(True, [], "looks ok"), _review_json(True, [], "ok now")])
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=writer, publisher=pub, memory_store=SqliteMemoryStore(tmp_path/"mem.db"), research_handlers={"tavily": search}, research_llm=lambda s, config=None: ("enough", "summary https://src.example/a"), outline_llm=outline, reviewer_llm=reviewer, guardrail_llm=FakeGuardrailLLM())
        cfg = {"configurable": {"thread_id": "stat"}}
        await _run(graph, cfg, _initial())
        await _run(graph, cfg, Command(resume={"decision":"accept","angle_index":0}))
        final = await graph.aget_state(cfg)
    assert final.values["status"] == "awaiting_approval"
    assert final.values["retry_count"] == 1
    assert final.values["review"]["passed"] is True
    assert any("unsupported statistic" in i.lower() or "85%" in i for i in final.values["review"].get("issues", []) ) is False
    # first LLM said passed but deterministic check should have failed it
    assert len(writer.calls) == 2
    assert "85%" not in final.values["draft"]


@pytest.mark.asyncio
async def test_user_experience_from_angle_choice_reaches_writer(tmp_path):
    search = CountingSearch([{"source":"tavily","url":"https://src.example/a","title":"A","text":"fact 1"}])
    outline = FakeLLM([_angles_json(["A1","A2"], urls=["https://src.example/a"])])
    writer = FakeLLM(["I cut review time in half after adding agent checks. https://src.example/a"])
    reviewer = FakeLLM([_review_json(True)])
    pub = FakePublisher()
    experience = "I cut review time in half after adding agent checks"
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=writer, publisher=pub, memory_store=SqliteMemoryStore(tmp_path/"mem.db"), research_handlers={"tavily": search}, research_llm=lambda s, config=None: ("enough", "summary https://src.example/a"), outline_llm=outline, reviewer_llm=reviewer, guardrail_llm=FakeGuardrailLLM())
        cfg = {"configurable": {"thread_id": "experience"}}
        await _run(graph, cfg, _initial())
        chunks = await _run(graph, cfg, Command(resume={"decision": "accept", "angle_index": 0, "experience": experience}))
        intr = await _interrupt(chunks)
        values = (await graph.aget_state(cfg)).values
    assert intr["type"] == "approval_required"
    assert values["user_experience"] == experience
    assert len(writer.calls) == 1
    writer_prompt = writer.calls[0][1].content
    assert "User's own experience" in writer_prompt
    assert experience in writer_prompt


@pytest.mark.asyncio
async def test_angle_choice_rejects_multiline_experience(tmp_path):
    search = CountingSearch([{"source":"tavily","url":"https://src.example/a","title":"A","text":"fact 1"}])
    outline = FakeLLM([_angles_json(["A1","A2"], urls=["https://src.example/a"])])
    writer = FakeLLM(["A clear practical post citing https://src.example/a for teams."])
    reviewer = FakeLLM([_review_json(True)])
    pub = FakePublisher()
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(checkpointer=saver, llm=writer, publisher=pub, memory_store=SqliteMemoryStore(tmp_path/"mem.db"), research_handlers={"tavily": search}, research_llm=lambda s, config=None: ("enough", "summary https://src.example/a"), outline_llm=outline, reviewer_llm=reviewer, guardrail_llm=FakeGuardrailLLM())
        cfg = {"configurable": {"thread_id": "experience-multiline"}}
        await _run(graph, cfg, _initial())
        chunks = await _run(graph, cfg, Command(resume={"decision": "accept", "angle_index": 0, "experience": "line one\nline two"}))
        intr = await _interrupt(chunks)
        values = (await graph.aget_state(cfg)).values
    assert intr["type"] == "angle_choice"
    assert intr["issues"] == ["experience must be a single line"]
    assert values["accepted_outline"] is None
    assert writer.calls == []
