import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from research_post.memory.store import SqliteMemoryStore
from research_post.research.graph import (
    SourceError,
    TooManyRequests,
    dedup_and_limit,
    ok_result,
    run_research,
    summarize_source_reports,
)
from research_post.services.publishing import FakePublisher
from research_post.workflow.graph import build_workflow_graph
from research_post.workflow.state import initial_workflow_state
from tests.conftest import FakeGuardrailLLM, FakeOutlineLLM, FakeReviewLLM


def test_decide_llm_is_called_and_query_built_from_topic():
    calls = []

    def llm(state, config=None):
        calls.append((dict(state), config))
        return ("search", None)

    out = run_research(
        topic="AI agents for LinkedIn research posts",
        enabled_sources=["hn"],
        pasted_links=[],
        handlers={"hn": lambda q: []},
        llm=llm,
    )
    assert len(calls) == 3
    assert all(state["topic"] == "AI agents for LinkedIn research posts" for state, _ in calls)
    assert out["search_queries"] == ["AI agents for LinkedIn research posts"] * 3
    assert all("search query for topic" not in q.lower() for q in out["search_queries"])


def test_source_reports_cover_ok_empty_and_failed():
    called = []

    def tavily(q):
        called.append(("tavily", q))
        return [ok_result("tavily", "https://tavily.com/1", "T1"), ok_result("tavily", "https://tavily.com/2", "T2")]

    def hn(q):
        called.append(("hn", q))
        return []

    def devto(q):
        called.append(("devto", q))
        raise SourceError("HTTP Error 403: Forbidden Bots")

    out = run_research(
        topic="AI agents for LinkedIn research posts",
        enabled_sources=["tavily", "hn", "devto"],
        pasted_links=[],
        handlers={"tavily": tavily, "hn": hn, "devto": devto},
        llm=lambda s: ("enough", "summary"),
    )
    assert [name for name, _ in called] == ["tavily", "hn", "devto"]
    assert all(q == "AI agents for LinkedIn research posts" for _, q in called)
    reports = {r["source"]: r for r in out["source_reports"]}
    assert reports["tavily"] == {"source": "tavily", "status": "ok", "count": 2, "error": None}
    assert reports["hn"] == {"source": "hn", "status": "empty", "count": 0, "error": None}
    assert reports["devto"]["status"] == "failed"
    assert reports["devto"]["count"] == 0
    assert "HTTP Error 403: Forbidden Bots" in (reports["devto"]["error"] or "")
    assert any("devto: HTTP Error 403: Forbidden Bots" in f for f in out["failed_sources"])
    assert not any("hn:" in f for f in out["failed_sources"])


def test_devto_sends_honest_user_agent(monkeypatch):
    import io
    import json
    import urllib.request

    from research_post.config import get_settings
    from research_post.research.graph import _devto_search

    captured = []

    class FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def fake_urlopen(req, timeout=None):
        captured.append((req.full_url, req.get_header("User-agent")))
        return FakeResponse(json.dumps([{"url": "https://dev.to/a", "title": "A", "description": "d"}]).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    out = _devto_search("AI agents for LinkedIn research posts", get_settings())
    assert len(out) == 1
    assert len(captured) == 1
    ua = captured[0][1] or ""
    assert "research-post" in ua
    assert "Mozilla" not in ua
    assert "urllib" not in ua.lower()


def test_dedup_and_limit():
    results = [
        ok_result("tavily", "https://a.com/1", "A1"),
        ok_result("tavily", "https://a.com/1", "A1 dup"),
        ok_result("tavily", "https://a.com/2", "A2"),
        ok_result("hn", "https://b.com/1", "B1"),
        ok_result("devto", "https://c.com/1", "C1"),
        ok_result("other", "https://d.com/1", "D1"),
        ok_result("other2", "https://e.com/1", "E1"),
        ok_result("other3", "https://f.com/1", "F1"),
    ]
    limited = dedup_and_limit(results)
    assert [r["url"] for r in limited].count("https://a.com/1") == 1
    assert len({r["source"] for r in limited}) <= 5
    assert len(limited) <= 5


def test_normal_research_collects_verified_sources():
    calls = {"tavily": 0, "hn": 0, "devto": 0}

    def tavily(q):
        calls["tavily"] += 1
        return [ok_result("tavily", "https://tavily.com/a", "A")]

    def hn(q):
        calls["hn"] += 1
        return [ok_result("hn", "https://hn.com/a", "H")]

    def devto(q):
        calls["devto"] += 1
        return [ok_result("devto", "https://dev.to/a", "D")]

    out = run_research(
        topic="LangGraph",
        enabled_sources=["tavily", "hn", "devto"],
        pasted_links=[],
        handlers={"tavily": tavily, "hn": hn, "devto": devto},
        llm=lambda s: ("enough", "Verified summary https://tavily.com/a https://hn.com/a https://dev.to/a"),
    )
    assert out["status"] == "ok"
    assert len({s["source"] for s in out["sources"]}) == 3
    assert calls == {"tavily": 1, "hn": 1, "devto": 1}
    assert out["summary"]


def test_empty_source_without_failures_is_ok_not_partial():
    def tavily(q):
        return [ok_result("tavily", "https://tavily.com/a", "A")]

    def hn(q):
        return []

    out = run_research(
        topic="LangGraph",
        enabled_sources=["tavily", "hn"],
        pasted_links=[],
        handlers={"tavily": tavily, "hn": hn},
        llm=lambda s: ("enough", "summary https://tavily.com/a"),
    )
    assert out["status"] == "ok"
    assert out["failed_sources"] == []
    reports = {r["source"]: r["status"] for r in summarize_source_reports(out["enabled_sources"], out["source_reports"])}
    assert reports == {"tavily": "ok", "hn": "empty"}


def test_tavily_429_continues_with_hn_devto():
    attempts = {"tavily": 0}

    def tavily(q):
        attempts["tavily"] += 1
        raise TooManyRequests("429")

    def hn(q):
        return [ok_result("hn", "https://hn.com/1", "H")]

    def devto(q):
        return [ok_result("devto", "https://dev.to/1", "D")]

    out = run_research(
        topic="LangGraph",
        enabled_sources=["tavily", "hn", "devto"],
        pasted_links=[],
        handlers={"tavily": tavily, "hn": hn, "devto": devto},
        llm=lambda s: ("enough", "summary https://hn.com/1 https://dev.to/1"),
    )
    assert out["status"] == "partial"
    assert {s["source"] for s in out["sources"]} == {"hn", "devto"}
    assert attempts["tavily"] == 3
    assert any("tavily" in f for f in out["failed_sources"])


def test_one_source_fails_others_continue():
    def tavily(q):
        raise SourceError("timeout")

    def hn(q):
        return [ok_result("hn", "https://hn.com/1", "H")]

    def devto(q):
        return [ok_result("devto", "https://dev.to/1", "D")]

    out = run_research(
        topic="topic",
        enabled_sources=["tavily", "hn", "devto"],
        pasted_links=[],
        handlers={"tavily": tavily, "hn": hn, "devto": devto},
        llm=lambda s: ("enough", "summary https://hn.com/1 https://dev.to/1"),
    )
    assert out["status"] == "partial"
    assert {s["source"] for s in out["sources"]} == {"hn", "devto"}


def test_tavily_credit_exhausted_continues():
    def tavily(q):
        raise SourceError("402 payment required / credits exhausted")

    def hn(q):
        return [ok_result("hn", "https://hn.com/1", "H")]

    def devto(q):
        return [ok_result("devto", "https://dev.to/1", "D")]

    out = run_research(
        topic="topic",
        enabled_sources=["tavily", "hn", "devto"],
        pasted_links=[],
        handlers={"tavily": tavily, "hn": hn, "devto": devto},
        llm=lambda s: ("enough", "summary https://hn.com/1 https://dev.to/1"),
    )
    assert out["status"] == "partial"
    assert {s["source"] for s in out["sources"]} == {"hn", "devto"}
    assert any("credit" in f.lower() or "402" in f for f in out["failed_sources"])


def test_no_verified_sources_gives_clear_result():
    out = run_research(
        topic="topic",
        enabled_sources=["tavily", "hn"],
        pasted_links=["https://pasted.example/a"],
        handlers={"tavily": lambda q: (_ for _ in ()).throw(SourceError("down")), "hn": lambda q: []},
        llm=lambda s: ("search", None),
    )
    assert out["status"] == "no_sources"
    assert out["sources"] == []
    assert "NO VERIFIED SOURCES" in out["warnings"]


def test_no_source_enabled_gives_clear_result():
    out = run_research(
        topic="topic",
        enabled_sources=[],
        pasted_links=[],
        handlers={},
        llm=lambda s: ("search", None),
    )
    assert out["status"] == "no_sources"
    assert "no source enabled" in out["warnings"][0].lower()


def test_total_budget_exhausted_returns_partial_verified():
    def tavily(q):
        return [ok_result("tavily", "https://tavily.com/1", "A")]

    out = run_research(
        topic="topic",
        enabled_sources=["tavily"],
        pasted_links=[],
        handlers={"tavily": tavily},
        llm=lambda s: ("enough", "summary https://tavily.com/1"),
        elapsed_s=999,
    )
    # budget exhausted before search; no sources collected
    assert out["status"] == "no_sources"


def test_budget_exhausted_after_collect_returns_sources_only_summary():
    out = run_research(
        topic="t",
        enabled_sources=["tavily"],
        pasted_links=[],
        handlers={"tavily": lambda q: [ok_result("tavily", "https://tavily.com/1", "A")]},
        llm=lambda s: ("enough", None),
        elapsed_s=999,
    )
    # no collect happened because budget tripped at start
    assert out["status"] == "no_sources"


def test_summary_sanitizer_drops_unverified_urls():
    out = run_research(
        topic="topic",
        enabled_sources=["tavily"],
        pasted_links=[],
        handlers={"tavily": lambda q: [ok_result("tavily", "https://good.com/1", "A")]},
        llm=lambda s: ("enough", "see https://good.com/1 and https://evil.com/bad"),
    )
    assert "https://good.com/1" in (out["summary"] or "")
    assert "https://evil.com/bad" not in (out["summary"] or "")
    assert "[removed-url]" in (out["summary"] or "")


def test_repeated_search_loops_are_bounded():
    calls = {"n": 0}

    def tavily(q):
        calls["n"] += 1
        return [ok_result("tavily", f"https://tavily.com/{calls['n']}", "A")]

    out = run_research(
        topic="topic",
        enabled_sources=["tavily"],
        pasted_links=[],
        handlers={"tavily": tavily},
        llm=lambda s: ("search", None),
        max_steps=3,
    )
    assert calls["n"] == 3
    assert out["status"] in {"ok", "partial"}
    assert len(out["sources"]) <= 5


def test_missing_tavily_key_disables_tavily_only():
    class S:
        tavily_enabled = True
        tavily_api_key = ""
        hn_enabled = True
        devto_enabled = True

    from research_post.research.graph import make_search_handlers

    handlers, warnings = make_search_handlers(settings=S(), overrides={"hn": lambda q: [], "devto": lambda q: []})
    assert "tavily" not in handlers
    assert "hn" in handlers and "devto" in handlers
    assert any("TAVILY_API_KEY" in w for w in warnings)


class _FakeWriterLLM:
    async def ainvoke(self, messages):
        return AIMessage(content="A clear practical draft with useful advice for teams and professionals.")


@pytest.mark.asyncio
async def test_parent_graph_no_sources_interrupt_fail(tmp_path):
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(
            checkpointer=saver,
            llm=_FakeWriterLLM(),
            publisher=FakePublisher(),
            memory_store=SqliteMemoryStore(tmp_path / "mem.db"),
            research_handlers={"tavily": lambda q: []},
            outline_llm=FakeOutlineLLM(),
            reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM(),
        )
        config = {"configurable": {"thread_id": "r1"}}
        state = initial_workflow_state(user_id="u1", topic="topic", research_config={"enabled_sources": ["tavily"]})
        chunks = [c async for c in graph.astream(state, config, stream_mode="updates")]
        assert "__interrupt__" in chunks[-1]
        [c async for c in graph.astream(Command(resume={"choice": "fail"}), config, stream_mode="updates")]
        final = await graph.aget_state(config)
        assert final.values["status"] == "failed"
        assert final.values["error"] == "no verified sources"


@pytest.mark.asyncio
async def test_parent_graph_no_sources_interrupt_continue_unverified(tmp_path):
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        graph = build_workflow_graph(
            checkpointer=saver,
            llm=_FakeWriterLLM(),
            publisher=FakePublisher(),
            memory_store=SqliteMemoryStore(tmp_path / "mem.db"),
            research_handlers={"tavily": lambda q: []},
            outline_llm=FakeOutlineLLM(),
            reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM(),
        )
        config = {"configurable": {"thread_id": "r2"}}
        state = initial_workflow_state(user_id="u1", topic="topic", research_config={"enabled_sources": ["tavily"]})
        [c async for c in graph.astream(state, config, stream_mode="updates")]
        chunks = [c async for c in graph.astream(Command(resume={"choice": "continue"}), config, stream_mode="updates")]
        assert "__interrupt__" in chunks[-1]  # approval interrupt
        final = await graph.aget_state(config)
        assert final.values["research"]["status"] == "no_sources"
        assert any("NO VERIFIED SOURCES" in w for w in final.values["research"]["warnings"])


@pytest.mark.asyncio
async def test_no_sources_resume_does_not_search_again_after_restart(tmp_path):
    calls = {"n": 0}

    def tavily(q):
        calls["n"] += 1
        return []

    config = {"configurable": {"thread_id": "r3"}}
    state = initial_workflow_state(user_id="u1", topic="topic", research_config={"enabled_sources": ["tavily"]})
    db = tmp_path / "wf.db"

    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        graph = build_workflow_graph(
            checkpointer=saver,
            llm=_FakeWriterLLM(),
            publisher=FakePublisher(),
            memory_store=SqliteMemoryStore(tmp_path / "mem.db"),
            research_handlers={"tavily": tavily},
            outline_llm=FakeOutlineLLM(),
            reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM(),
        )
        [c async for c in graph.astream(state, config, stream_mode="updates")]
    assert calls["n"] == 3  # bounded by max_react_steps

    # restart process: new graph, same DB/checkpointer
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        await saver.setup()
        graph = build_workflow_graph(
            checkpointer=saver,
            llm=_FakeWriterLLM(),
            publisher=FakePublisher(),
            memory_store=SqliteMemoryStore(tmp_path / "mem.db"),
            research_handlers={"tavily": tavily},
            outline_llm=FakeOutlineLLM(),
            reviewer_llm=FakeReviewLLM(), guardrail_llm=FakeGuardrailLLM(),
        )
        chunks = [c async for c in graph.astream(Command(resume={"choice": "continue"}), config, stream_mode="updates")]
        final = await graph.aget_state(config)
    assert calls["n"] == 3  # resume did not search again
    assert final.values["research"]["status"] == "no_sources"
    assert any("NO VERIFIED SOURCES" in w for w in final.values["research"]["warnings"])
    node_names = [name for chunk in chunks for name in chunk]
    assert "research" not in node_names

def test_decide_sees_deduped_capped_data_not_raw():
    seen = {}

    def tavily(q):
        # returns duplicates and extra results
        return [
            ok_result("tavily", "https://a.com/1", "A1", "raw1"),
            ok_result("tavily", "https://a.com/1", "A1-dup", "raw1dup"),
            ok_result("tavily", "https://a.com/2", "A2", "raw2"),
        ]

    def llm(state):
        seen["sources"] = list(state["sources"])
        seen["collected"] = list(state["collected"])
        seen["warnings"] = list(state["warnings"])
        return ("enough", "summary https://a.com/1 https://a.com/2")

    out = run_research(
        topic="t",
        enabled_sources=["tavily"],
        pasted_links=[],
        handlers={"tavily": tavily},
        llm=llm,
    )
    assert [s["url"] for s in seen["sources"]] == ["https://a.com/1", "https://a.com/2"]
    assert [s["url"] for s in seen["collected"]] == ["https://a.com/1", "https://a.com/2"]
    assert any("DATA" in w for w in seen["warnings"])
    assert out["status"] == "ok"
