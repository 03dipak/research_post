import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from research_post.memory.store import SqliteMemoryStore
from research_post.services.publishing import FakePublisher
from research_post.workflow.graph import build_workflow_graph
from tests.conftest import FakeGuardrailLLM, FakeOutlineLLM, FakeReviewLLM


class _FakeWriterLLM:
    async def ainvoke(self, messages):
        return AIMessage(content="POST")


@pytest.mark.asyncio
async def test_workflow_graph_contains_research_nodes(tmp_path):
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
        g = graph.get_graph()
        nodes = set(g.nodes.keys())
        edges = {(e.source, e.target) for e in g.edges}
    assert "research" in nodes
    assert "verified_sources" in nodes
    assert "outline" in nodes
    assert "angle_choice" in nodes
    assert "reviewer" in nodes
    assert ("writer", "supervisor") in edges
    assert ("reviewer", "supervisor") in edges
    assert ("outline", "angle_choice") in edges
    assert ("writer", "output_guardrail") not in edges


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["outline_llm", "reviewer_llm"])
async def test_workflow_graph_requires_outline_and_review_llms(tmp_path, missing):
    kwargs = {"outline_llm": FakeOutlineLLM(), "reviewer_llm": FakeReviewLLM()}
    kwargs[missing] = None
    async with AsyncSqliteSaver.from_conn_string(str(tmp_path / "wf.db")) as saver:
        await saver.setup()
        with pytest.raises(ValueError, match="never skips outline or review"):
            build_workflow_graph(
                checkpointer=saver,
                llm=_FakeWriterLLM(),
                publisher=FakePublisher(),
                memory_store=SqliteMemoryStore(tmp_path / "mem.db"),
                **kwargs,
            )
