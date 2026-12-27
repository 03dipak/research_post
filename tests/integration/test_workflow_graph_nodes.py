import pytest
from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from research_post.memory.store import SqliteMemoryStore
from research_post.services.publishing import FakePublisher
from research_post.workflow.graph import build_workflow_graph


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
        )
        nodes = set(graph.get_graph().nodes.keys())
    assert "research" in nodes
    assert "verified_sources" in nodes
