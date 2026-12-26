import aiosqlite
import pytest_asyncio
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from src.graph import build_graph
from src.titles import ensure_titles_table


class FakeLLM(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        last = messages[-1].content
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=f"echo: {last}"))]
        )


@pytest_asyncio.fixture
async def graph_env():
    conn = await aiosqlite.connect(":memory:")
    saver = AsyncSqliteSaver(conn)
    await saver.setup()
    await ensure_titles_table(saver.conn)
    graph = build_graph(saver, llm=FakeLLM())
    try:
        yield graph, saver
    finally:
        await conn.close()
