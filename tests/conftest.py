import json

import aiosqlite
import pytest
import pytest_asyncio
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from research_post.services import chat_titles
from research_post.services.chat_titles import ensure_titles_table
from research_post.workflow import chat_graph
from research_post.workflow.chat_graph import build_graph


class FakeLLM(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        last = messages[-1].content
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=f"echo: {last}"))]
        )


class FakeOutlineLLM:
    def __init__(self, angles=None):
        self.angles = angles or [
            {"title": "Angle A", "rationale": "first angle", "source_urls": []},
            {"title": "Angle B", "rationale": "second angle", "source_urls": []},
        ]
        self.calls = []

    async def ainvoke(self, messages, config=None):
        self.calls.append(messages)
        return AIMessage(content=json.dumps({"angles": self.angles}))


class FakeReviewLLM:
    def __init__(self, passed=True):
        self.passed = passed
        self.calls = []

    async def ainvoke(self, messages, config=None):
        self.calls.append(messages)
        return AIMessage(
            content=json.dumps(
                {
                    "passed": self.passed,
                    "issues": [] if self.passed else ["unsupported claim"],
                    "summary": "reviewed",
                }
            )
        )


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(chat_graph, "make_llm", lambda settings=None: fake)
    monkeypatch.setattr(chat_titles, "make_llm", lambda settings=None: fake)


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
