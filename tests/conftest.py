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



class FakeGuardrailLLM:
    def __init__(self, replies=None):
        self.replies = list(replies or [])
        self.calls = []

    async def ainvoke(self, messages, config=None):
        self.calls.append(messages)
        if not self.replies:
            return AIMessage(content=json.dumps({"passed": True, "issues": []}))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if callable(reply):
            reply = reply(messages)
        if isinstance(reply, str):
            return AIMessage(content=reply)
        return AIMessage(content=json.dumps(reply))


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


@pytest.fixture(autouse=True)
def disable_langfuse(monkeypatch):
    monkeypatch.setenv("LANGFUSE_ENABLED", "false")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    from research_post.config import get_settings
    get_settings.cache_clear()
    from research_post.observability.tracing import reset_tracing_for_tests
    reset_tracing_for_tests()
    yield
    reset_tracing_for_tests()
    get_settings.cache_clear()


async def drive_to_approval(graph, config, payload):
    """Drive P5 graph through angle/no-source interrupts until approval interrupt."""
    from langgraph.types import Command
    current = payload
    last_chunks = []
    for _ in range(20):
        chunks = []
        async for chunk in graph.astream(current, config, stream_mode="updates"):
            chunks.append(chunk)
        last_chunks = chunks
        intr = None
        for c in chunks:
            if "__interrupt__" in c:
                intr = c["__interrupt__"][0].value
        if not isinstance(intr, dict):
            return chunks
        if intr.get("type") == "angle_choice":
            current = Command(resume={"decision": "accept", "angle_index": 0})
            continue
        if intr.get("type") == "research_no_sources":
            current = Command(resume={"choice": "continue"})
            continue
        return chunks
    return last_chunks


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
