import aiosqlite
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from research_post.services.chat_titles import (
    DEFAULT_TITLE,
    ensure_titles_table,
    generate_title,
    get_title,
    is_meaningful_message,
    maybe_generate_title,
)


class FakeTitleLLM(BaseChatModel):
    text: str = "Understanding LangGraph"

    @property
    def _llm_type(self) -> str:
        return "fake-title"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.text))]
        )


@pytest.fixture
async def conn():
    connection = await aiosqlite.connect(":memory:")
    await ensure_titles_table(connection)
    try:
        yield connection
    finally:
        await connection.close()


@pytest.mark.parametrize("text", ["Hi", "Hello", "OK", "Thanks", "hey there", "how are you?"])
def test_greetings_are_not_meaningful(text):
    assert is_meaningful_message(text) is False


@pytest.mark.parametrize(
    "text", ["What is LangGraph?", "Explain RAG architecture", "Fix bug"]
)
def test_meaningful_messages(text):
    assert is_meaningful_message(text) is True


async def test_greeting_keeps_default_title(conn):
    assert await maybe_generate_title(conn, "t1", "Hi", FakeTitleLLM()) == DEFAULT_TITLE
    assert await get_title(conn, "t1") == DEFAULT_TITLE


async def test_meaningful_first_message_generates_title(conn):
    title = await maybe_generate_title(
        conn, "t1", "What is LangGraph?", FakeTitleLLM(text="Understanding LangGraph")
    )
    assert title == "Understanding LangGraph"
    assert await get_title(conn, "t1") == "Understanding LangGraph"


async def test_meaningful_follow_up_replaces_default_title(conn):
    await maybe_generate_title(conn, "t1", "Hello", FakeTitleLLM())
    title = await maybe_generate_title(
        conn, "t1", "Explain RAG architecture", FakeTitleLLM(text="RAG Architecture")
    )
    assert title == "RAG Architecture"


async def test_existing_title_is_never_overwritten(conn):
    await maybe_generate_title(conn, "t1", "What is LangGraph?", FakeTitleLLM())
    result = await maybe_generate_title(
        conn, "t1", "Explain RAG architecture", FakeTitleLLM(text="Different Title")
    )
    assert result is None
    assert await get_title(conn, "t1") == "Understanding LangGraph"


async def test_generate_title_strips_and_truncates():
    llm = FakeTitleLLM(text='"Building AWS Glue ETL Pipeline For Data"')
    assert await generate_title("Build an ETL pipeline using AWS Glue", llm) == (
        "Building AWS Glue ETL Pipeline For"
    )


async def test_generate_title_rejects_generic_output():
    llm = FakeTitleLLM(text="General Conversation Starter")
    assert await generate_title("hi there friend", llm) == "hi there friend"
