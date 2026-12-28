from langchain_core.messages import AIMessage

from research_post.config import Settings
from research_post.workflow.chat_graph import (
    list_thread_ids,
    load_messages,
    make_llm,
    message_text,
    stream_reply,
    trace_config,
)


def test_message_text_normalizes_blocks():
    assert message_text(AIMessage(content="plain")) == "plain"
    assert (
        message_text(AIMessage(content=[{"type": "text", "text": "block"}])) == "block"
    )


async def test_stream_reply_persists_history(graph_env):
    graph, saver = graph_env
    thread_id = "thread-1"

    first = "".join([chunk async for chunk in stream_reply(graph, thread_id, "hello")])
    assert first == "echo: hello"

    second = "".join([chunk async for chunk in stream_reply(graph, thread_id, "again")])
    assert second == "echo: again"

    messages = await load_messages(graph, thread_id)
    assert len(messages) == 4
    assert [message_text(m) for m in messages] == [
        "hello",
        "echo: hello",
        "again",
        "echo: again",
    ]
    assert await list_thread_ids(saver) == [thread_id]


def test_trace_config_toggles_langfuse():
    off = Settings(gemini_api_key="test", langfuse_secret_key="", langfuse_public_key="")
    assert "callbacks" not in trace_config("t1", off)

    keys_no_flag = Settings(
        gemini_api_key="test",
        langfuse_secret_key="secret",
        langfuse_public_key="public",
        langfuse_enabled=False,
    )
    assert "callbacks" not in trace_config("t1", keys_no_flag)

    on = Settings(
        gemini_api_key="test",
        langfuse_secret_key="secret",
        langfuse_public_key="public",
        langfuse_enabled=True,
    )
    config = trace_config("t1", on)
    assert config["metadata"] == {"langfuse_session_id": "t1"}
    assert len(config["callbacks"]) == 1


def test_make_llm_provider_selection():
    groq = make_llm(
        Settings(main_llm_provider="groq", groq_api_key="test", groq_main_model="openai/gpt-oss-20b")
    )
    assert type(groq).__name__ == "ChatGroq"
    assert groq.model == "openai/gpt-oss-20b"

    gemini = make_llm(
        Settings(main_llm_provider="gemini", gemini_api_key="test", gemini_main_model="gemini-3.5-flash")
    )
    assert type(gemini).__name__ == "ChatGoogleGenerativeAI"
    assert gemini.model == "gemini-3.5-flash"
