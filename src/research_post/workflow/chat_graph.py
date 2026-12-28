from collections.abc import AsyncIterator
from functools import partial

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from pydantic import SecretStr

from research_post.config import Settings, get_settings


def message_text(message: BaseMessage | object) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "\n".join(parts)


def make_llm(settings: Settings | None = None) -> BaseChatModel:
    cfg = settings or get_settings()
    if cfg.main_llm_provider == "groq":
        if not cfg.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not set in .env")
        return ChatGroq(
            model=cfg.groq_main_model,
            api_key=SecretStr(cfg.groq_api_key),
            temperature=0,
            reasoning_effort=cfg.groq_reasoning_effort,
        )
    if not cfg.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in .env")
    return ChatGoogleGenerativeAI(
        model=cfg.gemini_main_model,
        api_key=cfg.gemini_api_key,
    )


async def _chat(state: MessagesState, llm: BaseChatModel) -> dict:
    return {"messages": [await llm.ainvoke(state["messages"])]}


def build_graph(
    checkpointer: AsyncSqliteSaver,
    llm: BaseChatModel | None = None,
):
    builder = StateGraph(MessagesState)
    builder.add_node("chat", partial(_chat, llm=llm or make_llm()))
    builder.add_edge(START, "chat")
    builder.add_edge("chat", END)
    return builder.compile(checkpointer=checkpointer)


async def list_thread_ids(checkpointer: AsyncSqliteSaver) -> list[str]:
    async with checkpointer.conn.execute(
        "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY MAX(checkpoint_id) DESC"
    ) as cursor:
        rows = await cursor.fetchall()
    return [row[0] for row in rows]


async def load_messages(graph, thread_id: str) -> list[BaseMessage]:
    state = await graph.aget_state({"configurable": {"thread_id": thread_id}})
    return state.values.get("messages", [])


def trace_config(thread_id: str, settings: Settings | None = None) -> dict[str, object]:
    cfg = settings or get_settings()
    config: dict[str, object] = {
        "configurable": {"thread_id": thread_id},
        "metadata": {"langfuse_session_id": thread_id},
    }
    if cfg.langfuse_enabled and cfg.langfuse_public_key and cfg.langfuse_secret_key:
        from langfuse.langchain import CallbackHandler

        config["callbacks"] = [CallbackHandler(public_key=cfg.langfuse_public_key)]
    return config


async def stream_reply(graph, thread_id: str, text: str) -> AsyncIterator[str]:
    async for chunk, metadata in graph.astream(
        {"messages": [HumanMessage(content=text)]},
        trace_config(thread_id),
        stream_mode="messages",
    ):
        if metadata.get("langgraph_node") == "chat" and getattr(chunk, "content", None):
            yield message_text(chunk)
