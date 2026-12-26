import re

import aiosqlite
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from research_post.workflow.chat_graph import make_llm, message_text

DEFAULT_TITLE = "New Chat"

_SMALL_TALK = frozenset(
    {
        "hi", "hii", "hello", "hey", "yo", "sup", "ok", "okay", "k", "thanks",
        "thank", "thx", "you", "bye", "goodbye", "good", "morning", "evening",
        "night", "there", "how", "are", "what", "up", "yes", "no", "sure",
        "cool", "nice", "great", "please", "a", "lot", "is", "the", "an", "me",
        "my", "i", "we", "it", "this", "that", "and", "or", "but", "to", "of",
        "on", "in", "at", "for", "with", "about", "can", "could", "would",
        "will", "do", "does", "did", "help",
    }
)

_GENERIC_TITLES = frozenset(
    {
        "chat", "conversation", "new chat", "hello", "greeting", "help",
        "question", "user question", "general discussion",
    }
)

_GENERIC_MARKERS = ("conversation", "greeting", "general discussion", "small talk")

_TITLE_INSTRUCTIONS = (
    "Create a title for a conversation that starts with the user message below. "
    "Rules: 3 to 6 words, name the specific topic and key terms, title case, "
    "no quotes, no punctuation at the end, no filler words. "
    "Never use generic titles like 'Chat', 'Conversation', 'Greeting', "
    "'Question' or 'Help'. Reply with the title only."
)


def is_meaningful_message(text: str) -> bool:
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    tokens = [token for token in cleaned.split() if token not in _SMALL_TALK]
    return len(" ".join(tokens)) >= 6


async def ensure_titles_table(conn: aiosqlite.Connection) -> None:
    await conn.execute(
        "CREATE TABLE IF NOT EXISTS thread_titles ("
        "thread_id TEXT PRIMARY KEY, title TEXT NOT NULL)"
    )
    await conn.commit()


async def get_titles(conn: aiosqlite.Connection) -> dict[str, str]:
    async with conn.execute("SELECT thread_id, title FROM thread_titles") as cursor:
        return {row[0]: row[1] for row in await cursor.fetchall()}


async def get_title(conn: aiosqlite.Connection, thread_id: str) -> str | None:
    async with conn.execute(
        "SELECT title FROM thread_titles WHERE thread_id = ?", (thread_id,)
    ) as cursor:
        row = await cursor.fetchone()
    return row[0] if row else None


async def set_title(conn: aiosqlite.Connection, thread_id: str, title: str) -> None:
    await conn.execute(
        "INSERT INTO thread_titles (thread_id, title) VALUES (?, ?) "
        "ON CONFLICT(thread_id) DO UPDATE SET title = excluded.title",
        (thread_id, title),
    )
    await conn.commit()


async def generate_title(first_message: str, llm: BaseChatModel | None = None) -> str:
    model = llm or make_llm()
    response = await model.ainvoke(
        [
            SystemMessage(content=_TITLE_INSTRUCTIONS),
            HumanMessage(content=first_message[:2000]),
        ]
    )
    title = " ".join(message_text(response).split()).strip("\"'`#*- ")
    words = title.split()
    if len(words) > 6:
        title = " ".join(words[:6])
    lower = title.lower()
    if (
        not title
        or lower in _GENERIC_TITLES
        or (len(words) <= 4 and any(marker in lower for marker in _GENERIC_MARKERS))
    ):
        fallback = " ".join(first_message.split())[:40].rstrip()
        title = fallback or "New chat"
    return title


async def maybe_generate_title(
    conn: aiosqlite.Connection,
    thread_id: str,
    message: str,
    llm: BaseChatModel | None = None,
) -> str | None:
    current = await get_title(conn, thread_id)
    if current and current != DEFAULT_TITLE:
        return None
    if not is_meaningful_message(message):
        if current is None:
            await set_title(conn, thread_id, DEFAULT_TITLE)
            return DEFAULT_TITLE
        return None
    title = await generate_title(message, llm)
    await set_title(conn, thread_id, title)
    return title
