from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

DEFAULT_TONE = "neutral"
MAX_PROMPT_POSTS = 3
MAX_PROMPT_FEEDBACK = 3
MAX_TEXT_CHARS = 280
MAX_SAVE_ATTEMPTS = 3

DEFAULT_MEMORY_CONTEXT: dict[str, Any] = {
    "tone": DEFAULT_TONE,
    "preferences": {},
    "recent_posts": [],
    "recent_feedback": [],
    "warning": None,
}


class MemoryStore(Protocol):
    def get_preferences(self, user_id: str) -> dict[str, Any] | None: ...
    def set_preferences(self, user_id: str, *, tone: str, preferences: dict[str, Any]) -> None: ...
    def list_recent_posts(self, user_id: str, *, limit: int) -> list[dict[str, Any]]: ...
    def list_recent_feedback(self, user_id: str, *, limit: int) -> list[dict[str, Any]]: ...
    def save_post(self, user_id: str, *, post_id: str, topic: str, text: str) -> None: ...
    def save_feedback(
        self,
        user_id: str,
        *,
        feedback_id: str,
        topic: str,
        feedback: str,
        published: bool,
    ) -> None: ...
    def save_unconfirmed(
        self,
        user_id: str,
        *,
        publish_attempt_id: str,
        topic: str,
        text: str,
        reason: str,
    ) -> None: ...


@dataclass
class SqliteMemoryStore:
    db_path: Path | str

    def _connect(self) -> sqlite3.Connection:
        path = Path(self.db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(path)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS prefs(user_id TEXT PRIMARY KEY, tone TEXT, preferences TEXT)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS past_posts(user_id TEXT, post_id TEXT, topic TEXT, text TEXT, "
            "PRIMARY KEY(user_id, post_id))"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS feedback(user_id TEXT, feedback_id TEXT PRIMARY KEY, topic TEXT, "
            "feedback TEXT, published INTEGER)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS unconfirmed(user_id TEXT, publish_attempt_id TEXT PRIMARY KEY, "
            "topic TEXT, text TEXT, reason TEXT)"
        )
        conn.commit()
        return conn

    def get_preferences(self, user_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT tone, preferences FROM prefs WHERE user_id=?", (user_id,)
            ).fetchone()
        if row is None:
            return None
        return {"tone": row[0], "preferences": json.loads(row[1])}

    def set_preferences(self, user_id: str, *, tone: str, preferences: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO prefs(user_id,tone,preferences) VALUES(?,?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET tone=excluded.tone, preferences=excluded.preferences",
                (user_id, tone, json.dumps(preferences)),
            )
            conn.commit()

    def list_recent_posts(self, user_id: str, *, limit: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT post_id, topic, text FROM past_posts WHERE user_id=? ORDER BY rowid DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        return [{"post_id": r[0], "topic": r[1], "text": r[2]} for r in rows]

    def list_recent_feedback(self, user_id: str, *, limit: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT feedback_id, topic, feedback, published FROM feedback WHERE user_id=? ORDER BY rowid DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        return [
            {"feedback_id": r[0], "topic": r[1], "feedback": r[2], "published": bool(r[3])}
            for r in rows
        ]

    def save_post(self, user_id: str, *, post_id: str, topic: str, text: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO past_posts(user_id,post_id,topic,text) VALUES(?,?,?,?)",
                (user_id, post_id, topic, text),
            )
            conn.commit()

    def save_feedback(
        self,
        user_id: str,
        *,
        feedback_id: str,
        topic: str,
        feedback: str,
        published: bool,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO feedback(user_id,feedback_id,topic,feedback,published) VALUES(?,?,?,?,?)",
                (user_id, feedback_id, topic, feedback, int(published)),
            )
            conn.commit()

    def save_unconfirmed(
        self,
        user_id: str,
        *,
        publish_attempt_id: str,
        topic: str,
        text: str,
        reason: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO unconfirmed(user_id,publish_attempt_id,topic,text,reason) VALUES(?,?,?,?,?)",
                (user_id, publish_attempt_id, topic, text, reason),
            )
            conn.commit()


def _require_user_id(user_id: str) -> str:
    if not user_id or not str(user_id).strip():
        raise ValueError("empty user_id")
    return str(user_id)


def set_user_preferences(
    store: MemoryStore,
    user_id: str,
    *,
    tone: str | None = None,
    preferences: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # USER-ONLY. LLM/agent code must not call this.
    user_id = _require_user_id(user_id)
    current = store.get_preferences(user_id) or {"tone": DEFAULT_TONE, "preferences": {}}
    next_tone = current["tone"] if tone is None else tone
    next_prefs = dict(current.get("preferences") or {})
    if preferences is not None:
        next_prefs.update(preferences)
    store.set_preferences(user_id, tone=next_tone, preferences=next_prefs)
    return {"tone": next_tone, "preferences": next_prefs}


def load_memory(store: MemoryStore, user_id: str) -> dict[str, Any]:
    user_id = _require_user_id(user_id)
    try:
        prefs = store.get_preferences(user_id)
        posts = store.list_recent_posts(user_id, limit=MAX_PROMPT_POSTS)
        feedback = store.list_recent_feedback(user_id, limit=MAX_PROMPT_FEEDBACK)
    except Exception as exc:  # noqa: BLE001
        return {
            **DEFAULT_MEMORY_CONTEXT,
            "warning": f"load failed: {exc.__class__.__name__}; using defaults; stored data not overwritten",
        }
    if prefs is None:
        return {
            **DEFAULT_MEMORY_CONTEXT,
            "recent_posts": posts,
            "recent_feedback": feedback,
        }
    return {
        "tone": prefs["tone"],
        "preferences": prefs.get("preferences") or {},
        "recent_posts": posts,
        "recent_feedback": feedback,
        "warning": None,
    }


def _clip(text: str, limit: int = MAX_TEXT_CHARS) -> str:
    text = str(text)
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def memory_context_for_prompt(memory_context: dict[str, Any] | None) -> dict[str, Any]:
    ctx = memory_context or DEFAULT_MEMORY_CONTEXT
    posts = [
        {"post_id": p.get("post_id"), "topic": _clip(p.get("topic", "")), "text": _clip(p.get("text", ""))}
        for p in (ctx.get("recent_posts") or [])[:MAX_PROMPT_POSTS]
    ]
    feedback = [
        {
            "topic": _clip(f.get("topic", "")),
            "feedback": _clip(f.get("feedback", "")),
            "published": bool(f.get("published", False)),
        }
        for f in (ctx.get("recent_feedback") or [])[:MAX_PROMPT_FEEDBACK]
    ]
    return {
        "tone": ctx.get("tone", DEFAULT_TONE),
        "preferences": ctx.get("preferences") or {},
        "recent_posts": posts,
        "recent_feedback": feedback,
    }


def save_feedback(
    store: MemoryStore,
    user_id: str,
    *,
    topic: str,
    feedback: str,
    published: bool,
    feedback_id: str | None = None,
) -> str:
    user_id = _require_user_id(user_id)
    if feedback_id is None:
        payload = f"{user_id}|{topic}|{feedback}|{published}".encode()
        feedback_id = __import__("hashlib").sha256(payload).hexdigest()[:24]
    store.save_feedback(user_id, feedback_id=feedback_id, topic=topic, feedback=feedback, published=published)
    return feedback_id


def record_unconfirmed_publish(
    store: MemoryStore,
    user_id: str,
    *,
    publish_attempt_id: str,
    topic: str,
    text: str,
    reason: str,
) -> None:
    user_id = _require_user_id(user_id)
    store.save_unconfirmed(
        user_id,
        publish_attempt_id=publish_attempt_id,
        topic=topic,
        text=text,
        reason=reason,
    )


def save_post_with_retry(
    store: MemoryStore,
    user_id: str,
    *,
    post_id: str,
    topic: str,
    text: str,
    max_attempts: int = MAX_SAVE_ATTEMPTS,
) -> dict[str, Any]:
    user_id = _require_user_id(user_id)
    error: str | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            store.save_post(user_id, post_id=post_id, topic=topic, text=text)
            return {"saved": True, "attempts": attempt, "error": None}
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
    return {"saved": False, "attempts": max_attempts, "error": error}
