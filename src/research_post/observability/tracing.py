from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from langfuse import Langfuse, propagate_attributes

from research_post.config import Settings, get_settings

logger = logging.getLogger(__name__)

_CURRENT_USER_ID: ContextVar[str | None] = ContextVar("rp_trace_user_id", default=None)
_CURRENT_SESSION_ID: ContextVar[str | None] = ContextVar("rp_trace_session_id", default=None)

REDACTED = "[REDACTED]"
SENSITIVE_KEY_PARTS = (
    "api_key",
    "secret",
    "token",
    "password",
    "authorization",
    "cookie",
    "memory_context",
    "preferences",
    "recent_posts",
    "recent_feedback",
    "past_posts",
    "feedback",
    "unconfirmed",
    "prompt",
    "messages",
    "draft",
    "approved_text",
    "edited_draft",
    "content",
    "text",
)
SECRET_PREFIXES = ("gsk_", "tvly-", "sk-", "Bearer ", "pk-lf-", "sk-lf-")

_CLIENT: Langfuse | None = None
_CLIENT_KEY: tuple[str, str, str] | None = None


def is_tracing_enabled(settings: Settings | None = None) -> bool:
    cfg = settings or get_settings()
    return cfg.langfuse_enabled


def resolve_user_id(cli_user_id: str | None, settings: Settings | None = None) -> str:
    cfg = settings or get_settings()
    value = cfg.default_user_id if cli_user_id is None else cli_user_id
    if not value or not str(value).strip():
        raise ValueError("user_id must not be empty")
    return str(value).strip()


def _secret_values(settings: Settings) -> set[str]:
    values = {
        settings.groq_api_key,
        settings.gemini_api_key,
        settings.tavily_api_key,
        settings.langfuse_secret_key,
        settings.langfuse_public_key,
    }
    return {v for v in values if v and len(v) >= 8}


def _looks_secret_string(value: str, secrets: set[str]) -> bool:
    if value in secrets:
        return True
    return any(value.startswith(prefix) for prefix in SECRET_PREFIXES)


def mask_sensitive(value: Any, *, secrets: set[str] | None = None, _key: str | None = None) -> Any:
    secrets = secrets or set()
    if _key:
        lowered = _key.lower()
        if any(part in lowered for part in SENSITIVE_KEY_PARTS):
            return REDACTED
    if isinstance(value, dict):
        return {str(k): mask_sensitive(v, secrets=secrets, _key=str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [mask_sensitive(v, secrets=secrets) for v in value]
    if isinstance(value, tuple):
        return [mask_sensitive(v, secrets=secrets) for v in value]
    if isinstance(value, str):
        if _looks_secret_string(value, secrets):
            return REDACTED
        for secret in secrets:
            if secret in value:
                return value.replace(secret, REDACTED)
        return value
    return value


def get_langfuse_client(settings: Settings | None = None) -> Langfuse | None:
    global _CLIENT, _CLIENT_KEY
    cfg = settings or get_settings()
    if not is_tracing_enabled(cfg):
        return None
    key = (cfg.langfuse_public_key, cfg.langfuse_secret_key, cfg.langfuse_base_url)
    if _CLIENT is not None and _CLIENT_KEY == key:
        return _CLIENT
    secrets = _secret_values(cfg)
    try:
        client = Langfuse(
            public_key=cfg.langfuse_public_key,
            secret_key=cfg.langfuse_secret_key,
            host=cfg.langfuse_base_url,
            tracing_enabled=True,
            mask=lambda data, **_: mask_sensitive(data, secrets=secrets),
        )
    except Exception:
        logger.debug("langfuse client init failed", exc_info=True)
        return None
    _CLIENT = client
    _CLIENT_KEY = key
    return _CLIENT


def workflow_trace_config(
    *, thread_id: str, user_id: str, settings: Settings | None = None
) -> dict[str, Any]:
    if not thread_id or not str(thread_id).strip():
        raise ValueError("thread_id must not be empty")
    resolved_user = resolve_user_id(user_id, settings)
    cfg = settings or get_settings()
    config: dict[str, Any] = {
        "configurable": {"thread_id": str(thread_id).strip()},
        "metadata": {
            "langfuse_session_id": str(thread_id).strip(),
            "langfuse_user_id": resolved_user,
            "user_id": resolved_user,
            "component": "workflow",
        },
        "tags": ["workflow"],
    }
    # Do not attach LangChain callback handler to avoid auto-capturing prompts/memory.
    # Manual spans carry safe metadata only.
    if is_tracing_enabled(cfg):
        config["metadata"]["tracing_enabled"] = True
    return config


@contextmanager
def bind_trace_context(*, user_id: str | None, session_id: str | None) -> Iterator[None]:
    t1 = _CURRENT_USER_ID.set(user_id)
    t2 = _CURRENT_SESSION_ID.set(session_id)
    try:
        yield
    finally:
        _CURRENT_SESSION_ID.reset(t2)
        _CURRENT_USER_ID.reset(t1)


@contextmanager
def start_span(
    name: str,
    *,
    settings: Settings | None = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[None]:
    cfg = settings or get_settings()
    client = get_langfuse_client(cfg)
    if client is None:
        yield
        return
    safe_meta = mask_sensitive(metadata or {}, secrets=_secret_values(cfg))
    try:
        with client.start_as_current_observation(name=name, as_type="span", metadata=safe_meta):
            yield
    except Exception as e:
        # If Langfuse/span handling caused the issue, don't break workflow.
        # Workflow exceptions propagate normally because they come from yield body.
        if isinstance(e, (RuntimeError, ValueError, TypeError, OSError)):
            # Could be either workflow or tracing; safest is to re-raise workflow
            # exceptions only when no active observation context was created by us.
            # We can't perfectly distinguish; prefer not to swallow workflow errors.
            raise
        raise
    finally:
        # no-op; flush is explicit in runner
        pass


@contextmanager
def observe_span(
    name: str,
    *,
    settings: Settings | None = None,
    metadata: dict[str, Any] | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
) -> Iterator[Any]:
    """Yield a span-like object with update(); never raises from tracing failures."""
    cfg = settings or get_settings()
    client = get_langfuse_client(cfg)
    safe_meta = mask_sensitive(metadata or {}, secrets=_secret_values(cfg))
    resolved_user = user_id or _CURRENT_USER_ID.get()
    resolved_session = session_id or _CURRENT_SESSION_ID.get()

    class _Noop:
        def update(self, **kwargs: Any) -> None:
            return None

    if client is None:
        yield _Noop()
        return
    try:
        cm = client.start_as_current_observation(name=name, as_type="span", metadata=safe_meta)
    except Exception:
        logger.debug("langfuse span create failed", exc_info=True)
        yield _Noop()
        return
    try:
        span = cm.__enter__()
    except Exception:
        logger.debug("langfuse span enter failed", exc_info=True)
        yield _Noop()
        return
    try:
        if resolved_user or resolved_session:
            try:
                with propagate_attributes(user_id=resolved_user, session_id=resolved_session):
                    yield span
                    return
            except Exception:
                logger.debug("langfuse propagate_attributes failed", exc_info=True)
        yield span
    except Exception as exc:
        try:
            span.update(level="ERROR", status_message=type(exc).__name__, metadata={"error_type": type(exc).__name__})
        except Exception:
            logger.debug("langfuse span update failed", exc_info=True)
        raise
    finally:
        try:
            cm.__exit__(None, None, None)
        except Exception:
            logger.debug("langfuse span exit failed", exc_info=True)


def flush_tracing(settings: Settings | None = None) -> None:
    cfg = settings or get_settings()
    client = get_langfuse_client(cfg)
    if client is None:
        return
    try:
        client.flush()
    except Exception:
        logger.debug("langfuse flush failed", exc_info=True)


def reset_tracing_for_tests() -> None:
    global _CLIENT, _CLIENT_KEY
    _CLIENT = None
    _CLIENT_KEY = None
