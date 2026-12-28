from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from langchain_core.runnables import RunnableConfig
from langfuse import Langfuse, propagate_attributes
from langgraph.errors import GraphInterrupt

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
    return bool(cfg.langfuse_enabled and cfg.langfuse_public_key and cfg.langfuse_secret_key)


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


def _safe_node_metadata(state: dict[str, Any], result: dict[str, Any] | None = None) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    publish = state.get("publish") or {}
    approval = state.get("approval") or {}
    result = result or {}
    research = result.get("research") or state.get("research") or {}
    meta["status"] = result.get("status") or state.get("status")
    next_action = result.get("next_action", state.get("next_action"))
    if next_action is not None:
        meta["next_action"] = next_action
    if isinstance(publish, dict) and publish.get("status"):
        meta["publish_status"] = publish.get("status")
    if isinstance(approval, dict) and approval.get("decision"):
        meta["approval_decision"] = approval.get("decision")
    if isinstance(research, dict):
        if research.get("status") is not None:
            meta["research_status"] = research.get("status")
        if isinstance(research.get("sources"), list):
            meta["source_count"] = len(research["sources"])
        if isinstance(research.get("failed_sources"), list):
            meta["failed_source_count"] = len(research["failed_sources"])
    if state.get("retry_count") is not None:
        meta["retry_count"] = state.get("retry_count")
    return {k: v for k, v in meta.items() if v is not None}


@contextmanager
def observe_root_run(
    *,
    name: str = "workflow.run",
    settings: Settings | None = None,
    user_id: str | None = None,
    session_id: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[None]:
    """Root span for a run/resume invocation; never breaks workflow."""
    with observe_span(name, settings=settings, metadata=metadata, user_id=user_id, session_id=session_id):
        yield


def traced_node(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap a LangGraph node to emit a safe span. No prompts/drafts/memory recorded."""

    def _update(span: Any, state: dict[str, Any], result: Any = None, *, interrupted: bool = False, error: Exception | None = None) -> None:
        meta = _safe_node_metadata(state if isinstance(state, dict) else {}, result if isinstance(result, dict) else {})
        if interrupted:
            meta["status"] = "paused"
        payload: dict[str, Any] = {"metadata": meta}
        if error is not None:
            payload["level"] = "ERROR"
            payload["status_message"] = type(error).__name__
        try:
            span.update(**payload)
        except Exception:
            logger.debug("langfuse node span update failed", exc_info=True)

    params = inspect.signature(fn).parameters
    takes_config = "config" in params

    if asyncio.iscoroutinefunction(fn):
        if takes_config:
            async def _awrapped_with_config(state: dict[str, Any], config: RunnableConfig) -> Any:
                with observe_span(name, metadata={"node": name}) as span:
                    try:
                        result = await fn(state, config)
                    except GraphInterrupt:
                        _update(span, state, interrupted=True)
                        raise
                    except Exception as exc:
                        _update(span, state, error=exc)
                        raise
                    _update(span, state, result if isinstance(result, dict) else None)
                    return result
            awrapped: Callable[..., Any] = _awrapped_with_config
        else:
            async def _awrapped_no_config(state: dict[str, Any]) -> Any:
                with observe_span(name, metadata={"node": name}) as span:
                    try:
                        result = await fn(state)
                    except GraphInterrupt:
                        _update(span, state, interrupted=True)
                        raise
                    except Exception as exc:
                        _update(span, state, error=exc)
                        raise
                    _update(span, state, result if isinstance(result, dict) else None)
                    return result
            awrapped = _awrapped_no_config
        awrapped.__name__ = getattr(fn, "__name__", name)
        return awrapped

    if takes_config:
        def _wrapped_with_config(state: dict[str, Any], config: RunnableConfig) -> Any:
            with observe_span(name, metadata={"node": name}) as span:
                try:
                    result = fn(state, config)
                except GraphInterrupt:
                    _update(span, state, interrupted=True)
                    raise
                except Exception as exc:
                    _update(span, state, error=exc)
                    raise
                _update(span, state, result if isinstance(result, dict) else None)
                return result
        wrapped: Callable[..., Any] = _wrapped_with_config
    else:
        def _wrapped_no_config(state: dict[str, Any]) -> Any:
            with observe_span(name, metadata={"node": name}) as span:
                try:
                    result = fn(state)
                except GraphInterrupt:
                    _update(span, state, interrupted=True)
                    raise
                except Exception as exc:
                    _update(span, state, error=exc)
                    raise
                _update(span, state, result if isinstance(result, dict) else None)
                return result
        wrapped = _wrapped_no_config
    wrapped.__name__ = getattr(fn, "__name__", name)
    return wrapped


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

    def _update_safe(**kwargs: Any) -> None:
        try:
            span.update(**kwargs)
        except Exception:
            logger.debug("langfuse span update failed", exc_info=True)

    attr_cm = None
    if resolved_user or resolved_session:
        try:
            attr_cm = propagate_attributes(user_id=resolved_user, session_id=resolved_session)
            attr_cm.__enter__()
        except Exception:
            attr_cm = None
            logger.debug("langfuse propagate_attributes failed", exc_info=True)

    def _close_safe() -> None:
        if attr_cm is not None:
            try:
                attr_cm.__exit__(None, None, None)
            except Exception:
                logger.debug("langfuse propagate_attributes exit failed", exc_info=True)
        try:
            cm.__exit__(None, None, None)
        except Exception:
            logger.debug("langfuse span exit failed", exc_info=True)

    try:
        yield span
    except GraphInterrupt:
        _update_safe(metadata={**safe_meta, "status": "paused"})
        raise
    except BaseException as exc:
        if isinstance(exc, Exception):
            _update_safe(level="ERROR", status_message=type(exc).__name__, metadata={"error_type": type(exc).__name__})
        raise
    finally:
        _close_safe()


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
