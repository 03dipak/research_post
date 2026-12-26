from __future__ import annotations

from typing import Any

from research_post.memory.store import (
    MemoryStore,
    record_unconfirmed_publish,
    save_feedback,
    save_post_with_retry,
)
from research_post.memory.store import load_memory as load_memory_from_store
from research_post.workflow.state import WorkflowState

UNKNOWN_PUBLISH_REASON = (
    "publish outcome unknown (timeout/unclear). Ask user to check LinkedIn; do not retry."
)


def load_memory_node(state: WorkflowState, *, store: MemoryStore) -> dict[str, Any]:
    if not state.get("user_id") or not str(state.get("user_id")).strip():
        return {"status": "failed", "error": "empty user_id", "next_action": "end"}
    ctx = load_memory_from_store(store, state["user_id"])
    return {"memory_context": ctx}


def save_memory_node(state: WorkflowState, *, store: MemoryStore) -> dict[str, Any]:
    publish = state.get("publish", {})
    # unknown publish must be recorded even though status is failed
    if state.get("status") == "failed" and publish.get("status") not in {"published", "unknown"}:
        return {"next_action": "end"}

    user_id = state.get("user_id", "")
    if not user_id or not str(user_id).strip():
        return {"status": "failed", "error": "empty user_id", "next_action": "end"}

    approval = state.get("approval", {})

    if publish.get("status") == "published" and publish.get("post_id"):
        result = save_post_with_retry(
            store,
            user_id,
            post_id=str(publish["post_id"]),
            topic=state.get("topic", ""),
            text=str(approval.get("approved_text") or state.get("draft") or ""),
        )
        if not result["saved"]:
            err = f"save failed after publish: {result['error']}"
            return {
                "status": "failed",
                "error": err,
                "next_action": "end",
                "publish": {**publish, "status": "published", "error": err},
            }
        if approval.get("feedback"):
            try:
                save_feedback(
                    store,
                    user_id,
                    topic=state.get("topic", ""),
                    feedback=str(approval["feedback"]),
                    published=True,
                )
            except Exception:  # noqa: BLE001,S110
                pass
        return {"status": "completed", "error": None, "next_action": "end", "publish": publish}

    if publish.get("status") == "unknown":
        try:
            record_unconfirmed_publish(
                store,
                user_id,
                publish_attempt_id=str(publish.get("publish_attempt_id") or ""),
                topic=state.get("topic", ""),
                text=str(approval.get("approved_text") or state.get("draft") or ""),
                reason=str(publish.get("error") or UNKNOWN_PUBLISH_REASON),
            )
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "failed",
                "error": f"unconfirmed publish save failed: {exc}",
                "next_action": "end",
                "publish": publish,
            }
        return {"status": "failed", "error": state.get("error"), "next_action": "end", "publish": publish}

    if state.get("status") == "failed":
        return {"next_action": "end", "publish": publish}
    return {"status": "completed", "error": None, "next_action": "end", "publish": publish}
