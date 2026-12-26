from __future__ import annotations

from typing import Any, Protocol

from research_post.workflow.state import WorkflowState


class PublishRejectedError(RuntimeError):
    pass


class PublishUnknownError(RuntimeError):
    pass


class Publisher(Protocol):
    async def publish(self, *, text: str, user_id: str) -> str: ...


class FakePublisher:
    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    async def publish(self, *, text: str, user_id: str) -> str:
        self.calls.append({"text": text, "user_id": user_id})
        return f"fake-post-{len(self.calls)}"


UNKNOWN_PUBLISH_MESSAGE = (
    "publish outcome unknown (timeout/unclear). Ask user to check LinkedIn; do not retry."
)


def _is_known_rejection(exc: Exception) -> bool:
    if isinstance(exc, PublishRejectedError):
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "status", None)
    if status in {400, 401, 403, 404, 422}:
        return True
    return isinstance(exc, (ValueError, PermissionError))


async def publish_approved_text(state: WorkflowState, *, publisher: Publisher) -> dict[str, Any]:
    approved_text = state["approval"].get("approved_text")
    if state["approval"].get("decision") != "approved" or not approved_text:
        return {
            "status": "failed",
            "error": "publish requires an approved_text",
            "next_action": "end",
            "publish": {**state["publish"], "status": "failed", "error": "missing approved_text"},
        }
    publish = state["publish"]
    if publish["status"] == "pending":
        if publish.get("error") != "__dispatch__":
            return {
                "status": "failed",
                "error": UNKNOWN_PUBLISH_MESSAGE,
                "next_action": "end",
                "publish": {**publish, "status": "unknown", "error": UNKNOWN_PUBLISH_MESSAGE},
            }
    elif publish["status"] != "not_started":
        return {
            "status": "failed",
            "error": "publish requires pending state",
            "next_action": "end",
            "publish": {**publish, "status": "failed", "error": "not pending"},
        }
    try:
        post_id = await publisher.publish(text=approved_text, user_id=state["user_id"])
    except Exception as exc:  # noqa: BLE001
        if _is_known_rejection(exc):
            return {
                "status": "failed",
                "error": f"publish rejected: {exc.__class__.__name__}",
                "next_action": "end",
                "publish": {
                    **state["publish"],
                    "status": "failed",
                    "error": f"publish rejected: {exc.__class__.__name__}",
                },
            }
        return {
            "status": "failed",
            "error": UNKNOWN_PUBLISH_MESSAGE,
            "next_action": "end",
            "publish": {**state["publish"], "status": "unknown", "error": UNKNOWN_PUBLISH_MESSAGE},
        }
    return {
        "publish": {**state["publish"], "status": "published", "post_id": post_id, "error": None},
        "status": "completed",
        "error": None,
        "next_action": "end",
    }
