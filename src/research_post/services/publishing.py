from __future__ import annotations

from typing import Any, Protocol

from research_post.workflow.state import WorkflowState


class Publisher(Protocol):
    async def publish(self, *, text: str, user_id: str) -> str: ...


class FakePublisher:
    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    async def publish(self, *, text: str, user_id: str) -> str:
        self.calls.append({"text": text, "user_id": user_id})
        return f"fake-post-{len(self.calls)}"


async def publish_approved_text(state: WorkflowState, *, publisher: Publisher) -> dict[str, Any]:
    approved_text = state["approval"].get("approved_text")
    if state["approval"].get("decision") != "approved" or not approved_text:
        return {
            "status": "failed",
            "error": "publish requires an approved_text",
            "next_action": "end",
            "publish": {**state["publish"], "status": "failed", "error": "missing approved_text"},
        }
    if state["publish"]["status"] != "pending":
        return {
            "status": "failed",
            "error": "publish requires pending state",
            "next_action": "end",
            "publish": {**state["publish"], "status": "failed", "error": "not pending"},
        }
    post_id = await publisher.publish(text=approved_text, user_id=state["user_id"])
    return {
        "publish": {**state["publish"], "status": "published", "post_id": post_id, "error": None},
        "status": "completed",
        "error": None,
        "next_action": "end",
    }
