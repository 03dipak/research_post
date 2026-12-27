from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from research_post.workflow.state import WorkflowState


def angle_choice_node(state: WorkflowState) -> dict[str, Any]:
    if state.get("status") == "failed":
        return {"next_action": "end"}
    angles = state.get("angles") or []
    if not angles:
        return {"status": "failed", "error": "no angles available for selection", "next_action": "end"}

    payload: dict[str, Any] = {
        "type": "angle_choice",
        "angles": angles,
        "message": "Choose an angle by index, or reject all with feedback.",
    }
    issues: list[str] = []
    for _ in range(2):
        decision = interrupt(payload)
        kind = decision.get("decision") if isinstance(decision, dict) else None
        if kind == "accept":
            index = decision.get("angle_index")
            if isinstance(index, int) and 0 <= index < len(angles):
                selected = angles[index]
                return {
                    "accepted_outline": {
                        "title": selected["title"],
                        "source_urls": list(selected["source_urls"]),
                        "rationale": selected["rationale"],
                        "no_factual_claims": bool(state.get("no_factual_claims")),
                    },
                    "angle_feedback": None,
                    "status": "running",
                    "error": None,
                    "next_action": "supervisor",
                }
            issues = [f"invalid angle_index: {index!r}"]
        elif kind == "reject_all":
            feedback = (decision.get("feedback") or "").strip() if isinstance(decision, dict) else ""
            if not feedback:
                issues = ["feedback is required when rejecting all angles"]
            else:
                next_count = int(state.get("angle_reject_count", 0)) + 1
                limit = int(state.get("max_angle_rejections", 2))
                if next_count > limit:
                    return {
                        "angle_reject_count": next_count,
                        "angle_feedback": feedback,
                        "status": "failed",
                        "error": "all angles rejected; 2 new tries exhausted",
                        "next_action": "end",
                    }
                return {
                    "angle_reject_count": next_count,
                    "angle_feedback": feedback,
                    "accepted_outline": None,
                    "angles": [],
                    "status": "running",
                    "error": None,
                    "next_action": "supervisor",
                }
        else:
            issues = [f"invalid angle decision: {kind!r}"]
        payload = {**payload, "issues": issues, "message": "Invalid angle choice. Choose accept with angle_index, or reject_all with feedback."}

    return {
        "status": "failed",
        "error": f"invalid angle choice: {'; '.join(issues)}",
        "next_action": "end",
    }
