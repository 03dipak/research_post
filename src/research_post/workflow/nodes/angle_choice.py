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

    issues: list[str] = []
    if state.get("angle_feedback"):
        issues.append(str(state["angle_feedback"]))
    payload: dict[str, Any] = {
        "type": "angle_choice",
        "angles": angles,
        "message": (
            "Choose an angle by index, or reject all with feedback. "
            "Optionally include one line of your own experience to use in the post."
        ),
    }
    if issues:
        payload["issues"] = issues
        payload["message"] = (
            "Experience line was rejected. Pick an angle again, optionally with a different "
            "single-line experience or no experience."
        )
    for _ in range(2):
        decision = interrupt(payload)
        kind = decision.get("decision") if isinstance(decision, dict) else None
        if kind == "accept":
            index = decision.get("angle_index")
            raw_experience = decision.get("experience", decision.get("user_experience"))
            experience: str | None = None
            experience_error: str | None = None
            if raw_experience is not None:
                if not isinstance(raw_experience, str):
                    experience_error = "experience must be a single line of text"
                elif "\n" in raw_experience or "\r" in raw_experience:
                    experience_error = "experience must be a single line"
                else:
                    experience = raw_experience.strip() or None
            if isinstance(index, int) and 0 <= index < len(angles) and not experience_error:
                selected = angles[index]
                return {
                    "accepted_outline": {
                        "title": selected["title"],
                        "source_urls": list(selected["source_urls"]),
                        "rationale": selected["rationale"],
                        "no_factual_claims": bool(state.get("no_factual_claims")),
                    },
                    "user_experience": experience,
                    "angle_feedback": None,
                    "status": "running",
                    "error": None,
                    "next_action": "experience_guardrail",
                }
            if experience_error:
                issues = [experience_error]
            else:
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
                    "user_experience": None,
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
