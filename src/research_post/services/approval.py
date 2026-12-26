from typing import Literal, TypedDict

from research_post.workflow.state import ApprovalState


class ApprovalDecisionPayload(TypedDict, total=False):
    decision: Literal["approved", "edit", "rejected"]
    feedback: str | None
    edited_draft: str | None


def apply_approval_decision(*, draft: str, decision: ApprovalDecisionPayload) -> dict[str, object]:
    kind = decision["decision"]
    feedback = decision.get("feedback")
    edited_draft = decision.get("edited_draft")

    if kind == "approved":
        approval: ApprovalState = {
            "decision": "approved",
            "feedback": feedback,
            "edited_draft": None,
            "approved_text": draft,
        }
        return {"approval": approval, "status": "running", "next_action": "publish"}

    if kind == "edit":
        if not edited_draft or not edited_draft.strip():
            raise ValueError("edited_draft is required for edit")
        approval = {
            "decision": "edit",
            "feedback": feedback,
            "edited_draft": edited_draft,
            "approved_text": None,
        }
        return {"approval": approval, "draft": edited_draft, "status": "running", "next_action": "output_guardrail"}

    approval = {
        "decision": "rejected",
        "feedback": feedback,
        "edited_draft": None,
        "approved_text": None,
    }
    return {
        "approval": approval,
        "revision_instructions": feedback or "rejected by human",
        "status": "running",
        "next_action": "supervisor",
    }
