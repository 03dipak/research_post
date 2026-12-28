from __future__ import annotations

from typing import Any, Literal, TypedDict

MAX_RETRIES_DEFAULT = 3
MAX_ANGLE_REJECTIONS_DEFAULT = 2
ALLOWED_SUPERVISOR_ROUTES = frozenset({"research", "outline", "writer", "reviewer", "done"})

RunStatus = Literal[
    "running",
    "awaiting_approval",
    "completed",
    "input_rejected",
    "failed",
]
ApprovalDecision = Literal["pending", "approved", "edit", "rejected", "guardrail_failed"]
PostStatus = Literal["not_started", "pending", "published", "failed", "unknown"]
SupervisorRoute = Literal["research", "outline", "writer", "reviewer", "done"]
NextAction = Literal[
    "supervisor",
    "research",
    "verified_sources",
    "outline",
    "angle_choice",
    "writer",
    "reviewer",
    "output_guardrail",
    "approval",
    "publish",
    "pending_unknown",
    "invalid_publish",
    "invalid_route",
    "end",
]


class ResearchSource(TypedDict):
    title: str
    url: str
    snippet: str


class ResearchState(TypedDict):
    outline: str
    sources: list[ResearchSource]


class ReviewVerdict(TypedDict):
    passed: bool
    issues: list[str]
    summary: str


class GuardrailResult(TypedDict, total=False):
    passed: bool
    issues: list[str]
    checks: dict[str, bool]
    checked: bool
    checker_failed: bool
    context: dict[str, Any]
    attempts: int
    llm_called: bool
    mode: Literal["draft", "edit"]


class InputGuardrailResult(TypedDict, total=False):
    passed: bool
    reason: str
    issues: list[str]
    flags: list[str]
    attempts: int
    llm_called: bool


class ExperienceGuardrailResult(TypedDict, total=False):
    passed: bool
    reason: str
    skipped: bool
    issues: list[str]
    flags: list[str]
    can_skip: bool
    attempts: int
    llm_called: bool


class ApprovalState(TypedDict):
    decision: ApprovalDecision
    feedback: str | None
    edited_draft: str | None
    approved_text: str | None


class PublishState(TypedDict):
    status: PostStatus
    post_id: str | None
    publish_attempt_id: str | None
    error: str | None


class OutlineAngle(TypedDict):
    title: str
    source_urls: list[str]
    rationale: str


class AcceptedOutline(TypedDict):
    title: str
    source_urls: list[str]
    rationale: str
    no_factual_claims: bool


class WorkflowState(TypedDict):
    user_id: str
    topic: str
    pasted_links: list[str]
    memory_context: dict[str, object]
    input_guardrail: InputGuardrailResult | None
    research: dict[str, object] | None
    research_config: dict[str, object] | None
    request_research: bool
    verified_sources: bool | None
    no_factual_claims: bool
    angles: list[OutlineAngle]
    accepted_outline: AcceptedOutline | None
    user_experience: str | None
    experience_guardrail: ExperienceGuardrailResult | None
    angle_feedback: str | None
    angle_reject_count: int
    max_angle_rejections: int
    draft: str
    draft_written: bool
    draft_before_edit: str | None
    rejected_edit: str | None
    edit_recheck_pending: bool
    revision_instructions: str | None
    review: ReviewVerdict | None
    output_guardrail: GuardrailResult | None
    approval: ApprovalState
    publish: PublishState
    retry_count: int
    max_retries: int
    status: RunStatus
    error: str | None
    next_action: NextAction


def initial_workflow_state(
    *,
    user_id: str,
    topic: str,
    memory_context: dict[str, object] | None = None,
    max_retries: int = MAX_RETRIES_DEFAULT,
    max_angle_rejections: int = MAX_ANGLE_REJECTIONS_DEFAULT,
    research_config: dict[str, object] | None = None,
    pasted_links: list[str] | None = None,
) -> WorkflowState:
    cfg_links = (research_config or {}).get("pasted_links") if research_config else None
    links = pasted_links if pasted_links is not None else cfg_links
    return {
        "user_id": user_id,
        "topic": topic,
        "pasted_links": [str(link) for link in links] if isinstance(links, list) else [],
        "memory_context": memory_context or {},
        "input_guardrail": None,
        "research": None,
        "research_config": research_config,
        "request_research": False,
        "verified_sources": None,
        "no_factual_claims": False,
        "angles": [],
        "accepted_outline": None,
        "user_experience": None,
        "experience_guardrail": None,
        "angle_feedback": None,
        "angle_reject_count": 0,
        "max_angle_rejections": max_angle_rejections,
        "draft": "",
        "draft_written": False,
        "draft_before_edit": None,
        "rejected_edit": None,
        "edit_recheck_pending": False,
        "revision_instructions": None,
        "review": None,
        "output_guardrail": None,
        "approval": {
            "decision": "pending",
            "feedback": None,
            "edited_draft": None,
            "approved_text": None,
        },
        "publish": {
            "status": "not_started",
            "post_id": None,
            "publish_attempt_id": None,
            "error": None,
        },
        "retry_count": 0,
        "max_retries": max_retries,
        "status": "running",
        "error": None,
        "next_action": "supervisor",
    }


def can_retry(state: WorkflowState) -> bool:
    return state["retry_count"] < state["max_retries"]


def record_revision(state: WorkflowState, *, instructions: str) -> WorkflowState:
    """Count a revision attempt (not the first draft) and route back to Supervisor."""
    next_count = state["retry_count"] + 1
    if next_count > state["max_retries"]:
        return {
            **state,
            "retry_count": next_count,
            "status": "failed",
            "error": "retry budget exhausted",
            "next_action": "end",
        }
    return {
        **state,
        "retry_count": next_count,
        "revision_instructions": instructions,
        "status": "running",
        "error": None,
        "next_action": "supervisor",
    }


def mark_publish_pending(state: WorkflowState, *, publish_attempt_id: str) -> WorkflowState:
    """Set pending in a dedicated step so it is checkpointed before LinkedIn call."""
    approved_text = state["approval"].get("approved_text")
    draft = state.get("draft")
    guardrail = state.get("output_guardrail")
    if (
        state["approval"].get("decision") != "approved"
        or not approved_text
        or approved_text != draft
        or guardrail is None
        or not guardrail.get("passed")
    ):
        return {
            **state,
            "status": "failed",
            "error": "publish requires approved draft that passed output guardrail",
            "next_action": "end",
        }
    publish = state["publish"]
    if publish["status"] == "pending":
        return {
            **state,
            "status": "failed",
            "error": "publish already pending; outcome unknown, ask user to check LinkedIn",
            "publish": {**publish, "status": "unknown"},
            "next_action": "end",
        }
    return {
        **state,
        "publish": {
            **publish,
            "status": "pending",
            "publish_attempt_id": publish_attempt_id,
            "error": None,
        },
        "status": "running",
        "next_action": "publish",
    }
