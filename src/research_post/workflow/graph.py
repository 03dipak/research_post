from __future__ import annotations

from functools import partial
from typing import Any
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from research_post.guardrails.experience import experience_guardrail_node
from research_post.guardrails.input import input_guardrail_node
from research_post.guardrails.output import output_guardrail_node
from research_post.memory.store import MemoryStore, SqliteMemoryStore
from research_post.observability.tracing import traced_node
from research_post.services.approval import apply_approval_decision
from research_post.services.publishing import FakePublisher, Publisher, publish_approved_text
from research_post.workflow.evidence import approval_evidence
from research_post.workflow.nodes.angle_choice import angle_choice_node
from research_post.workflow.nodes.memory import (
    load_memory_node,
    save_memory_node,
)
from research_post.workflow.nodes.outline import generate_outline
from research_post.workflow.nodes.research import build_research_wrapper
from research_post.workflow.nodes.reviewer import review_draft
from research_post.workflow.nodes.writer import write_draft
from research_post.workflow.state import (
    ALLOWED_SUPERVISOR_ROUTES,
    WorkflowState,
    mark_publish_pending,
)


def _failed_result(state: WorkflowState, error: str) -> dict[str, Any]:
    publish = state.get("publish")
    publish_update = publish
    if isinstance(publish, dict) and publish.get("status") == "pending":
        publish_update = {**publish, "status": "failed", "error": error}
    return {
        "status": "failed",
        "error": error,
        "next_action": "end",
        "publish": publish_update,
    }


async def writer_node(state: WorkflowState, config: RunnableConfig | None = None, *, llm: BaseChatModel) -> dict[str, Any]:
    if state.get("status") == "failed":
        return {"next_action": "end"}
    return await write_draft(state, llm=llm, config=config)


def supervisor_node(state: WorkflowState) -> dict[str, Any]:
    if state.get("status") == "failed":
        return {"next_action": "end"}
    if state.get("error"):
        return _failed_result(state, str(state["error"]))
    publish = state.get("publish")
    if isinstance(publish, dict) and publish.get("status") == "pending":
        return {
            "status": "failed",
            "error": "publish outcome unknown (timeout/unclear). Ask user to check LinkedIn; do not retry.",
            "next_action": "pending_unknown",
        }
    if state.get("next_action") == "publish":
        return {
            "status": "failed",
            "error": "invalid publish request: publish can only follow explicit approval",
            "next_action": "invalid_publish",
        }
    research = state.get("research")
    needs_research = bool(state.get("request_research")) or (
        state.get("research_config") is not None and research is None
    )
    if needs_research:
        route = "research"
    elif state.get("verified_sources") is None or state.get("accepted_outline") is None:
        route = "outline"
    elif state.get("revision_instructions") or not state.get("draft_written"):
        route = "writer"
    else:
        review = state.get("review")
        review_passed = isinstance(review, dict) and review.get("passed") is True
        route = "done" if review_passed else "reviewer"
    if route not in ALLOWED_SUPERVISOR_ROUTES:
        return {"status": "failed", "error": f"invalid supervisor route: {route!r}", "next_action": "invalid_route"}
    if route == "research":
        return {"status": "running", "error": None, "next_action": "research"}
    if route == "outline":
        return {"status": "running", "error": None, "next_action": "outline"}
    if route == "writer":
        return {"status": "running", "error": None, "next_action": "writer"}
    if route == "reviewer":
        return {"status": "running", "error": None, "next_action": "reviewer"}
    return {"status": "running", "error": None, "next_action": "done"}


def _save_rejection_feedback(state: WorkflowState, *, store: MemoryStore, feedback: str) -> None:
    from research_post.memory.store import save_feedback

    try:
        save_feedback(store, state["user_id"], topic=state.get("topic", ""), feedback=feedback, published=False)
    except Exception:  # noqa: BLE001,S110
        pass


def approval_node(state: WorkflowState, *, store: MemoryStore) -> dict[str, Any] | Command:
    if state.get("status") == "failed":
        return {"next_action": "end"}
    guardrail = state.get("output_guardrail")
    guardrail_passed = bool(guardrail and guardrail.get("passed") is True)
    guardrail_checked = bool(guardrail and guardrail.get("checked") is True)
    guardrail_failed = guardrail is not None and not guardrail_passed
    decision_from_state = state.get("approval", {}).get("decision")
    unchecked_edit = bool(state.get("edit_recheck_pending")) or not guardrail_checked

    if guardrail_failed and decision_from_state == "guardrail_failed":
        approval = state.get("approval", {})
        feedback = approval.get("feedback") or "output guardrail failed"
        next_count = state["retry_count"] + 1
        if next_count > state["max_retries"]:
            return {
                "approval": {**state.get("approval", {}), "approved_text": None},
                "retry_count": next_count,
                "status": "failed",
                "error": "retry budget exhausted",
                "next_action": "end",
            }
        return {
            "approval": {**state.get("approval", {}), "approved_text": None},
            "revision_instructions": feedback,
            "retry_count": next_count,
            "status": "running",
            "error": None,
            "next_action": "supervisor",
        }

    if guardrail_failed or unchecked_edit:
        payload: dict[str, Any] = {
            "type": "approval_required",
            "draft": state.get("draft", ""),
            "issues": guardrail.get("issues", []) if guardrail else [],
            "can_approve": False,
            "message": "Edit required: output guardrail failed. Approve blocked until a check passes.",
            **approval_evidence(state),
        }
        if unchecked_edit:
            payload["message"] = (
                "Could not check edited draft. Approve blocked until a check passes. "
                "Request a re-check, edit, or reject."
            )
            payload["can_recheck"] = bool(state.get("edit_recheck_pending"))
        rejected_edit = (state.get("approval") or {}).get("edited_draft")
        if decision_from_state == "edit" and rejected_edit:
            payload["rejected_edit"] = rejected_edit
        decision = interrupt(payload)
    else:
        warning = (state.get("memory_context") or {}).get("warning")
        msg = "Approve, edit, or reject the draft"
        if warning:
            msg = f"{msg}. Warning: {warning}"
        decision = interrupt(
            {
                "type": "approval_required",
                "draft": state.get("draft", ""),
                "issues": [],
                "can_approve": True,
                "message": msg,
                **approval_evidence(state),
            }
        )

    kind = decision.get("decision")
    if kind in {"reject", "rejected"}:
        feedback = decision.get("feedback") or "rejected by human"
        _save_rejection_feedback(state, store=store, feedback=feedback)
        next_count = state["retry_count"] + 1
        if next_count > state["max_retries"]:
            return {
                "approval": {
                    "decision": "rejected",
                    "feedback": feedback,
                    "edited_draft": None,
                    "approved_text": None,
                },
                "retry_count": next_count,
                "status": "failed",
                "error": "retry budget exhausted",
                "next_action": "end",
            }
        return {
            "approval": {
                "decision": "rejected",
                "feedback": feedback,
                "edited_draft": None,
                "approved_text": None,
            },
            "revision_instructions": feedback,
            "retry_count": next_count,
            "status": "running",
            "error": None,
            "next_action": "supervisor",
        }

    if kind == "approved":
        if guardrail_failed or unchecked_edit:
            message = "cannot approve: output guardrail did not pass or is unchecked"
            if unchecked_edit:
                message = (
                    "cannot approve: could not check edited draft; "
                    "request a re-check, edit, or reject"
                )
            return Command(
                update={
                    "status": "awaiting_approval",
                    "error": message,
                    "next_action": "approval",
                    "approval": {
                        **state.get("approval", {}),
                        "decision": decision_from_state or "pending",
                        "feedback": message,
                        "approved_text": None,
                    },
                },
                goto="approval",
            )
        return apply_approval_decision(draft=state.get("draft", ""), decision=decision)

    if kind == "recheck":
        if not state.get("edit_recheck_pending"):
            return Command(
                update={
                    "status": "awaiting_approval",
                    "error": "no unchecked edit to re-check",
                    "next_action": "approval",
                    "approval": {
                        **state.get("approval", {}),
                        "approved_text": None,
                    },
                },
                goto="approval",
            )
        return {
            "status": "running",
            "error": None,
            "next_action": "output_guardrail",
        }

    if kind == "edit":
        edited_draft = decision.get("edited_draft")
        previous = state.get("draft", "")
        if not isinstance(edited_draft, str) or not edited_draft.strip():
            return {
                "draft": edited_draft if isinstance(edited_draft, str) else "",
                "draft_before_edit": previous,
                "rejected_edit": None,
                "edit_recheck_pending": False,
                "status": "running",
                "error": None,
                "next_action": "output_guardrail",
                "approval": {
                    **state.get("approval", {}),
                    "decision": "edit",
                    "feedback": "edited_draft is required for edit",
                    "edited_draft": edited_draft,
                    "approved_text": None,
                },
            }
        result = dict(apply_approval_decision(draft=previous, decision=decision))
        result["draft_before_edit"] = previous
        result["rejected_edit"] = None
        result["edit_recheck_pending"] = False
        return result

    return {
        "status": "failed",
        "error": f"unknown or invalid approval decision: {kind!r}",
        "next_action": "end",
    }


def pending_unknown_node(state: WorkflowState) -> dict[str, Any]:
    publish = state.get("publish", {})
    return {
        "status": "failed",
        "error": "publish outcome unknown (timeout/unclear). Ask user to check LinkedIn; do not retry.",
        "next_action": "end",
        "publish": {
            **publish,
            "status": "unknown",
            "error": "publish outcome unknown (timeout/unclear). Ask user to check LinkedIn; do not retry.",
        },
    }


def invalid_publish_node(state: WorkflowState) -> dict[str, Any]:
    return {
        "status": "failed",
        "error": "invalid publish request: publish can only follow explicit approval",
        "next_action": "end",
    }


def mark_pending_node(
    state: WorkflowState, *, authorized_dispatch_ids: set[str]
) -> dict[str, Any]:
    if state.get("status") == "failed":
        return {"next_action": "end"}
    publish = state.get("publish", {})
    if publish.get("status") == "pending":
        return pending_unknown_node(state)
    attempt_id = uuid4().hex
    result = dict(mark_publish_pending(state, publish_attempt_id=attempt_id))
    pub = result.get("publish")
    if isinstance(pub, dict) and pub.get("status") == "pending":
        pub["error"] = "__dispatch__"
        authorized_dispatch_ids.add(attempt_id)
    return result


async def publish_node(
    state: WorkflowState, *, publisher: Publisher, authorized_dispatch_ids: set[str]
) -> dict[str, Any]:
    if state.get("status") == "failed":
        return {"next_action": "end"}
    publish = state.get("publish", {})
    if publish.get("status") == "pending":
        attempt_id = str(publish.get("publish_attempt_id") or "")
        if publish.get("error") != "__dispatch__" or attempt_id not in authorized_dispatch_ids:
            return pending_unknown_node(state)
    return await publish_approved_text(state, publisher=publisher)


def route_from_supervisor(state: WorkflowState) -> str:
    action = state.get("next_action")
    if action == "pending_unknown":
        return "pending_unknown"
    if action == "invalid_publish":
        return "invalid_publish"
    if action == "invalid_route":
        return "invalid_route"
    if state.get("status") == "failed" or action == "end":
        return "end"
    publish = state.get("publish")
    if isinstance(publish, dict) and publish.get("status") == "pending":
        return "pending_unknown"
    if action == "publish":
        return "invalid_publish"
    if action == "research":
        return "research"
    if action == "outline":
        return "verified_sources" if state.get("verified_sources") is None else "outline"
    if action == "writer":
        return "writer"
    if action == "reviewer":
        return "reviewer"
    if action == "done" or action == "output_guardrail":
        return "output_guardrail"
    return "invalid_route"


def route_after_load_memory(state: WorkflowState) -> str:
    if state.get("status") == "failed" or state.get("next_action") == "end":
        return "end"
    return "input_guardrail"


def route_after_input_guardrail(state: WorkflowState) -> str:
    if state.get("status") == "failed" or state.get("status") == "input_rejected":
        return "end"
    if state.get("next_action") == "end":
        return "end"
    return "supervisor"


def route_after_experience_guardrail(state: WorkflowState) -> str:
    if state.get("status") == "failed" or state.get("next_action") == "end":
        return "end"
    if state.get("next_action") == "angle_choice":
        return "angle_choice"
    return "supervisor"


def route_after_approval(state: WorkflowState) -> str:
    if state.get("status") == "failed" or state.get("next_action") == "end":
        return "end"
    action = state.get("next_action")
    if action == "publish":
        return "mark_pending"
    if action == "supervisor":
        return "supervisor"
    if action == "output_guardrail":
        return "output_guardrail"
    if action == "approval":
        return "approval"
    return "end"


def route_after_output_guardrail(state: WorkflowState) -> str:
    if state.get("status") == "failed" or state.get("next_action") == "end":
        return "end"
    if state.get("next_action") == "supervisor":
        return "supervisor"
    return "approval"


def route_after_mark_pending(state: WorkflowState) -> str:
    publish = state.get("publish", {})
    if publish.get("status") == "pending" and state.get("next_action") == "publish":
        return "publish"
    if publish.get("status") == "unknown":
        return "save_memory"
    return "end"


def invalid_route_node(state: WorkflowState) -> dict[str, Any]:
    route = state.get("next_action")
    return {
        "status": "failed",
        "error": f"invalid supervisor route: {route!r}",
        "next_action": "end",
    }


def route_after_verified_sources(state: WorkflowState) -> str:
    if state.get("status") == "failed" or state.get("next_action") == "end":
        return "end"
    return "outline"


def route_after_angle_choice(state: WorkflowState) -> str:
    if state.get("status") == "failed" or state.get("next_action") == "end":
        return "end"
    if state.get("next_action") == "supervisor":
        return "supervisor"
    return "experience_guardrail"


def route_after_reviewer(state: WorkflowState) -> str:
    if state.get("status") == "failed" or state.get("next_action") == "end":
        return "end"
    return "supervisor"


def verified_sources_node(state: WorkflowState) -> dict[str, Any] | Command:
    if state.get("status") == "failed":
        return {"next_action": "end"}
    if state.get("verified_sources") is not None:
        return {"status": "running", "error": None, "next_action": "supervisor"}
    research = state.get("research") or {}
    sources = research.get("sources") or []
    if sources:
        return {
            "verified_sources": True,
            "no_factual_claims": False,
            "status": "running",
            "error": None,
            "next_action": "supervisor",
        }
    decision = interrupt(
        {
            "type": "research_no_sources",
            "message": "No verified sources. Choose fail or continue with no factual claims.",
            "warnings": research.get("warnings", []),
        }
    )
    choice = (decision or {}).get("choice")
    if choice == "fail":
        return {"status": "failed", "error": "no verified sources", "next_action": "end", "verified_sources": False}
    if choice == "continue":
        warnings = research.get("warnings")
        existing = list(warnings) if isinstance(warnings, list) else []
        merged = [*existing]
        if "NO VERIFIED SOURCES warning shown at approval" not in merged:
            merged.append("NO VERIFIED SOURCES warning shown at approval")
        return {
            "status": "running",
            "error": None,
            "next_action": "supervisor",
            "verified_sources": False,
            "no_factual_claims": True,
            "research": {
                **research,
                "status": "no_sources",
                "warnings": merged,
            },
        }
    return {"status": "failed", "error": "invalid no-sources choice", "next_action": "end"}


# Backward-compatible name for existing imports.
research_choice_node = verified_sources_node


def route_after_research(state: WorkflowState) -> str:
    return "supervisor"


def build_workflow_graph(
    *,
    checkpointer: AsyncSqliteSaver,
    llm: BaseChatModel,
    publisher: Publisher | None = None,
    memory_store: MemoryStore | None = None,
    interrupt_before: list[str] | None = None,
    research_handlers: dict[str, Any] | None = None,
    research_llm: Any = None,
    outline_llm: BaseChatModel | None = None,
    reviewer_llm: BaseChatModel | None = None,
    guardrail_llm: BaseChatModel | None = None,
):
    pub = publisher or FakePublisher()
    store = memory_store or SqliteMemoryStore("memory.db")
    if outline_llm is None or reviewer_llm is None:
        raise ValueError("outline_llm and reviewer_llm are required; the single workflow never skips outline or review")
    if guardrail_llm is None:
        raise ValueError("guardrail_llm is required; guardrails never default to passed")
    authorized_dispatch_ids: set[str] = set()
    builder = StateGraph(WorkflowState)
    builder.add_node("load_memory", traced_node("node.load_memory", partial(load_memory_node, store=store)))
    builder.add_node("input_guardrail", traced_node("node.input_guardrail", partial(input_guardrail_node, llm=guardrail_llm)))
    builder.add_node("supervisor", traced_node("node.supervisor", supervisor_node))
    builder.add_node("research", traced_node("node.research", build_research_wrapper(handlers=research_handlers, llm=research_llm)))
    builder.add_node("verified_sources", traced_node("node.verified_sources", verified_sources_node))
    builder.add_node("outline", traced_node("node.outline", partial(generate_outline, llm=outline_llm)))
    builder.add_node("angle_choice", traced_node("node.angle_choice", angle_choice_node))
    builder.add_node("experience_guardrail", traced_node("node.experience_guardrail", partial(experience_guardrail_node, llm=guardrail_llm)))
    builder.add_node("writer", traced_node("node.writer", partial(writer_node, llm=llm)))
    builder.add_node("reviewer", traced_node("node.reviewer", partial(review_draft, llm=reviewer_llm)))
    builder.add_node("output_guardrail", traced_node("node.output_guardrail", partial(output_guardrail_node, llm=guardrail_llm)))
    builder.add_node("approval", traced_node("node.approval", partial(approval_node, store=store)))
    builder.add_node("mark_pending", traced_node("node.mark_pending", partial(mark_pending_node, authorized_dispatch_ids=authorized_dispatch_ids)))
    builder.add_node("publish", traced_node("node.publish", partial(publish_node, publisher=pub, authorized_dispatch_ids=authorized_dispatch_ids)))
    builder.add_node("pending_unknown", traced_node("node.pending_unknown", pending_unknown_node))
    builder.add_node("invalid_publish", traced_node("node.invalid_publish", invalid_publish_node))
    builder.add_node("invalid_route", traced_node("node.invalid_route", invalid_route_node))
    builder.add_node("save_memory", traced_node("node.save_memory", partial(save_memory_node, store=store)))
    builder.add_edge(START, "load_memory")
    builder.add_conditional_edges("load_memory", route_after_load_memory, {"input_guardrail": "input_guardrail", "end": END})
    builder.add_conditional_edges("input_guardrail", route_after_input_guardrail, {"supervisor": "supervisor", "end": END})
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "research": "research",
            "verified_sources": "verified_sources",
            "outline": "outline",
            "writer": "writer",
            "reviewer": "reviewer",
            "output_guardrail": "output_guardrail",
            "pending_unknown": "pending_unknown",
            "invalid_publish": "invalid_publish",
            "invalid_route": "invalid_route",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "research",
        route_after_research,
        {"verified_sources": "verified_sources", "supervisor": "supervisor"},
    )
    builder.add_conditional_edges(
        "verified_sources",
        route_after_verified_sources,
        {"outline": "outline", "supervisor": "supervisor", "end": END},
    )
    builder.add_edge("outline", "angle_choice")
    builder.add_conditional_edges("angle_choice", route_after_angle_choice, {"experience_guardrail": "experience_guardrail", "supervisor": "supervisor", "end": END})
    builder.add_conditional_edges("experience_guardrail", route_after_experience_guardrail, {"supervisor": "supervisor", "angle_choice": "angle_choice", "end": END})
    builder.add_edge("writer", "supervisor")
    builder.add_conditional_edges("reviewer", route_after_reviewer, {"supervisor": "supervisor", "end": END})
    builder.add_conditional_edges(
        "output_guardrail",
        route_after_output_guardrail,
        {"approval": "approval", "supervisor": "supervisor", "end": END},
    )
    builder.add_conditional_edges(
        "approval",
        route_after_approval,
        {
            "mark_pending": "mark_pending",
            "supervisor": "supervisor",
            "output_guardrail": "output_guardrail",
            "approval": "approval",
            "end": END,
        },
    )
    builder.add_conditional_edges("mark_pending", route_after_mark_pending, {"publish": "publish", "save_memory": "save_memory", "end": END})
    builder.add_edge("publish", "save_memory")
    builder.add_edge("pending_unknown", "save_memory")
    builder.add_edge("invalid_publish", END)
    builder.add_edge("invalid_route", END)
    builder.add_edge("save_memory", END)
    return builder.compile(checkpointer=checkpointer, interrupt_before=interrupt_before)
