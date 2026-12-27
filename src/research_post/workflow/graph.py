from __future__ import annotations

from functools import partial
from typing import Any
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from research_post.memory.store import MemoryStore, SqliteMemoryStore
from research_post.observability.tracing import traced_node
from research_post.services.approval import apply_approval_decision
from research_post.services.publishing import FakePublisher, Publisher, publish_approved_text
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


def supervisor_node(state: WorkflowState, *, p5: bool = False) -> dict[str, Any]:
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
    elif p5:
        if state.get("verified_sources") is None or state.get("accepted_outline") is None:
            route = "outline"
        elif state.get("revision_instructions") or not state.get("draft"):
            route = "writer"
        else:
            review = state.get("review")
            review_passed = isinstance(review, dict) and review.get("passed") is True
            if review_passed:
                route = "done"
            else:
                route = "reviewer"
    else:
        if state.get("revision_instructions") or not state.get("draft"):
            route = "writer"
        else:
            route = "done"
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


def output_guardrail_node(state: WorkflowState) -> dict[str, Any]:
    if state.get("status") == "failed":
        return {"next_action": "end"}
    issues: list[str] = []
    draft = (state.get("draft") or "").strip()
    if not draft:
        issues.append("draft is empty")
    passed = not issues
    result = {"passed": passed, "issues": issues, "checks": {"non_empty": bool(draft)}}
    if passed:
        return {
            "output_guardrail": result,
            "status": "awaiting_approval",
            "next_action": "approval",
            "error": None,
        }

    is_human_edit = state.get("approval", {}).get("decision") == "edit"
    if is_human_edit:
        previous = state.get("draft_before_edit") or ""
        rejected = state.get("draft") or ""
        return {
            "output_guardrail": result,
            "status": "awaiting_approval",
            "next_action": "approval",
            "error": None,
            "draft": previous,
            "approval": {
                **state.get("approval", {}),
                "decision": "edit",
                "feedback": "; ".join(issues),
                "edited_draft": rejected,
                "approved_text": None,
            },
        }
    return {
        "output_guardrail": result,
        "status": "awaiting_approval",
        "next_action": "approval",
        "error": None,
        "approval": {
            **state["approval"],
            "decision": "guardrail_failed",
            "feedback": "; ".join(issues),
            "approved_text": None,
        },
    }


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
    guardrail_failed = guardrail is not None and not guardrail["passed"]
    decision_from_state = state.get("approval", {}).get("decision")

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

    if guardrail_failed:
        assert guardrail is not None
        payload = {
            "type": "approval_required",
            "draft": state.get("draft", ""),
            "issues": guardrail.get("issues", []),
            "message": "Edit required: output guardrail failed",
        }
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
                "message": msg,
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
        if guardrail_failed:
            return Command(
                update={
                    "status": "awaiting_approval",
                    "error": "cannot approve a draft that failed output guardrail; edit or reject",
                    "next_action": "approval",
                    "approval": {
                        **state.get("approval", {}),
                        "decision": "edit",
                        "feedback": "cannot approve a draft that failed output guardrail; edit or reject",
                        "approved_text": None,
                    },
                },
                goto="approval",
            )
        return apply_approval_decision(draft=state.get("draft", ""), decision=decision)

    if kind == "edit":
        edited_draft = decision.get("edited_draft")
        previous = state.get("draft", "")
        if not isinstance(edited_draft, str) or not edited_draft.strip():
            return {
                "draft": edited_draft if isinstance(edited_draft, str) else "",
                "draft_before_edit": previous,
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


def route_from_supervisor(state: WorkflowState, *, p5: bool = False) -> str:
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
    if p5:
        return "invalid_route"
    return "end"


def route_after_load_memory(state: WorkflowState) -> str:
    if state.get("status") == "failed" or state.get("next_action") == "end":
        return "end"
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
    return "supervisor"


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


def route_after_research(state: WorkflowState, *, p5: bool = False) -> str:
    research = state.get("research") or {}
    if p5:
        return "supervisor"
    if research.get("status") == "no_sources" and state.get("verified_sources") is None:
        return "verified_sources"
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
):
    pub = publisher or FakePublisher()
    store = memory_store or SqliteMemoryStore("memory.db")
    authorized_dispatch_ids: set[str] = set()
    p5 = outline_llm is not None and reviewer_llm is not None
    builder = StateGraph(WorkflowState)
    builder.add_node("load_memory", traced_node("node.load_memory", partial(load_memory_node, store=store)))
    builder.add_node("supervisor", traced_node("node.supervisor", partial(supervisor_node, p5=p5)))
    builder.add_node("research", traced_node("node.research", build_research_wrapper(handlers=research_handlers, llm=research_llm)))
    builder.add_node("verified_sources", traced_node("node.verified_sources", verified_sources_node))
    builder.add_node("writer", traced_node("node.writer", partial(writer_node, llm=llm)))
    builder.add_node("output_guardrail", traced_node("node.output_guardrail", output_guardrail_node))
    builder.add_node("approval", traced_node("node.approval", partial(approval_node, store=store)))
    builder.add_node("mark_pending", traced_node("node.mark_pending", partial(mark_pending_node, authorized_dispatch_ids=authorized_dispatch_ids)))
    builder.add_node("publish", traced_node("node.publish", partial(publish_node, publisher=pub, authorized_dispatch_ids=authorized_dispatch_ids)))
    builder.add_node("pending_unknown", traced_node("node.pending_unknown", pending_unknown_node))
    builder.add_node("invalid_publish", traced_node("node.invalid_publish", invalid_publish_node))
    builder.add_node("invalid_route", traced_node("node.invalid_route", invalid_route_node))
    builder.add_node("save_memory", traced_node("node.save_memory", partial(save_memory_node, store=store)))
    builder.add_edge(START, "load_memory")
    builder.add_conditional_edges("load_memory", route_after_load_memory, {"supervisor": "supervisor", "end": END})
    builder.add_conditional_edges(
        "supervisor",
        partial(route_from_supervisor, p5=p5),
        {
            "research": "research",
            "verified_sources": "verified_sources",
            "outline": "outline" if p5 else "verified_sources",
            "writer": "writer",
            "reviewer": "reviewer" if p5 else "invalid_route",
            "output_guardrail": "output_guardrail",
            "pending_unknown": "pending_unknown",
            "invalid_publish": "invalid_publish",
            "invalid_route": "invalid_route",
            "end": END,
        },
    )
    builder.add_conditional_edges(
        "research",
        partial(route_after_research, p5=p5),
        {"verified_sources": "verified_sources", "supervisor": "supervisor"},
    )
    builder.add_conditional_edges(
        "verified_sources",
        route_after_verified_sources,
        {"outline": "outline" if p5 else "supervisor", "supervisor": "supervisor", "end": END},
    )
    if p5:
        assert outline_llm is not None and reviewer_llm is not None
        builder.add_node("outline", traced_node("node.outline", partial(generate_outline, llm=outline_llm)))
        builder.add_node("angle_choice", traced_node("node.angle_choice", angle_choice_node))
        builder.add_node("reviewer", traced_node("node.reviewer", partial(review_draft, llm=reviewer_llm)))
        builder.add_edge("outline", "angle_choice")
        builder.add_conditional_edges("angle_choice", route_after_angle_choice, {"supervisor": "supervisor", "end": END})
        builder.add_edge("writer", "supervisor")
        builder.add_conditional_edges("reviewer", route_after_reviewer, {"supervisor": "supervisor", "end": END})
    else:
        builder.add_edge("writer", "output_guardrail")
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
