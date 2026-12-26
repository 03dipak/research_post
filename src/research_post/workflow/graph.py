from __future__ import annotations

from functools import partial
from typing import Any
from uuid import uuid4

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from research_post.services.approval import apply_approval_decision
from research_post.services.publishing import FakePublisher, Publisher, publish_approved_text
from research_post.workflow.nodes.writer import write_draft
from research_post.workflow.state import WorkflowState, mark_publish_pending


def _failed_result(state: WorkflowState, error: str) -> dict[str, Any]:
    return {
        "status": "failed",
        "error": error,
        "next_action": "end",
        "publish": {**state["publish"], "status": "failed", "error": error}
        if state.get("publish", {}).get("status") == "pending"
        else state.get("publish"),
    }


async def writer_node(state: WorkflowState, *, llm: BaseChatModel) -> dict[str, Any]:
    if state.get("status") == "failed":
        return {"next_action": "end"}
    return await write_draft(state, llm=llm)


def supervisor_node(state: WorkflowState) -> dict[str, Any]:
    if state.get("status") == "failed":
        return {"next_action": "end"}
    if state.get("error"):
        return _failed_result(state, str(state["error"]))
    if state.get("revision_instructions") or not state.get("draft"):
        return {"status": "running", "error": None, "next_action": "writer"}
    return {"status": "running", "error": None, "next_action": "output_guardrail"}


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
    return {
        "output_guardrail": result,
        "status": "awaiting_approval",
        "next_action": "approval",
        "error": None,
        "approval": {
            **state["approval"],
            "decision": "edit" if is_human_edit else "guardrail_failed",
            "feedback": "; ".join(issues),
            "approved_text": None,
        },
    }


def approval_node(state: WorkflowState) -> dict[str, Any] | Command:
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
        decision = interrupt(
            {
                "type": "approval_required",
                "draft": state.get("draft", ""),
                "issues": guardrail.get("issues", []),
                "message": "Edit required: output guardrail failed",
            }
        )
    else:
        decision = interrupt(
            {
                "type": "approval_required",
                "draft": state.get("draft", ""),
                "issues": [],
                "message": "Approve, edit, or reject the draft",
            }
        )

    kind = decision.get("decision")
    if kind in {"reject", "rejected"}:
        feedback = decision.get("feedback") or "rejected by human"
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
        if not edited_draft or not str(edited_draft).strip():
            return {
                "draft": "",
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
        return apply_approval_decision(draft=state.get("draft", ""), decision=decision)

    return {
        "status": "failed",
        "error": f"unknown or invalid approval decision: {kind!r}",
        "next_action": "end",
    }


def mark_pending_node(state: WorkflowState) -> dict[str, Any]:
    if state.get("status") == "failed":
        return {"next_action": "end"}
    publish = state.get("publish", {})
    if publish.get("status") == "pending":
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
    result = dict(mark_publish_pending(state, publish_attempt_id=uuid4().hex))
    pub = result.get("publish")
    if isinstance(pub, dict) and pub.get("status") == "pending":
        pub["error"] = "__dispatch__"
    return result


async def publish_node(state: WorkflowState, *, publisher: Publisher) -> dict[str, Any]:
    if state.get("status") == "failed":
        return {"next_action": "end"}
    return await publish_approved_text(state, publisher=publisher)


def route_from_supervisor(state: WorkflowState) -> str:
    if state.get("status") == "failed" or state.get("next_action") == "end":
        return "end"
    if state.get("publish", {}).get("status") == "pending" or state.get("next_action") == "publish":
        return "mark_pending"
    if state.get("next_action") == "writer":
        return "writer"
    if state.get("next_action") == "output_guardrail":
        return "output_guardrail"
    return "end"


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
    return "end"


def route_after_output_guardrail(state: WorkflowState) -> str:
    return "approval"


def build_workflow_graph(
    *,
    checkpointer: AsyncSqliteSaver,
    llm: BaseChatModel,
    publisher: Publisher | None = None,
):
    pub = publisher or FakePublisher()
    builder = StateGraph(WorkflowState)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("writer", partial(writer_node, llm=llm))
    builder.add_node("output_guardrail", output_guardrail_node)
    builder.add_node("approval", approval_node)
    builder.add_node("mark_pending", mark_pending_node)
    builder.add_node("publish", partial(publish_node, publisher=pub))
    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {"writer": "writer", "output_guardrail": "output_guardrail", "mark_pending": "mark_pending", "end": END},
    )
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
            "end": END,
        },
    )
    builder.add_edge("mark_pending", "publish")
    builder.add_edge("publish", END)
    return builder.compile(checkpointer=checkpointer)
