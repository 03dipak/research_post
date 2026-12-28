from __future__ import annotations

from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig

from research_post.guardrails.code_checks import output_code_check
from research_post.guardrails.llm_checks import build_output_messages, llm_check_with_retries
from research_post.workflow.state import GuardrailResult, WorkflowState

COULD_NOT_CHECK_MESSAGE = (
    "Could not check edited draft; approve is blocked. Request a re-check, edit, or reject."
)


def _draft_sources(state: WorkflowState) -> tuple[set[str], list[dict[str, object]]]:
    outline = state.get("accepted_outline")
    allowed_urls = {str(url) for url in (outline.get("source_urls") or [])} if outline else set()
    research = state.get("research")
    raw_sources = research.get("sources") if isinstance(research, dict) else None
    source_list = raw_sources if isinstance(raw_sources, list) else []
    sources = [
        source
        for source in source_list
        if isinstance(source, dict) and str(source.get("url")) in allowed_urls
    ]
    return allowed_urls, sources


async def run_output_guardrail(
    state: WorkflowState,
    *,
    llm: BaseChatModel,
    config: RunnableConfig | None = None,
) -> GuardrailResult:
    if llm is None:
        raise ValueError("output guardrail LLM checker is required; missing LLM never defaults to passed")
    is_edit = state.get("approval", {}).get("decision") == "edit"
    mode: Literal["draft", "edit"] = "edit" if is_edit else "draft"
    draft = state.get("draft") or ""
    allowed_urls, sources = _draft_sources(state)
    user_experience = state.get("user_experience")
    no_factual_claims = bool(state.get("no_factual_claims"))

    code = output_code_check(
        draft,
        allowed_urls=allowed_urls,
        sources=sources,
        user_experience=user_experience,
        no_factual_claims=no_factual_claims,
    )
    checks = dict(code["checks"])
    context = dict(code["context"])
    issues = list(code["issues"])
    if issues:
        return {
            "passed": False,
            "checked": True,
            "checker_failed": False,
            "issues": issues,
            "checks": checks,
            "context": context,
            "attempts": 0,
            "llm_called": False,
            "mode": mode,
        }

    reply = await llm_check_with_retries(
        llm,
        build_output_messages(
            draft,
            sources=sources,
            allowed_urls=allowed_urls,
            user_experience=user_experience,
            no_factual_claims=no_factual_claims,
            single_blog_vendor=bool(context.get("single_blog_vendor")),
        ),
        label="output",
        config=config,
    )
    if reply["checker_failed"]:
        return {
            "passed": False,
            "checked": False,
            "checker_failed": True,
            "issues": [reply["error"]],
            "checks": checks,
            "context": context,
            "attempts": reply["attempts"],
            "llm_called": True,
            "mode": mode,
        }
    verdict = reply["verdict"]
    return {
        "passed": verdict["passed"],
        "checked": True,
        "checker_failed": False,
        "issues": verdict["issues"],
        "checks": checks,
        "context": context,
        "attempts": reply["attempts"],
        "llm_called": True,
        "mode": mode,
    }


async def output_guardrail_node(
    state: WorkflowState,
    config: RunnableConfig | None = None,
    *,
    llm: BaseChatModel,
) -> dict[str, Any]:
    if state.get("status") == "failed":
        return {"next_action": "end"}
    result = await run_output_guardrail(state, llm=llm, config=config)
    is_edit = result.get("mode") == "edit"

    if not is_edit:
        if result["passed"]:
            return {
                "output_guardrail": result,
                "edit_recheck_pending": False,
                "rejected_edit": None,
                "status": "awaiting_approval",
                "next_action": "approval",
                "error": None,
                "approval": {
                    **state.get("approval", {}),
                    "decision": "pending",
                    "feedback": None,
                    "edited_draft": None,
                    "approved_text": None,
                },
            }

        if result.get("checker_failed"):
            return {
                "output_guardrail": result,
                "status": "failed",
                "next_action": "end",
                "error": f"output guardrail checker failed: {result['issues'][0]}",
                "approval": {
                    **state.get("approval", {}),
                    "approved_text": None,
                },
            }

        feedback = "; ".join(result["issues"])
        next_count = int(state.get("retry_count", 0)) + 1
        max_retries = int(state.get("max_retries", 3))
        approval_update = {
            **state.get("approval", {}),
            "decision": "guardrail_failed",
            "feedback": feedback,
            "edited_draft": None,
            "approved_text": None,
        }
        if next_count > max_retries:
            return {
                "output_guardrail": result,
                "approval": approval_update,
                "retry_count": next_count,
                "status": "failed",
                "error": "retry budget exhausted",
                "next_action": "end",
            }
        return {
            "output_guardrail": result,
            "approval": approval_update,
            "revision_instructions": feedback,
            "retry_count": next_count,
            "status": "running",
            "error": None,
            "next_action": "supervisor",
        }

    draft = state.get("draft") or ""
    if result["passed"]:
        return {
            "output_guardrail": result,
            "edit_recheck_pending": False,
            "rejected_edit": None,
            "status": "awaiting_approval",
            "next_action": "approval",
            "error": None,
            "approval": {
                **state.get("approval", {}),
                "decision": "edit",
                "feedback": None,
                "edited_draft": draft,
                "approved_text": None,
            },
        }

    if result.get("checker_failed"):
        return {
            "output_guardrail": result,
            "edit_recheck_pending": True,
            "rejected_edit": None,
            "status": "awaiting_approval",
            "next_action": "approval",
            "error": None,
            "approval": {
                **state.get("approval", {}),
                "decision": "edit",
                "feedback": COULD_NOT_CHECK_MESSAGE,
                "edited_draft": draft,
                "approved_text": None,
            },
        }

    previous = state.get("draft_before_edit") or ""
    rejected = state.get("draft") or ""
    feedback = "; ".join(result["issues"])
    return {
        "output_guardrail": result,
        "draft": previous,
        "rejected_edit": rejected,
        "edit_recheck_pending": False,
        "status": "awaiting_approval",
        "next_action": "approval",
        "error": None,
        "approval": {
            **state.get("approval", {}),
            "decision": "edit",
            "feedback": feedback,
            "edited_draft": rejected,
            "approved_text": None,
        },
    }
