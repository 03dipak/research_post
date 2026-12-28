from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig

from research_post.guardrails.code_checks import experience_code_check
from research_post.guardrails.llm_checks import (
    build_experience_messages,
    llm_check_with_retries,
)
from research_post.workflow.state import WorkflowState


async def experience_guardrail_node(
    state: WorkflowState,
    config: RunnableConfig | None = None,
    *,
    llm: BaseChatModel,
) -> dict[str, Any]:
    if llm is None:
        raise ValueError("experience guardrail LLM checker is required; missing LLM never defaults to passed")
    if state.get("status") == "failed":
        return {"next_action": "end"}

    line = state.get("user_experience")
    code = experience_code_check(line)
    if code["skipped"]:
        return {
            "experience_guardrail": {
                "passed": True,
                "reason": "skipped",
                "skipped": True,
                "issues": [],
                "flags": [],
                "attempts": 0,
                "llm_called": False,
            },
            "user_experience": None,
            "status": "running",
            "error": None,
            "next_action": "supervisor",
        }

    hard_issues = list(code["hard_issues"])
    flags = list(code["flags"])
    if hard_issues:
        return {
            "experience_guardrail": {
                "passed": False,
                "reason": "policy",
                "issues": hard_issues,
                "flags": flags,
                "can_skip": True,
                "attempts": 0,
                "llm_called": False,
            },
            "user_experience": None,
            "accepted_outline": None,
            "angle_feedback": "; ".join(hard_issues),
            "status": "running",
            "error": None,
            "next_action": "angle_choice",
        }

    assert isinstance(line, str)
    reply = await llm_check_with_retries(
        llm,
        build_experience_messages(line, flags),
        label="experience",
        config=config,
    )
    if reply["checker_failed"] or not reply["verdict"]["passed"]:
        if reply["checker_failed"]:
            reason = "checker_error"
            issues = [reply["error"]]
        else:
            reason = "policy"
            issues = reply["verdict"]["issues"]
        return {
            "experience_guardrail": {
                "passed": False,
                "reason": reason,
                "issues": issues,
                "flags": flags,
                "can_skip": True,
                "attempts": reply["attempts"],
                "llm_called": True,
            },
            "user_experience": None,
            "accepted_outline": None,
            "angle_feedback": "; ".join(issues),
            "status": "running",
            "error": None,
            "next_action": "angle_choice",
        }

    return {
        "experience_guardrail": {
            "passed": True,
            "reason": "ok",
            "issues": [],
            "flags": flags,
            "attempts": reply["attempts"],
            "llm_called": True,
        },
        "status": "running",
        "error": None,
        "next_action": "supervisor",
    }
