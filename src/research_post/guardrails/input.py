from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.runnables import RunnableConfig

from research_post.guardrails.code_checks import input_code_check
from research_post.guardrails.llm_checks import build_input_messages, llm_check_with_retries
from research_post.workflow.state import WorkflowState


async def input_guardrail_node(
    state: WorkflowState,
    config: RunnableConfig | None = None,
    *,
    llm: BaseChatModel,
) -> dict[str, Any]:
    if llm is None:
        raise ValueError("input guardrail LLM checker is required; missing LLM never defaults to passed")
    if state.get("status") in {"failed", "input_rejected"}:
        return {"next_action": "end"}

    topic = state.get("topic", "")
    raw_links: object = state.get("pasted_links")
    if not raw_links:
        cfg = state.get("research_config")
        raw_links = cfg.get("pasted_links") if isinstance(cfg, dict) else []
    pasted_links = [str(link) for link in raw_links] if isinstance(raw_links, list) else []
    code = input_code_check(topic, pasted_links)
    hard_issues = list(code["hard_issues"])
    flags = list(code["flags"])

    if hard_issues:
        return {
            "input_guardrail": {
                "passed": False,
                "reason": "policy",
                "issues": hard_issues,
                "flags": flags,
                "attempts": 0,
                "llm_called": False,
            },
            "status": "input_rejected",
            "error": None,
            "next_action": "end",
        }

    reply = await llm_check_with_retries(
        llm,
        build_input_messages(topic, pasted_links, flags),
        label="input",
        config=config,
    )
    if reply["checker_failed"]:
        return {
            "input_guardrail": {
                "passed": False,
                "reason": "checker_error",
                "issues": [reply["error"]],
                "flags": flags,
                "attempts": reply["attempts"],
                "llm_called": True,
            },
            "status": "failed",
            "error": f"input guardrail error: {reply['error']}",
            "next_action": "end",
        }

    verdict = reply["verdict"]
    if not verdict["passed"]:
        return {
            "input_guardrail": {
                "passed": False,
                "reason": "policy",
                "issues": verdict["issues"],
                "flags": flags,
                "attempts": reply["attempts"],
                "llm_called": True,
            },
            "status": "input_rejected",
            "error": None,
            "next_action": "end",
        }

    preserved = state.get("next_action")
    if preserved not in {"publish", "pending_unknown", "invalid_publish", "invalid_route"}:
        preserved = "supervisor"
    return {
        "input_guardrail": {
            "passed": True,
            "reason": "ok",
            "issues": [],
            "flags": flags,
            "attempts": reply["attempts"],
            "llm_called": True,
        },
        "status": "running",
        "error": None,
        "next_action": preserved,
    }
