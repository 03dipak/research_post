from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from research_post.observability.tracing import observe_span
from research_post.prompts.reviewer import SYSTEM_PROMPT, build_prompt
from research_post.workflow.chat_graph import message_text
from research_post.workflow.evidence import STAT_RE, URL_RE, experience_claim_issues
from research_post.workflow.state import ReviewVerdict, WorkflowState


def _sources_for_state(state: WorkflowState) -> list[dict[str, object]]:
    outline = state.get("accepted_outline")
    if outline:
        allowed = set(outline.get("source_urls") or [])
        research = state.get("research") or {}
        raw_sources = research.get("sources")
        source_list = list(raw_sources) if isinstance(raw_sources, list) else []
        sources = [s for s in source_list if isinstance(s, dict) and str(s.get("url")) in allowed]
        if sources:
            return list(sources)
        return [{"url": u, "title": "", "text": ""} for u in allowed]
    research = state.get("research") or {}
    raw_sources = research.get("sources")
    source_list = list(raw_sources) if isinstance(raw_sources, list) else []
    return [s for s in source_list if isinstance(s, dict)]


def find_unsupported_claims(
    draft: str,
    *,
    allowed_urls: set[str],
    no_factual_claims: bool,
    source_text: str,
    user_experience: str = "",
) -> list[str]:
    issues: list[str] = []
    for url in URL_RE.findall(draft or ""):
        if url not in allowed_urls:
            issues.append(f"unsupported claim: {url}")
    experience_text = (user_experience or "").lower()
    for match in STAT_RE.finditer(draft or ""):
        stat = match.group(0).strip()
        if stat.lower() in experience_text:
            continue
        if no_factual_claims:
            issues.append(f"unsupported statistic with no verified sources: {stat}")
            continue
        if stat.lower() not in source_text.lower():
            issues.append(f"unsupported statistic not found in verified sources: {stat}")
    issues.extend(experience_claim_issues(draft, user_experience))
    return issues


def _parse_review(raw: str) -> ReviewVerdict:
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise TypeError("review output must be a JSON object")
    passed = data.get("passed")
    issues = data.get("issues")
    summary = data.get("summary")
    if not isinstance(passed, bool):
        raise TypeError("review.passed must be boolean")
    if not isinstance(issues, list) or not all(isinstance(i, str) for i in issues):
        raise ValueError("review.issues must be a list of strings")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("review.summary must be a non-empty string")
    cleaned = [i.strip() for i in issues if i.strip()]
    if passed and cleaned:
        raise ValueError("passed review cannot include issues")
    if not passed and not cleaned:
        raise ValueError("failed review must include issues")
    return {"passed": passed, "issues": cleaned, "summary": summary.strip()}


async def review_draft(
    state: WorkflowState, config: RunnableConfig | None = None, *, llm: BaseChatModel
) -> dict[str, Any]:
    draft = state.get("draft") or ""
    sources = _sources_for_state(state)
    allowed_urls = {str(s.get("url")) for s in sources if s.get("url")}
    source_text = "\n".join(f"{s.get('title','')} {s.get('text','')} {s.get('url','')}" for s in sources)
    no_factual_claims = bool(state.get("no_factual_claims"))
    user_experience = str(state.get("user_experience") or "")
    deterministic_issues = find_unsupported_claims(
        draft,
        allowed_urls=allowed_urls,
        no_factual_claims=no_factual_claims,
        source_text=source_text,
        user_experience=user_experience,
    )
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=build_prompt(
                topic=state["topic"],
                draft=draft,
                sources=sources,
                no_factual_claims=no_factual_claims,
                user_experience=user_experience,
            )
        ),
    ]
    last_error = "invalid reviewer output"
    for attempt in range(2):
        with observe_span(
            "llm.reviewer.check",
            metadata={"component": "workflow", "node": "reviewer", "attempt": attempt + 1},
        ):
            try:
                response = await llm.ainvoke(messages, config=config)
            except TypeError:
                response = await llm.ainvoke(messages)
        raw = message_text(response).strip()
        try:
            verdict = _parse_review(raw)
            issues = list(dict.fromkeys([*verdict["issues"], *deterministic_issues]))
            passed = verdict["passed"] and not deterministic_issues
            if deterministic_issues and passed:
                passed = False
            if not passed and not issues:
                issues = ["review failed"]
            verdict = {"passed": passed, "issues": [] if passed else issues, "summary": verdict["summary"]}
            if passed:
                return {"review": verdict, "status": "running", "error": None, "next_action": "supervisor"}
            next_count = int(state.get("retry_count", 0)) + 1
            if next_count > int(state.get("max_retries", 3)):
                return {
                    "review": verdict,
                    "retry_count": next_count,
                    "status": "failed",
                    "error": "retry budget exhausted",
                    "next_action": "end",
                }
            return {
                "review": verdict,
                "retry_count": next_count,
                "revision_instructions": "; ".join(verdict["issues"]),
                "status": "running",
                "error": None,
                "next_action": "supervisor",
            }
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            messages.append(HumanMessage(content=f"Invalid JSON/output: {last_error}. Return only valid JSON matching the schema."))
    return {"status": "failed", "error": f"reviewer invalid structured output: {last_error}", "next_action": "end"}
