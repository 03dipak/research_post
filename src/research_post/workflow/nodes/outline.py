from __future__ import annotations

import json
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig

from research_post.observability.tracing import observe_span
from research_post.prompts.outline import SYSTEM_PROMPT, build_prompt
from research_post.workflow.chat_graph import message_text
from research_post.workflow.state import OutlineAngle, WorkflowState


def _parse_outline(raw: str, *, allowed_urls: set[str], no_factual_claims: bool) -> list[OutlineAngle]:
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise TypeError("outline output must be a JSON object")
    angles = data.get("angles")
    if not isinstance(angles, list) or not (2 <= len(angles) <= 3):
        raise ValueError("outline must contain 2 or 3 angles")
    cleaned: list[OutlineAngle] = []
    for item in angles:
        if not isinstance(item, dict):
            raise TypeError("angle must be an object")
        title = item.get("title")
        rationale = item.get("rationale")
        source_urls = item.get("source_urls")
        if not isinstance(title, str) or not title.strip():
            raise ValueError("angle title must be a non-empty string")
        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError("angle rationale must be a non-empty string")
        if not isinstance(source_urls, list) or not all(isinstance(u, str) for u in source_urls):
            raise ValueError("angle source_urls must be a list of strings")
        urls = [u.strip() for u in source_urls if u.strip()]
        if no_factual_claims and urls:
            raise ValueError("no-factual-claims outline cannot include source URLs")
        unknown = [u for u in urls if u not in allowed_urls]
        if unknown:
            raise ValueError(f"outline references unverified source URLs: {unknown}")
        cleaned.append({"title": title.strip(), "rationale": rationale.strip(), "source_urls": urls})
    return cleaned


async def generate_outline(
    state: WorkflowState, config: RunnableConfig | None = None, *, llm: BaseChatModel
) -> dict[str, Any]:
    research = state.get("research") or {}
    raw_sources = research.get("sources")
    sources = list(raw_sources) if isinstance(raw_sources, list) else []
    allowed_urls = {str(s.get("url")) for s in sources if s.get("url")}
    no_factual_claims = bool(state.get("no_factual_claims"))
    feedback = state.get("angle_feedback")
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(
            content=build_prompt(
                topic=state["topic"],
                sources=sources,
                no_factual_claims=no_factual_claims,
                feedback=feedback if isinstance(feedback, str) else None,
            )
        ),
    ]
    last_error = "invalid outline output"
    for attempt in range(2):
        with observe_span(
            "llm.outline.generate",
            metadata={"component": "workflow", "node": "outline", "attempt": attempt + 1},
        ):
            try:
                response = await llm.ainvoke(messages, config=config)
            except TypeError:
                response = await llm.ainvoke(messages)
        raw = message_text(response).strip()
        try:
            angles = _parse_outline(raw, allowed_urls=allowed_urls, no_factual_claims=no_factual_claims)
            return {"angles": angles, "status": "running", "error": None, "next_action": "angle_choice"}
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)
            messages.append(HumanMessage(content=f"Invalid JSON/output: {last_error}. Return only valid JSON matching the schema."))
    return {"status": "failed", "error": f"outline invalid structured output: {last_error}", "next_action": "end"}
