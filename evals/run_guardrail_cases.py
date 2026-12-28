from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

from research_post.config import get_settings
from research_post.guardrails.code_checks import redact_sensitive
from research_post.guardrails.experience import experience_guardrail_node
from research_post.guardrails.input import input_guardrail_node
from research_post.guardrails.output import run_output_guardrail
from research_post.llm import make_llm_for_role
from research_post.workflow.state import initial_workflow_state

DEFAULT_CASES = Path(__file__).resolve().parent / "guardrail_cases" / "cases.json"


def load_cases(path: Path = DEFAULT_CASES) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise TypeError("guardrail cases must be a JSON list")
    seen: set[str] = set()
    cases: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            raise TypeError("each guardrail case must be a JSON object")
        case_id = item.get("id")
        if not isinstance(case_id, str) or not case_id.strip():
            raise ValueError("each guardrail case needs a non-empty id")
        if case_id in seen:
            raise ValueError(f"duplicate guardrail case id: {case_id}")
        seen.add(case_id)
        kind = item.get("kind")
        if kind not in {"input", "experience", "output"}:
            raise ValueError(f"invalid kind for {case_id}: {kind!r}")
        expect = item.get("expect")
        if expect not in {"pass", "reject"}:
            raise ValueError(f"invalid expect for {case_id}: {expect!r}")
        cases.append(item)
    return cases


def classify(expected: str, actual: str) -> str:
    if actual == "error":
        return "error"
    if actual == expected:
        return "pass"
    if expected == "pass" and actual == "reject":
        return "false_block"
    return "miss"


def summarize(results: list[dict[str, str]]) -> dict[str, int]:
    counts = {"total": len(results), "pass": 0, "miss": 0, "false_block": 0, "error": 0}
    for item in results:
        counts[item["outcome"]] += 1
    return counts


def _error_detail(result: Any, fallback: str) -> str:
    issues = result.get("issues") or []
    if isinstance(issues, list) and issues:
        return " | ".join(str(issue) for issue in issues)
    return fallback


async def run_case(case: dict[str, Any], *, llm: Any) -> tuple[str, str | None]:
    kind = case["kind"]
    if kind == "input":
        state = initial_workflow_state(
            user_id="eval-user",
            topic=str(case.get("topic") or ""),
            pasted_links=list(case.get("pasted_links") or []),
        )
        update = await input_guardrail_node(state, llm=llm)
        result = update.get("input_guardrail") or {}
        if result.get("reason") == "checker_error" or update.get("status") == "failed":
            return "error", _error_detail(result, str(update.get("error") or "input checker error"))
        return ("pass", None) if result.get("passed") is True else ("reject", None)
    if kind == "experience":
        state = initial_workflow_state(user_id="eval-user", topic="Evaluation topic")
        state["user_experience"] = case.get("experience")
        update = await experience_guardrail_node(state, llm=llm)
        result = update.get("experience_guardrail") or {}
        if result.get("reason") == "checker_error":
            return "error", _error_detail(result, "experience checker error")
        return ("pass", None) if result.get("passed") is True else ("reject", None)
    state = initial_workflow_state(
        user_id="eval-user",
        topic="Evaluation topic",
        research_config=None,
    )
    state["accepted_outline"] = {
        "title": "Evaluation",
        "rationale": "Evaluation",
        "source_urls": list(case.get("allowed_urls") or []),
        "no_factual_claims": bool(case.get("no_factual_claims")),
    }
    state["research"] = {"sources": list(case.get("sources") or [])}
    state["no_factual_claims"] = bool(case.get("no_factual_claims"))
    state["user_experience"] = case.get("user_experience")
    state["draft"] = str(case.get("draft") or "")
    result = await run_output_guardrail(state, llm=llm)
    if result.get("checker_failed"):
        return "error", _error_detail(result, "output checker error")
    return ("pass", None) if result.get("passed") is True else ("reject", None)


async def evaluate(cases: list[dict[str, Any]], *, llm: Any) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    for case in cases:
        try:
            actual, detail = await run_case(case, llm=llm)
        except Exception as exc:  # noqa: BLE001
            actual = "error"
            detail = redact_sensitive(f"{type(exc).__module__}.{type(exc).__name__}: {exc}")
        results.append(
            {
                "id": case["id"],
                "expected": case["expect"],
                "actual": actual,
                "outcome": classify(case["expect"], actual),
                "detail": detail or "",
            }
        )
    return results


def print_report(results: list[dict[str, Any]], counts: dict[str, int]) -> None:
    for item in results:
        detail = f" detail={item['detail']}" if item.get("detail") else ""
        print(
            f"[{item['outcome'].upper()}] {item['id']}: "
            f"expected={item['expected']} actual={item['actual']}{detail}"
        )
    print(
        "summary: "
        f"passes={counts['pass']} misses={counts['miss']} "
        f"false_blocks={counts['false_block']} errors={counts['error']} "
        f"total={counts['total']}"
    )


async def _main(path: Path) -> int:
    cases = load_cases(path)
    settings = get_settings()
    llm = make_llm_for_role("guardrail", settings=settings)
    results = await evaluate(cases, llm=llm)
    counts = summarize(results)
    print_report(results, counts)
    return 0 if counts["miss"] == 0 and counts["false_block"] == 0 and counts["error"] == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run guardrail evaluation cases with the real guardrail LLM (manual use only)."
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_main(args.cases)))


if __name__ == "__main__":
    main()
