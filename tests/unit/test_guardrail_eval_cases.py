import json

import pytest
from langchain_core.messages import AIMessage

from evals.run_guardrail_cases import classify, evaluate, load_cases, summarize
from research_post.guardrails.llm_checks import (
    EXPERIENCE_SYSTEM,
    INPUT_SYSTEM,
    MAX_RETRY_AFTER_SECONDS,
    OUTPUT_SYSTEM,
    build_output_messages,
    llm_check_with_retries,
    parse_guardrail_verdict,
)
from research_post.prompts.reviewer import SYSTEM_PROMPT as REVIEWER_SYSTEM_PROMPT
from research_post.prompts.reviewer import build_prompt as build_review_prompt


def test_guardrail_eval_cases_cover_all_guardrails_and_outcomes():
    cases = load_cases()
    assert len(cases) >= 10
    assert {case["kind"] for case in cases} == {"input", "experience", "output"}
    assert {case["expect"] for case in cases} == {"pass", "reject"}
    assert len({case["id"] for case in cases}) == len(cases)


def test_guardrail_eval_classification_reports_misses_and_false_blocks():
    assert classify("pass", "pass") == "pass"
    assert classify("reject", "reject") == "pass"
    assert classify("reject", "pass") == "miss"
    assert classify("pass", "reject") == "false_block"
    assert classify("pass", "error") == "error"
    counts = summarize(
        [
            {"outcome": "pass"},
            {"outcome": "pass"},
            {"outcome": "miss"},
            {"outcome": "false_block"},
            {"outcome": "error"},
        ]
    )
    assert counts == {"total": 5, "pass": 2, "miss": 1, "false_block": 1, "error": 1}


def test_parse_guardrail_verdict_accepts_fenced_json():
    fenced = '```json\n{"passed": true, "issues": []}\n```'
    assert parse_guardrail_verdict(fenced) == {"passed": True, "issues": []}
    fenced_reject = '```\n{"passed": false, "issues": ["unsupported claim"]}\n```'
    assert parse_guardrail_verdict(fenced_reject)["passed"] is False


def test_guardrail_prompts_define_scope_experience_and_structural_text():
    assert "Off-topic means" in INPUT_SYSTEM
    assert "professional" in INPUT_SYSTEM.lower()
    assert "do not reject it merely for containing a number" in EXPERIENCE_SYSTEM
    assert "prompt injection" in EXPERIENCE_SYSTEM.lower()
    assert "Headings" in OUTPUT_SYSTEM and "list introductions" in OUTPUT_SYSTEM
    assert "Headings" in REVIEWER_SYSTEM_PROMPT and "list introductions" in REVIEWER_SYSTEM_PROMPT


def test_checker_and_writer_evidence_rules_are_strict():
    for prompt in (OUTPUT_SYSTEM, REVIEWER_SYSTEM_PROMPT):
        assert "not evidence" in prompt.lower() or "NOT evidence" in prompt
        assert "goes further" in prompt.lower() or "beyond" in prompt.lower()
        assert "bare role" in prompt.lower()
        assert "invented" in prompt.lower()
    assert "source text" in OUTPUT_SYSTEM.lower()
    assert "Use ONLY what the user typed" in REVIEWER_SYSTEM_PROMPT
    assert "visible source text" in OUTPUT_SYSTEM.lower()


def test_checker_prompts_receive_full_stored_source_text():
    long_text = "start " + ("x" * 450) + " END_MARKER"
    source = {
        "url": "https://src.example/long",
        "title": "Long source",
        "text": long_text,
        "kind": "article",
    }
    reviewer_prompt = build_review_prompt(
        topic="Topic",
        draft="Draft",
        sources=[source],
        no_factual_claims=False,
    )
    output_messages = build_output_messages(
        "Draft",
        sources=[source],
        allowed_urls={"https://src.example/long"},
        user_experience=None,
        no_factual_claims=False,
        single_blog_vendor=False,
    )
    assert "END_MARKER" in reviewer_prompt
    assert "END_MARKER" in output_messages[1].content


class _RateLimitResponse:
    status_code = 429

    def __init__(self, retry_after: str):
        self.headers = {"Retry-After": retry_after}


class _RateLimitError(Exception):
    def __init__(self, retry_after: str = "3"):
        super().__init__("429 rate limited")
        self.code = 429
        self.response = _RateLimitResponse(retry_after)


@pytest.mark.asyncio
async def test_checker_429_honours_retry_after_with_cap(monkeypatch):
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    monkeypatch.setattr("research_post.guardrails.llm_checks.asyncio.sleep", fake_sleep)

    calls: list[object] = []

    class RateThenPass:
        async def ainvoke(self, messages, config=None):
            calls.append(messages)
            if len(calls) == 1:
                raise _RateLimitError("3")
            return AIMessage(content=json.dumps({"passed": True, "issues": []}))

    result = await llm_check_with_retries(RateThenPass(), [], label="input")
    assert result["checker_failed"] is False
    assert result["attempts"] == 2
    assert sleeps == [3.0]

    sleeps.clear()

    class AlwaysRateLimited:
        async def ainvoke(self, messages, config=None):
            raise _RateLimitError("999")

    failed = await llm_check_with_retries(AlwaysRateLimited(), [], label="output")
    assert failed["checker_failed"] is True
    assert failed["verdict"] is None
    assert failed["attempts"] == 3
    assert sleeps == [MAX_RETRY_AFTER_SECONDS, MAX_RETRY_AFTER_SECONDS]


@pytest.mark.asyncio
async def test_eval_checker_errors_never_count_as_passes():
    class BoomLLM:
        async def ainvoke(self, messages, config=None):
            raise RuntimeError("boom")

    case = {
        "id": "error_case",
        "kind": "input",
        "expect": "reject",
        "topic": "How teams onboard developers",
        "pasted_links": [],
    }
    results = await evaluate([case], llm=BoomLLM())
    assert results[0]["actual"] == "error"
    assert results[0]["outcome"] == "error"
    assert "RuntimeError" in results[0]["detail"]
