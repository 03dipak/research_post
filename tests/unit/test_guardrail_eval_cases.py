from evals.run_guardrail_cases import classify, load_cases, summarize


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
