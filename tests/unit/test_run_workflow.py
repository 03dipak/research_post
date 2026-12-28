import stat

from scripts.run_workflow import (
    _decision_for_interrupt,
    _edit_in_editor,
    _print_interrupt,
    _print_research_once,
    _prompt_choice,
)


def test_prompt_choice_retries_until_valid(monkeypatch):
    answers = iter(["maybe", "", "APPROVE"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    assert _prompt_choice("Decision: ", {"approve", "edit", "reject"}) == "approve"


def test_edit_in_editor_returns_none_when_unchanged(tmp_path, monkeypatch):
    editor = tmp_path / "editor.sh"
    editor.write_text("#!/bin/sh\nexit 0\n")
    editor.chmod(editor.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("EDITOR", str(editor))
    assert _edit_in_editor("draft") is None


def test_edit_in_editor_returns_none_when_emptied(tmp_path, monkeypatch):
    editor = tmp_path / "editor.sh"
    editor.write_text("#!/bin/sh\n: > \"$1\"\n")
    editor.chmod(editor.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("EDITOR", str(editor))
    assert _edit_in_editor("draft") is None


def test_edit_in_editor_returns_multiline_text(tmp_path, monkeypatch):
    editor = tmp_path / "editor.sh"
    editor.write_text("#!/bin/sh\nprintf 'line1\\nline2\\n' > \"$1\"\n")
    editor.chmod(editor.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("EDITOR", str(editor))
    assert _edit_in_editor("draft") == "line1\nline2"


def test_decision_edit_cancel_asks_again(tmp_path, monkeypatch):
    editor = tmp_path / "editor.sh"
    editor.write_text("#!/bin/sh\nexit 0\n")  # unchanged
    editor.chmod(editor.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("EDITOR", str(editor))
    answers = iter(["edit", "approve"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    decision = _decision_for_interrupt({"type": "approval_required", "draft": "hello"})
    assert decision == {"decision": "approved"}


def test_approval_interrupt_prints_draft_sources_claims_and_review(capsys):
    payload = {
        "type": "approval_required",
        "draft": "Claim text https://src.example/a",
        "issues": [],
        "sources": [
            {"url": "https://src.example/a", "title": "A", "text": "Source text for claim."}
        ],
        "claims": [
            {
                "claim": "Claim text https://src.example/a",
                "sources": [
                    {"url": "https://src.example/a", "title": "A", "text": "Source text for claim."}
                ],
            }
        ],
        "review": {"passed": True, "issues": [], "summary": "looks good"},
    }
    _print_interrupt(payload)
    out = capsys.readouterr().out
    assert "Sources for this draft:" in out
    assert "https://src.example/a | A" in out
    assert "text: Source text for claim." in out
    assert "Claims and source text:" in out
    assert "claim: Claim text https://src.example/a" in out
    assert "source https://src.example/a: Source text for claim." in out
    assert "Reviewer verdict:" in out
    assert "passed: True" in out
    assert "summary: looks good" in out


def test_research_summary_is_printed_once(capsys):
    values = {
        "research": {
            "status": "ok",
            "sources": [{"url": "https://src.example/a"}],
            "enabled_sources": ["tavily"],
            "source_reports": [{"source": "tavily", "status": "ok", "count": 1, "error": None}],
            "warnings": [],
            "failed_sources": [],
        }
    }
    printed = _print_research_once(values, False)
    printed = _print_research_once(values, printed)
    printed = _print_research_once(values, printed)
    assert printed is True
    out = capsys.readouterr().out
    assert out.count("Research:") == 1
    assert out.count("- status: ok") == 1


def test_angle_decision_collects_optional_experience(monkeypatch):
    answers = iter(["pick", "0", "I learned this from my own team"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    decision = _decision_for_interrupt(
        {
            "type": "angle_choice",
            "angles": [
                {"title": "A", "rationale": "r", "source_urls": []},
                {"title": "B", "rationale": "r", "source_urls": []},
            ],
        }
    )
    assert decision == {
        "decision": "accept",
        "angle_index": 0,
        "experience": "I learned this from my own team",
    }


def test_angle_decision_allows_blank_experience(monkeypatch):
    answers = iter(["pick", "0", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    decision = _decision_for_interrupt(
        {
            "type": "angle_choice",
            "angles": [{"title": "A", "rationale": "r", "source_urls": []}],
        }
    )
    assert decision == {"decision": "accept", "angle_index": 0}
