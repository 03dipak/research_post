import stat

from scripts.run_workflow import _decision_for_interrupt, _edit_in_editor, _prompt_choice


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
