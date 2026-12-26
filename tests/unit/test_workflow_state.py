from research_post.workflow.state import (
    can_retry,
    initial_workflow_state,
    mark_publish_pending,
    record_revision,
)


def test_initial_workflow_state_defaults():
    state = initial_workflow_state(user_id="u1", topic="LangGraph")

    assert state["user_id"] == "u1"
    assert state["topic"] == "LangGraph"
    assert state["status"] == "running"
    assert state["next_action"] == "supervisor"
    assert state["retry_count"] == 0
    assert state["max_retries"] == 3
    assert state["draft"] == ""
    assert state["approval"]["decision"] == "pending"
    assert state["approval"]["approved_text"] is None
    assert state["publish"]["status"] == "not_started"
    assert state["publish"]["publish_attempt_id"] is None
    assert "linkedin_urn" not in state["publish"]


def test_record_revision_counts_only_revisions():
    state = initial_workflow_state(user_id="u1", topic="t", max_retries=3)

    first = record_revision(state, instructions="tighten hook")
    assert first["retry_count"] == 1
    assert first["status"] == "running"
    assert first["next_action"] == "supervisor"
    assert first["revision_instructions"] == "tighten hook"

    second = record_revision(first, instructions="fix claims")
    third = record_revision(second, instructions="shorten")
    assert third["retry_count"] == 3
    assert third["status"] == "running"

    exhausted = record_revision(third, instructions="one more")
    assert exhausted["retry_count"] == 4
    assert exhausted["status"] == "failed"
    assert exhausted["next_action"] == "end"
    assert exhausted["error"] == "retry budget exhausted"


def test_can_retry_uses_shared_counter():
    state = initial_workflow_state(user_id="u1", topic="t", max_retries=3)
    state["retry_count"] = 2
    assert can_retry(state) is True
    state["retry_count"] = 3
    assert can_retry(state) is False


def _approved(state):
    state["draft"] = "Final post text"
    state["output_guardrail"] = {"passed": True, "issues": [], "checks": {"non_empty": True}}
    state["approval"]["decision"] = "approved"
    state["approval"]["approved_text"] = "Final post text"
    return state


def test_mark_publish_pending_requires_approved_text():
    state = initial_workflow_state(user_id="u1", topic="t")
    failed = mark_publish_pending(state, publish_attempt_id="attempt-1")

    assert failed["status"] == "failed"
    assert failed["next_action"] == "end"
    assert failed["publish"]["status"] == "not_started"


def test_mark_publish_pending_sets_pending_before_publish():
    state = _approved(initial_workflow_state(user_id="u1", topic="t"))

    pending = mark_publish_pending(state, publish_attempt_id="attempt-1")

    assert pending["status"] == "running"
    assert pending["next_action"] == "publish"
    assert pending["publish"]["status"] == "pending"
    assert pending["publish"]["publish_attempt_id"] == "attempt-1"
    assert pending["publish"]["post_id"] is None


def test_mark_publish_pending_blocks_double_publish_attempt():
    state = _approved(initial_workflow_state(user_id="u1", topic="t"))
    state["publish"]["status"] = "pending"
    state["publish"]["publish_attempt_id"] = "attempt-1"

    blocked = mark_publish_pending(state, publish_attempt_id="attempt-2")

    assert blocked["status"] == "failed"
    assert blocked["next_action"] == "end"
    assert blocked["publish"]["status"] == "unknown"
    assert "ask user to check LinkedIn" in (blocked["error"] or "")
