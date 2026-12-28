from research_post.workflow.evidence import approval_evidence, build_claims, experience_claim_issues
from research_post.workflow.state import initial_workflow_state


def test_build_claims_skips_markdown_headings_and_own_experience():
    source = {
        "url": "https://src.example/a",
        "title": "Checklist notes",
        "text": "A team used weekly checklists and reported fewer missed handoffs.",
    }
    draft = (
        "## Practical handoff notes\n"
        "A team used weekly checklists and reported fewer missed handoffs. "
        "As a data engg, I closely follow how systems handle security.\n"
        "Clear steps help teams review work."
    )
    claims = build_claims(draft, [source], user_experience="data engg")
    texts = [item["claim"] for item in claims]
    assert all("##" not in text for text in texts)
    assert all("closely follow" not in text for text in texts)
    assert any("weekly checklists" in text for text in texts)
    assert any("Clear steps" in text for text in texts)


def test_approval_evidence_excludes_own_experience_from_web_claims():
    source = {
        "source": "tavily",
        "url": "https://src.example/a",
        "title": "Checklist notes",
        "text": "A team used weekly checklists and reported fewer missed handoffs.",
    }
    state = initial_workflow_state(user_id="u1", topic="Handoffs")
    state["accepted_outline"] = {
        "title": "Handoffs",
        "rationale": "r",
        "source_urls": [source["url"]],
        "no_factual_claims": False,
    }
    state["research"] = {"sources": [source]}
    state["user_experience"] = "as lab technician"
    state["draft"] = (
        "## Handoff review\n"
        "A team used weekly checklists and reported fewer missed handoffs.\n"
        "As a lab technician, I closely follow how sample tracking tools reduce errors."
    )
    evidence = approval_evidence(state)
    claims = [item["claim"] for item in evidence["claims"]]
    assert all(not claim.startswith("##") for claim in claims)
    assert all("sample tracking" not in claim for claim in claims)
    assert any("weekly checklists" in claim for claim in claims)


def test_experience_claim_issues_requires_presence_and_blocks_bare_role_activity():
    assert experience_claim_issues(
        "Clear checklists help teams review work faster.", "as data engg"
    ) == ["provided user experience is missing from draft"]
    assert experience_claim_issues(
        "As a data engg, I closely follow how systems handle security.", "data engg"
    ) == ["invented experience activity or opinion beyond bare role"]
    assert experience_claim_issues(
        "As a data engineer, clear checklists can help teams review work.", "as data engg"
    ) == []
    assert experience_claim_issues(
        "I mentor junior analysts on SQL and dashboard design.", "I mentor junior analysts on SQL and dashboard design."
    ) == []
