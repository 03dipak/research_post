import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from research_post.workflow.nodes.writer import write_draft
from research_post.workflow.state import initial_workflow_state


class _FakeWriter:
    def __init__(self):
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        last = messages[-1].content
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=f"DRAFT:{last}"))]).generations[0].message


class _FakeChatModel:
    def __init__(self):
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        last = messages[-1].content
        return AIMessage(content=f"DRAFT:{last}")


@pytest.mark.asyncio
async def test_write_draft_uses_topic():
    llm = _FakeChatModel()
    state = initial_workflow_state(user_id="u1", topic="LangGraph for workflows")
    out = await write_draft(state, llm=llm)
    assert out["status"] == "running"
    assert "LangGraph for workflows" in out["draft"]
    assert len(llm.calls) == 1


@pytest.mark.asyncio
async def test_write_draft_uses_revision_instructions():
    llm = _FakeChatModel()
    state = initial_workflow_state(user_id="u1", topic="LangGraph")
    state["draft"] = "old draft"
    state["revision_instructions"] = "shorter and clearer"
    out = await write_draft(state, llm=llm)
    assert "old draft" in out["draft"]
    assert "shorter and clearer" in out["draft"]


@pytest.mark.asyncio
async def test_write_draft_requires_natural_use_of_user_experience():
    llm = _FakeChatModel()
    state = initial_workflow_state(user_id="u1", topic="Data careers")
    state["user_experience"] = "as data engg"
    await write_draft(state, llm=llm)
    system_prompt = llm.calls[0][0].content
    user_prompt = llm.calls[0][1].content
    assert "must use it naturally" in system_prompt
    assert "Use ONLY what the user typed" in system_prompt
    assert "bare role" in system_prompt
    assert "no activity or opinion" in system_prompt
    assert "Do not invent" in system_prompt
    assert "MUST be used naturally" in user_prompt
    assert "do not invent extra experience" in user_prompt
    assert "no activity or opinion" in user_prompt
    assert "as data engg" in user_prompt


@pytest.mark.asyncio
async def test_write_draft_omits_rationale_and_passes_full_source_text():
    llm = _FakeChatModel()
    state = initial_workflow_state(user_id="u1", topic="Security workflows")
    url = "https://src.example/a"
    state["accepted_outline"] = {
        "title": "Architecture boundaries",
        "rationale": "RATIONALE_NOT_EVIDENCE invented claim",
        "source_urls": [url],
        "no_factual_claims": False,
    }
    long_text = "start " + ("y" * 450) + " SOURCE_END"
    state["research"] = {
        "sources": [{"source": "tavily", "url": url, "title": "A", "text": long_text}]
    }
    await write_draft(state, llm=llm)
    system_prompt = llm.calls[0][0].content
    user_prompt = llm.calls[0][1].content
    assert "RATIONALE_NOT_EVIDENCE" not in user_prompt
    assert "planning metadata only, NOT evidence" in user_prompt
    assert "source text is the only evidence" in user_prompt
    assert "SOURCE_END" in user_prompt
    assert "not evidence" in system_prompt
    assert "do not add certainty" in system_prompt
