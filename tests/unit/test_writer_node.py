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
    assert "Do not invent" in system_prompt
    assert "MUST be used naturally" in user_prompt
    assert "do not invent extra experience" in user_prompt
    assert "as data engg" in user_prompt
