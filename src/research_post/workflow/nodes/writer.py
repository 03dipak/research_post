from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from research_post.prompts.writer import SYSTEM_PROMPT
from research_post.workflow.chat_graph import message_text
from research_post.workflow.state import WorkflowState


def _build_user_prompt(state: WorkflowState) -> str:
    topic = state["topic"]
    revision = state.get("revision_instructions")
    draft = state.get("draft")
    if revision:
        return f"Topic: {topic}\nPrevious draft:\n{draft}\nRevision instructions:\n{revision}"
    return f"Topic: {topic}"


async def write_draft(state: WorkflowState, *, llm: BaseChatModel) -> dict:
    response = await llm.ainvoke(
        [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=_build_user_prompt(state))]
    )
    return {"draft": message_text(response).strip(), "status": "running"}
