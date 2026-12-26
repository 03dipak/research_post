import pytest

from research_post.config import Settings
from research_post.llm import make_llm_for_role


def test_supervisor_uses_groq_role_model():
    llm = make_llm_for_role(
        "supervisor",
        settings=Settings(_env_file=None, groq_api_key="k", groq_supervisor_model="openai/gpt-oss-120b"),
    )
    assert type(llm).__name__ == "ChatGroq"
    assert llm.model == "openai/gpt-oss-120b"


def test_writer_uses_gemini_role_model():
    llm = make_llm_for_role(
        "writer",
        settings=Settings(_env_file=None, gemini_api_key="k", gemini_writer_model="gemini-writer"),
    )
    assert type(llm).__name__ == "ChatGoogleGenerativeAI"
    assert llm.model == "gemini-writer"


def test_missing_role_api_key_raises():
    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        make_llm_for_role("research", settings=Settings(_env_file=None, groq_api_key="", groq_research_model="m"))

def test_role_model_falls_back_to_main():
    llm = make_llm_for_role(
        "research",
        settings=Settings(_env_file=None, groq_api_key="k", groq_research_model="", groq_main_model="openai/gpt-oss-20b"),
    )
    assert llm.model == "openai/gpt-oss-20b"
