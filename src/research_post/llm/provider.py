from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from pydantic import SecretStr

from research_post.config import Settings, get_settings

Role = Literal["supervisor", "research", "outline", "writer", "reviewer", "guardrail", "main"]


def _model_for_role(settings: Settings, role: Role) -> tuple[str, str]:
    role_map = {
        "supervisor": ("groq", settings.groq_supervisor_model or settings.groq_main_model),
        "research": ("groq", settings.groq_research_model or settings.groq_main_model),
        "outline": ("groq", settings.groq_supervisor_model or settings.groq_main_model),
        "writer": ("gemini", settings.gemini_writer_model or settings.gemini_main_model),
        "reviewer": ("gemini", settings.gemini_reviewer_model or settings.gemini_main_model),
        "guardrail": ("gemini", settings.gemini_guardrail_model or settings.gemini_main_model),
        "main": (settings.main_llm_provider, settings.groq_main_model if settings.main_llm_provider == "groq" else settings.gemini_main_model),
    }
    return role_map[role]


def make_llm_for_role(role: Role, *, settings: Settings | None = None) -> BaseChatModel:
    cfg = settings or get_settings()
    provider, model = _model_for_role(cfg, role)
    if provider == "groq":
        if not cfg.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not set in .env")
        return ChatGroq(
            model=model,
            api_key=SecretStr(cfg.groq_api_key),
            temperature=0,
            reasoning_effort=cfg.groq_reasoning_effort,
        )
    if not cfg.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in .env")
    return ChatGoogleGenerativeAI(model=model, api_key=cfg.gemini_api_key)
