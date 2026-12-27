from __future__ import annotations

from typing import Any

from langchain_core.runnables import RunnableConfig

from research_post.research.graph import (
    ResearchState,
    SourceReport,
    build_research_graph,
    make_search_handlers,
)
from research_post.workflow.state import WorkflowState


def build_research_wrapper(*, handlers=None, llm=None, settings=None):
    warnings_seed: list[str] = []
    if handlers is None:
        handlers, warnings_seed = make_search_handlers(settings=settings)

    def research_wrapper(state: WorkflowState, config: RunnableConfig | None = None) -> dict[str, Any]:
        existing = state.get("research")
        if isinstance(existing, dict) and existing.get("status") in {"ok", "partial", "no_sources"} and not state.get("request_research"):
            return {}
        graph = build_research_graph(handlers=handlers, llm=llm)
        cfg = state.get("research_config") or {}
        enabled = cfg.get("enabled_sources")
        pasted = cfg.get("pasted_links")
        max_steps = cfg.get("max_steps")
        total_timeout_s = cfg.get("total_timeout_s")
        enabled_sources = list(enabled) if isinstance(enabled, list) else list(handlers.keys())
        seed_reports: list[SourceReport] = []
        for name in enabled_sources:
            if name not in handlers:
                seed_reports.append(
                    {
                        "source": name,
                        "status": "failed",
                        "count": 0,
                        "error": next(
                            (w for w in warnings_seed if name.lower() in w.lower()),
                            f"{name} handler not configured",
                        ),
                    }
                )
        result: ResearchState = graph.invoke(
            {
                "topic": state["topic"],
                "enabled_sources": enabled_sources,
                "pasted_links": list(pasted) if isinstance(pasted, list) else [],
                "step": 0,
                "max_steps": int(max_steps) if isinstance(max_steps, int) else 3,
                "elapsed_s": 0,
                "total_timeout_s": int(total_timeout_s) if isinstance(total_timeout_s, int) else 45,
                "action": "start",
                "search_queries": [],
                "collected": [],
                "failed_sources": [*warnings_seed],
                "source_reports": seed_reports,
                "warnings": [*warnings_seed],
                "sources": [],
                "summary": None,
                "status": "no_sources",
            },
            config=config,
        )
        return {"research": result}

    return research_wrapper
