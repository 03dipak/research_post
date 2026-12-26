from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any
from uuid import uuid4

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.types import Command

from research_post.config import get_settings
from research_post.llm import make_llm_for_role
from research_post.memory.store import SqliteMemoryStore
from research_post.observability.tracing import (
    bind_trace_context,
    flush_tracing,
    resolve_user_id,
    workflow_trace_config,
)
from research_post.services.publishing import FakePublisher
from research_post.workflow.graph import build_workflow_graph
from research_post.workflow.state import initial_workflow_state


def _prompt_choice(prompt: str, allowed: set[str]) -> str:
    while True:
        value = input(prompt).strip().lower()
        if value in allowed:
            return value
        print(f"choose one of: {', '.join(sorted(allowed))}")


def _print_interrupt(payload: dict) -> None:
    kind = payload.get("type")
    if kind == "research_no_sources":
        print("\nNo verified sources.")
        for w in payload.get("warnings") or []:
            print(f"- warning: {w}")
        return
    if kind == "approval_required":
        print("\nDraft:\n")
        print(payload.get("draft") or "")
        issues = payload.get("issues") or []
        if issues:
            print("\nGuardrail issues:")
            for issue in issues:
                print(f"- {issue}")


async def _run() -> int:
    parser = argparse.ArgumentParser(description="Run research_post workflow (FAKE publisher only).")
    parser.add_argument("topic", help="Topic for the post")
    parser.add_argument("--user-id", default=None, help="User id (defaults to DEFAULT_USER_ID)")
    parser.add_argument("--thread-id", default=None, help="Resume an existing thread id")
    parser.add_argument("--db", default="chat_history.db", help="SQLite checkpoint DB path")
    parser.add_argument("--memory-db", default="memory.db", help="SQLite memory DB path")
    args = parser.parse_args()

    settings = get_settings()
    user_id = resolve_user_id(args.user_id, settings)
    topic = args.topic.strip()
    if not topic:
        raise ValueError("topic must not be empty")
    thread_id = (args.thread_id or uuid4().hex).strip()
    if not thread_id:
        raise ValueError("thread_id must not be empty")

    config = workflow_trace_config(thread_id=thread_id, user_id=user_id, settings=settings)
    publisher = FakePublisher()  # FAKE publisher only; no real posting
    llm = make_llm_for_role("writer", settings=settings)
    research_model = make_llm_for_role("research", settings=settings)

    def research_llm(state, config=None):
        from langchain_core.messages import HumanMessage, SystemMessage

        from research_post.workflow.chat_graph import message_text
        sources = state.get("sources") or []
        urls = ", ".join(s["url"] for s in sources[:5])
        msg = (
            f"Topic: {state['topic']}\nSources found: {len(sources)}\n"
            f"Allowed source URLs: {urls}\n"
            "Reply with SEARCH or with ENOUGH|<short summary using only allowed URLs>."
        )
        try:
            resp = research_model.invoke([
                SystemMessage(content="You decide if research has enough verified sources. Never invent URLs."),
                HumanMessage(content=msg),
            ], config=config)
        except TypeError:
            resp = research_model.invoke([
                SystemMessage(content="You decide if research has enough verified sources. Never invent URLs."),
                HumanMessage(content=msg),
            ])
        text = message_text(resp).strip()
        if text.upper().startswith("ENOUGH") and sources:
            summary = text.split("|", 1)[1].strip() if "|" in text else "Summary based on verified sources."
            return ("enough", summary)
        return ("search", None)

    print(f"thread_id={thread_id}")
    print(f"user_id={user_id}")
    print("publisher=FakePublisher (no real posting)")

    async with AsyncSqliteSaver.from_conn_string(str(Path(args.db))) as saver:
        await saver.setup()
        graph = build_workflow_graph(
            checkpointer=saver,
            llm=llm,
            publisher=publisher,
            memory_store=SqliteMemoryStore(args.memory_db),
            research_llm=research_llm,
        )
        with bind_trace_context(user_id=user_id, session_id=thread_id):
            state = await graph.aget_state(config)
            stream_input: Any
            if state.next:
                print("Resuming existing thread...")
                interrupt_payload = (state.tasks[0].interrupts[0].value if state.tasks and state.tasks[0].interrupts else {})
                _print_interrupt(interrupt_payload if isinstance(interrupt_payload, dict) else {})
                stream_input = Command(resume=_decision_for_interrupt(interrupt_payload))
            else:
                stream_input = initial_workflow_state(
                    user_id=user_id,
                    topic=topic,
                    research_config={"enabled_sources": [name for name, on in [("tavily", settings.tavily_enabled), ("hn", settings.hn_enabled), ("devto", settings.devto_enabled)] if on]},
                )

            while True:
                interrupted: dict | None = None
                async for chunk in graph.astream(stream_input, config, stream_mode="updates"):
                    if "__interrupt__" in chunk:
                        payload = chunk["__interrupt__"][0].value
                        interrupted = payload if isinstance(payload, dict) else {"value": payload}
                        _print_interrupt(interrupted)
                if interrupted is None:
                    break
                stream_input = Command(resume=_decision_for_interrupt(interrupted))

        final = await graph.aget_state(config)
        values = final.values
        research = values.get("research") or {}
        print("\n== Result ==")
        print(f"status={values.get('status')}")
        if research:
            print(f"research_status={research.get('status')}")
            print(f"sources={[s.get('url') for s in research.get('sources', [])]}")
            for w in research.get("warnings") or []:
                print(f"- warning: {w}")
            for f in research.get("failed_sources") or []:
                print(f"- failed_source: {f}")
        print(f"publish={values.get('publish')}")
        if values.get("error"):
            print(f"error={values.get('error')}")
    return 0


def _decision_for_interrupt(payload: object) -> dict:
    data = payload if isinstance(payload, dict) else {}
    kind = data.get("type")
    if kind == "research_no_sources":
        choice = _prompt_choice("No verified sources. Choose [fail/continue]: ", {"fail", "continue"})
        return {"choice": choice}
    if kind == "approval_required":
        choice = _prompt_choice("Decision [approve/edit/reject]: ", {"approve", "edit", "reject"})
        if choice == "approve":
            return {"decision": "approved"}
        if choice == "reject":
            feedback = input("Rejection feedback: ").strip() or "rejected"
            return {"decision": "rejected", "feedback": feedback}
        edited = input("Edited draft (single line; leave empty to cancel edit): ").strip()
        if not edited:
            return {"decision": "rejected", "feedback": "edit cancelled"}
        feedback = input("Edit feedback (optional): ").strip()
        return {"decision": "edit", "edited_draft": edited, "feedback": feedback or None}
    return {"decision": "rejected", "feedback": "unknown interrupt"}


def main() -> None:
    try:
        raise SystemExit(asyncio.run(_run()))
    finally:
        flush_tracing(get_settings())


if __name__ == "__main__":
    main()
