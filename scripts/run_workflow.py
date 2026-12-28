from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import tempfile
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
    observe_root_run,
    resolve_user_id,
    workflow_trace_config,
)
from research_post.research.graph import summarize_source_reports
from research_post.services.publishing import FakePublisher
from research_post.workflow.graph import build_workflow_graph
from research_post.workflow.state import initial_workflow_state

_CURRENT_THREAD_ID: str | None = None


def _prompt_choice(prompt: str, allowed: set[str]) -> str:
    while True:
        try:
            value = input(prompt).strip().lower()
        except EOFError:
            print()
            continue
        if value in allowed:
            return value
        print(f"choose one of: {', '.join(sorted(allowed))}")


def _print_research(values: dict) -> None:
    research = values.get("research") or {}
    if not research:
        print("\nResearch: not run")
        return
    print("\nResearch:")
    print(f"- status: {research.get('status')}")
    print(f"- sources: {[s.get('url') for s in research.get('sources', [])]}")
    reports = summarize_source_reports(
        research.get("enabled_sources") or [], research.get("source_reports") or []
    )
    for report in reports:
        line = f"- source {report['source']}: {report['status']} (count={report['count']})"
        if report["error"]:
            line += f" error={report['error']}"
        print(line)
    print(f"- warnings: {research.get('warnings') or []}")
    print(f"- failed_sources: {research.get('failed_sources') or []}")


def _print_research_once(values: dict, printed: bool) -> bool:
    if printed:
        return True
    _print_research(values)
    return True


def _edit_in_editor(initial_text: str) -> str | None:
    editor = os.environ.get("EDITOR") or "nano"
    fd, path = tempfile.mkstemp(prefix="research_post_draft_", suffix=".md")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(initial_text)
        before = Path(path).read_text(encoding="utf-8")
        subprocess.run([editor, path], check=False)
        after = Path(path).read_text(encoding="utf-8")
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    if after == before:
        return None
    stripped = after.strip()
    if not stripped:
        return None
    return after.rstrip()


def _print_interrupt(payload: dict) -> None:
    kind = payload.get("type")
    if kind == "research_no_sources":
        print("\nNo verified sources.")
        for w in payload.get("warnings") or []:
            print(f"- warning: {w}")
        return
    if kind == "angle_choice":
        print("\nOutline angles:")
        for i, angle in enumerate(payload.get("angles") or []):
            print(f"[{i}] {angle.get('title')}")
            print(f"    rationale: {angle.get('rationale')}")
            print(f"    sources: {angle.get('source_urls')}")
        issues = payload.get("issues") or []
        if issues:
            print("Issues:")
            for issue in issues:
                print(f"- {issue}")
        feedback = payload.get("feedback")
        if feedback:
            print(f"Previous feedback: {feedback}")
        return
    if kind == "approval_required":
        print("\nDraft:\n")
        print(payload.get("draft") or "")
        issues = payload.get("issues") or []
        if issues:
            print("\nGuardrail issues:")
            for issue in issues:
                print(f"- {issue}")
        rejected = payload.get("rejected_edit")
        if rejected:
            print("\nRejected edit:\n")
            print(rejected)
        print("\nSources for this draft:")
        sources = payload.get("sources") or []
        if not sources:
            print("- (none)")
        for source in sources:
            print(f"- {source.get('url')} | {source.get('title')}")
            print(f"  text: {source.get('text')}")
        print("\nClaims and source text:")
        claims = payload.get("claims") or []
        if not claims:
            print("- (none)")
        for item in claims:
            print(f"- claim: {item.get('claim')}")
            matched = item.get("sources") or []
            if not matched:
                print("  source: (no matching source text)")
            for source in matched:
                print(f"  source {source.get('url')}: {source.get('text')}")
        review = payload.get("review") or {}
        print("\nReviewer verdict:")
        print(f"- passed: {review.get('passed')}")
        print(f"- summary: {review.get('summary')}")
        print(f"- issues: {review.get('issues') or []}")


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
    global _CURRENT_THREAD_ID
    _CURRENT_THREAD_ID = thread_id

    config = workflow_trace_config(thread_id=thread_id, user_id=user_id, settings=settings)
    publisher = FakePublisher()  # FAKE publisher only; no real posting
    llm = make_llm_for_role("writer", settings=settings)
    outline_llm = make_llm_for_role("outline", settings=settings)
    reviewer_llm = make_llm_for_role("reviewer", settings=settings)
    guardrail_llm = make_llm_for_role("guardrail", settings=settings)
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
    print(f"resume_command=uv run python scripts/run_workflow.py \"{topic}\" --user-id {user_id} --thread-id {thread_id}")

    async with AsyncSqliteSaver.from_conn_string(str(Path(args.db))) as saver:
        await saver.setup()
        graph = build_workflow_graph(
            checkpointer=saver,
            llm=llm,
            publisher=publisher,
            memory_store=SqliteMemoryStore(args.memory_db),
            research_llm=research_llm,
            outline_llm=outline_llm,
            reviewer_llm=reviewer_llm,
            guardrail_llm=guardrail_llm,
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

            research_printed = False
            while True:
                interrupted: dict | None = None
                with observe_root_run(name="workflow.run", settings=settings, user_id=user_id, session_id=thread_id, metadata={"component": "workflow"}):
                    async for chunk in graph.astream(stream_input, config, stream_mode="updates"):
                        if "__interrupt__" in chunk:
                            payload = chunk["__interrupt__"][0].value
                            interrupted = payload if isinstance(payload, dict) else {"value": payload}
                            current = await graph.aget_state(config)
                            research_printed = _print_research_once(current.values, research_printed)
                            _print_interrupt(interrupted)
                if interrupted is None:
                    break
                stream_input = Command(resume=_decision_for_interrupt(interrupted))

        final = await graph.aget_state(config)
        values = final.values
        research_printed = _print_research_once(values, research_printed)
        print("\n== Result ==")
        print(f"status={values.get('status')}")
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
    if kind == "angle_choice":
        while True:
            choice = _prompt_choice("Angle decision [pick/reject]: ", {"pick", "reject"})
            if choice == "pick":
                angles = data.get("angles") or []
                raw = input(f"Pick angle index [0-{max(0, len(angles) - 1)}]: ").strip()
                try:
                    index = int(raw)
                except ValueError:
                    print("invalid index")
                    continue
                if not (0 <= index < len(angles)):
                    print("invalid index")
                    continue
                experience = input("Your own experience (optional, one line): ").strip()
                decision = {"decision": "accept", "angle_index": index}
                if experience:
                    decision["experience"] = experience
                return decision
            feedback = input("Feedback for outline (required): ").strip()
            if not feedback:
                print("feedback required")
                continue
            return {"decision": "reject_all", "feedback": feedback}
    if kind == "approval_required":
        allowed = {"edit", "reject"}
        if data.get("can_approve", True):
            allowed.add("approve")
        if data.get("can_recheck"):
            allowed.add("recheck")
        order = [choice for choice in ("approve", "edit", "reject", "recheck") if choice in allowed]
        while True:
            choice = _prompt_choice(f"Decision [{'/'.join(order)}]: ", allowed)
            if choice == "approve":
                return {"decision": "approved"}
            if choice == "reject":
                feedback = input("Rejection feedback: ").strip() or "rejected"
                return {"decision": "rejected", "feedback": feedback}
            if choice == "recheck":
                return {"decision": "recheck"}
            edited = _edit_in_editor(str(data.get("draft") or ""))
            if edited is None:
                print("Edit cancelled (unchanged or empty).")
                continue
            feedback = input("Edit feedback (optional): ").strip()
            return {"decision": "edit", "edited_draft": edited, "feedback": feedback or None}
    return {"decision": "rejected", "feedback": "unknown interrupt"}


def main() -> None:
    thread_id = None
    try:
        # peek thread id for clean Ctrl+C message
        import sys
        for i, arg in enumerate(sys.argv):
            if arg == "--thread-id" and i + 1 < len(sys.argv):
                thread_id = sys.argv[i + 1]
        raise SystemExit(asyncio.run(_run()))
    except KeyboardInterrupt:
        if thread_id:
            print(f"\nInterrupted. Resume with: uv run python scripts/run_workflow.py \"<topic>\" --thread-id {thread_id}")
        else:
            print("\nInterrupted. Resume with the same --thread-id shown above.")
        raise SystemExit(130)
    finally:
        flush_tracing(get_settings())


if __name__ == "__main__":
    main()
