import httpx
import pytest
from httpx import ASGITransport
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from research_post.interfaces.api import app
from research_post.workflow.chat_graph import build_graph
from tests.conftest import FakeLLM


@pytest.mark.asyncio
async def test_api_endpoints(graph_env):
    graph, saver = graph_env
    app.state.graph = graph
    app.state.checkpointer = saver

    transport = ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        created = await client.post("/threads")
        assert created.status_code == 200
        thread_id = created.json()["thread_id"]

        response = await client.post(
            f"/threads/{thread_id}/messages", json={"text": "hello"}
        )
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert 'event: token\ndata: "echo: hello"\n\n' in response.text

        messages = await client.get(f"/threads/{thread_id}/messages")
        assert messages.status_code == 200
        assert [m["content"] for m in messages.json()["messages"]] == [
            "hello",
            "echo: hello",
        ]

        titled = await client.post(
            f"/threads/{thread_id}/messages",
            json={"text": "Explain LangGraph checkpointer"},
        )
        assert "event: title\n" in titled.text

        threads = await client.get("/threads")
        assert threads.json()["thread_ids"] == [thread_id]
        assert thread_id in threads.json()["titles"]

        empty = await client.post(f"/threads/{thread_id}/messages", json={"text": "  "})
        assert empty.status_code == 400


async def test_sse_preserves_markdown_newlines(graph_env):
    markdown = "Intro:\n\n| A | B |\n|---|---|\n| 1 | 2 |"

    class MarkdownLLM(FakeLLM):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            return ChatResult(
                generations=[ChatGeneration(message=AIMessage(content=markdown))]
            )

    _, saver = graph_env
    app.state.graph = build_graph(saver, llm=MarkdownLLM())
    app.state.checkpointer = saver

    async with httpx.AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.post("/threads/md/messages", json={"text": "table"})
        assert f'event: token\ndata: "{markdown.replace(chr(10), "\\n")}"\n\n' in response.text
