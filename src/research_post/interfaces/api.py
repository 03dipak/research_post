import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel

from research_post.config import get_settings
from research_post.services.chat_titles import ensure_titles_table, get_titles, maybe_generate_title
from research_post.workflow.chat_graph import (
    build_graph,
    list_thread_ids,
    load_messages,
    message_text,
    stream_reply,
)


class MessageRequest(BaseModel):
    text: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.sqlite_db_path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(settings.sqlite_db_path)) as saver:
        await saver.setup()
        await ensure_titles_table(saver.conn)
        app.state.checkpointer = saver
        app.state.graph = build_graph(saver)
        yield


app = FastAPI(title="research-post", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/threads")
async def create_thread() -> dict:
    return {"thread_id": uuid4().hex}


@app.get("/threads")
async def get_threads() -> dict:
    saver = app.state.checkpointer
    return {
        "thread_ids": await list_thread_ids(saver),
        "titles": await get_titles(saver.conn),
    }


@app.get("/threads/{thread_id}/messages")
async def get_messages(thread_id: str) -> dict:
    messages = await load_messages(app.state.graph, thread_id)
    return {
        "messages": [
            {"type": msg.type, "content": message_text(msg)} for msg in messages
        ]
    }


@app.post("/threads/{thread_id}/messages")
async def post_message(thread_id: str, request: MessageRequest) -> StreamingResponse:
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Message text must not be empty")

    async def events() -> AsyncIterator[str]:
        async for delta in stream_reply(app.state.graph, thread_id, text):
            yield f"event: token\ndata: {json.dumps(delta)}\n\n"
        title = await maybe_generate_title(app.state.checkpointer.conn, thread_id, text)
        if title:
            yield f"event: title\ndata: {json.dumps(title)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


def main() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "research_post.interfaces.api:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )


if __name__ == "__main__":
    main()
