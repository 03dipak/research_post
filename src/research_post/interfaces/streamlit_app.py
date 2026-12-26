import json

import httpx
import streamlit as st

from research_post.config import get_settings

API_BASE = get_settings().api_base_url


def _api_client() -> httpx.Client:
    return httpx.Client(base_url=API_BASE, timeout=120.0)


def _new_thread() -> str:
    with _api_client() as client:
        response = client.post("/threads")
        response.raise_for_status()
        return response.json()["thread_id"]


def _list_threads() -> tuple[list[str], dict[str, str]]:
    with _api_client() as client:
        response = client.get("/threads")
        response.raise_for_status()
        payload = response.json()
        return payload["thread_ids"], payload.get("titles", {})


def _load_messages(thread_id: str) -> list[dict]:
    with _api_client() as client:
        response = client.get(f"/threads/{thread_id}/messages")
        response.raise_for_status()
        return response.json()["messages"]


def _stream_reply(thread_id: str, text: str, placeholder, status) -> tuple[str, str | None]:
    reply = ""
    title = None
    event = "token"
    last_update = 0
    with (
        _api_client() as client,
        client.stream("POST", f"/threads/{thread_id}/messages", json={"text": text}) as response,
    ):
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
                continue
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            payload = json.loads(data)
            if event == "title":
                title = payload
                status.update(label=f"Title: {title}", state="running")
                continue
            reply += payload
            placeholder.markdown(reply)
            if reply and len(reply) - last_update >= 40:
                status.update(
                    label=f"Streaming reply ({len(reply)} chars)...", state="running"
                )
                last_update = len(reply)
    return reply, title


def main() -> None:
    st.set_page_config(page_title="Research Post Chat", layout="wide")
    st.title("Research Post Chat")

    if "thread_id" not in st.session_state:
        st.session_state.thread_id = _new_thread()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "titles" not in st.session_state:
        st.session_state.titles = {}

    with st.sidebar:
        if st.button("New chat", use_container_width=True):
            st.session_state.thread_id = _new_thread()
            st.session_state.messages = []
            st.rerun()

        st.subheader("Conversations")
        try:
            threads, titles = _list_threads()
            st.session_state.titles.update(titles)
        except httpx.HTTPError as exc:
            st.error(f"Cannot reach API: {exc}")
            threads = []
        for thread_id in threads:
            label = st.session_state.titles.get(thread_id, thread_id[:8])
            if st.button(label, key=thread_id, use_container_width=True):
                st.session_state.thread_id = thread_id
                st.session_state.messages = _load_messages(thread_id)
                st.rerun()

    for msg in st.session_state.messages:
        with st.chat_message(msg["type"]):
            st.markdown(msg["content"])

    prompt = st.chat_input("Ask something...")
    if prompt:
        st.session_state.messages.append({"type": "human", "content": prompt})
        with st.chat_message("human"):
            st.markdown(prompt)
        with st.chat_message("ai"):
            placeholder = st.empty()
            with st.status("Connecting to API...", expanded=False) as status:
                try:
                    status.update(label="Generating reply...", state="running")
                    reply, title = _stream_reply(
                        st.session_state.thread_id, prompt, placeholder, status
                    )
                except httpx.HTTPError as exc:
                    status.update(label="Request failed", state="error")
                    st.error(f"Request failed: {exc}")
                    reply, title = "", None
                else:
                    status.update(label="Reply ready", state="complete")
            if reply:
                st.session_state.messages.append({"type": "ai", "content": reply})
            if title:
                st.session_state.titles[st.session_state.thread_id] = title
                st.rerun()


if __name__ == "__main__":
    main()
