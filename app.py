"""Streamlit chat UI for the Polars documentation helper.

A thin shell over retrieval.ask() - the agent, retrieval and memory all live in
retrieval.py, so this file only handles rendering and session wiring.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st

from consts import CHAT_MODEL, INDEX_NAME, SEARCH_K
from retrieval import Answer, ask, build_agent

st.set_page_config(
    page_title="Polars Docs Helper",
    page_icon="🐻‍❄️",
    layout="centered",
)

GREETING = (
    "Ask me anything about Polars - joins, expressions, lazy frames, IO. "
    "I answer from the official docs and link the pages I used."
)


@st.cache_resource(show_spinner=False)
def get_agent() -> Any:
    """One agent for the whole server.

    Streamlit reruns this script top to bottom on every interaction, so
    building the agent inline would rebuild the model client and retriever on
    each keystroke. cache_resource keeps a single instance; conversations stay
    separate because each browser session passes its own thread_id.
    """
    return build_agent(memory=True)


def _new_conversation() -> None:
    """Reset both halves of the state.

    The visible transcript lives here in session_state, but the agent's own
    memory lives in its checkpointer keyed by thread_id. Clearing only the
    transcript would leave the agent still remembering the old thread, so the
    thread_id has to be rotated too.
    """
    st.session_state.messages = []
    st.session_state.thread_id = str(uuid.uuid4())


if "messages" not in st.session_state:
    _new_conversation()


def render_sources(sources: list[tuple[str, str]]) -> None:
    if not sources:
        return
    with st.expander(f"{len(sources)} source{'s' if len(sources) > 1 else ''}"):
        for title, url in sources:
            st.markdown(f"- [{title}]({url})")


# --- sidebar ----------------------------------------------------------------

with st.sidebar:
    st.subheader("Polars Docs Helper")
    st.caption(f"model `{CHAT_MODEL}`  \nindex `{INDEX_NAME}`  \ntop-k `{SEARCH_K}`")
    st.button("New conversation", on_click=_new_conversation, use_container_width=True)

# --- transcript -------------------------------------------------------------

st.title("🐻‍❄️ Polars Docs Helper")

if not st.session_state.messages:
    st.info(GREETING)

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources(message.get("sources", []))

# --- new question -----------------------------------------------------------

if question := st.chat_input("Ask about Polars..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the docs..."):
                answer: Answer = ask(
                    question,
                    agent=get_agent(),
                    thread_id=st.session_state.thread_id,
                )
            st.markdown(answer.answer)
            render_sources(answer.titles)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer.answer,
                    "sources": answer.titles,
                }
            )
        except Exception as exc:  # noqa: BLE001 - a bad turn must not kill the app
            st.error(f"That question failed: {exc}")
            # Not appended to messages: a failed turn should not become part of
            # the transcript the user scrolls back through.
