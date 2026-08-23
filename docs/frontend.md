# Stage 4: Frontend — `app.py`

A Streamlit chat UI over `retrieval.ask()`. Deliberately minimal - no auth, no
rate limiting, no persistence beyond what `retrieval.py` already provides.
This is a personal/local tool, not a public deployment, and the code reflects
that on purpose.

## Run it

```
streamlit run app.py
```

## How it's structured

All the actual logic - agent, retriever, tool, memory, middleware - lives in
`retrieval.py`. `app.py` only renders the chat and wires session state; it
imports `ask`, `build_agent`, and the `Answer` type and does nothing else
RAG-related.

## Two things that are easy to get wrong with Streamlit

**The agent is built once per server process, not per interaction.**
Streamlit reruns the entire script top-to-bottom on every user interaction
(every message sent, every button click). Building the agent inline would
reconstruct the OpenAI client and the retriever on every keystroke.
`get_agent()` is wrapped in `@st.cache_resource`, so there's one agent
instance shared across all sessions; different browser sessions stay
independent because each passes its own `thread_id` to `ask()`.

**"New conversation" has to reset two separate things.** There are two
independent stores of conversation state:

1. The visible transcript, in `st.session_state.messages` - just for
   rendering.
2. The agent's own memory, inside its `InMemorySaver` checkpointer, keyed by
   `thread_id`.

Clearing only the transcript would leave the agent still remembering
everything under the old `thread_id` - the screen would go blank, but a new
question could still reference "what we talked about earlier" from a
conversation the user can no longer see. `_new_conversation()` clears the
transcript **and** rotates `thread_id` (a fresh `uuid4()`) so both reset
together.

## What's rendered

- Standard `st.chat_message` / `st.chat_input` - Streamlit's native chat
  primitives, not the third-party `streamlit-chat` package (which is in
  `pyproject.toml` from initial scaffolding but is unused and can be dropped).
- Each assistant answer gets a collapsed **"N sources"** `st.expander` listing
  the doc pages used, built from `Answer.titles` - the same
  `content_and_artifact` data described in [retrieval.md](retrieval.md).
- A failed turn shows `st.error` and is **not** appended to
  `session_state.messages` - a crash shouldn't become permanent, misleading
  scrollback in the transcript.
- The sidebar shows the active model, index name, and top-k, and has the
  "New conversation" button.

## Known gaps (acceptable for this project's scope)

- **No streaming.** The full answer appears at once behind a spinner, rather
  than token-by-token. `agent.stream(stream_mode="messages")` piped into
  `st.write_stream` is the upgrade path if this matters later.
- **No auth or multi-user isolation** beyond the per-browser `thread_id`.
  Fine for local/single-user use; not suitable as-is for a public deployment.
- **Agent memory doesn't survive a restart** - `InMemorySaver` is in-process
  only. A durable checkpointer (e.g. SQLite-backed) would be needed for
  memory to persist across app restarts.

None of these were bugs - they're scope decisions, listed here so they don't
get mistaken for oversights later.
