# Stage 3: Retrieval — `retrieval.py`

An agentic RAG loop: a tool-calling LLM decides when to search the Pinecone
index, reads what comes back, and answers - or searches again with different
wording. This is the core of the project; `app.py` is a thin UI shell around
`ask()`.

## Why "agentic" and not a fixed pipeline

A naive RAG pipeline is `retrieve(query) -> generate(context)` - one search,
always, on the literal query text. Here, the model is a controller in a loop
(built with `langchain.agents.create_agent`, which compiles to a LangGraph
graph):

```
__start__ -> model -> [tool call limit check] -> tools -> model -> ... -> __end__
```

The model decides whether to call the search tool, what to search for (which
may not be the user's literal words), whether one search was enough, and when
to stop. This is strictly more capable than a fixed pipeline, but it's also
the direct cause of several bugs documented in [ERRORS.md](ERRORS.md) - a
fixed pipeline has no query-rewriting step to get wrong, and no loop for
context to accumulate across.

## The `content_and_artifact` pattern

The search tool is declared with `response_format="content_and_artifact"`:

```python
@tool(response_format="content_and_artifact")
def search_polars_docs(query: str) -> tuple[str, list[Document]]:
    ...
    return body, documents   # body -> model's prompt; documents -> app only
```

`body` (formatted text) is what the LLM reads and reasons over. `documents`
(the actual `Document` objects, with full metadata) ride along on the
`ToolMessage.artifact` field and **never enter the prompt**.

This is what makes citations trustworthy: `Answer.sources` and `Answer.titles`
are built by reading `artifact` off the tool messages after the fact
(`_artifacts_from()`), not by parsing the model's prose for URLs. The model
can't cite a page it never actually retrieved, and the app never has to trust
the model's self-report of what it looked at.

## The retriever, not `similarity_search`

`get_retriever()` wraps the Pinecone store with `.as_retriever(...)` rather
than calling `vectorstore.similarity_search()` directly. This is not a style
choice: `BaseRetriever.invoke()` runs through LangChain's callback manager,
emitting `on_retriever_start` / `on_retriever_end`, which is what makes each
search show up as its own span in LangSmith with the query and every document
it returned. `similarity_search()` emits nothing - retrieval would be
invisible in the trace, and a bad answer would give no way to tell whether
retrieval or generation was at fault.

`SEARCH_TYPE` in `consts.py` controls the strategy, one line to change:

- `similarity` (default) - plain top-k
- `mmr` - diversifies results; worth trying given the corpus now includes
  1,518 near-identical auto-generated API stub pages
- `similarity_score_threshold` - drops weak matches entirely, so an
  off-topic question returns nothing instead of six irrelevant chunks

## Memory, and the bugs that came with it

`build_agent(memory=True)` attaches an `InMemorySaver` checkpointer keyed by
`thread_id`, so follow-up questions ("what about a left join?") keep context.
This surfaced two real bugs, both fixed:

1. **Deserialized artifacts crashed on the second turn.**
   `ToolMessage.artifact` is typed `Any`, so LangGraph's checkpoint serializer
   has no schema to restore it with, and hands back plain `dict`s instead of
   `Document` objects on replay. `_as_document()` now accepts either shape.
2. **Sources accumulated across the whole conversation, not just the current
   turn.** `_artifacts_from()` was walking the full message history; by
   question five, answer sources included documents from questions one
   through four. Fixed by `_current_turn()`, which slices the message list
   back to the most recent `HumanMessage` before extracting artifacts.

Full diagnosis: [ERRORS.md](ERRORS.md#7-checkpointed-conversation-crash-on-the-second-turn).

## Context growth and repeated searches

A live 5-question session was measured growing 3.6K → 9.1K → 14.3K → 20.2K →
26.1K tokens - each search injects ~6 chunks (~3K tokens) of documentation
into the thread, and every earlier tool result gets replayed on every later
turn. Two `langchain.agents.middleware` pieces address this, attached in
`build_agent()`:

- **`ContextEditingMiddleware` + `ClearToolUsesEdit`** - once the thread
  passes `CONTEXT_TRIGGER` tokens (12,000), all but the newest
  `CONTEXT_KEEP` (2) tool results are replaced with a placeholder. The
  library default (`trigger=100_000`) would never have fired at this
  conversation's scale.
- **`ToolCallLimitMiddleware`** - hard caps searches per question at
  `MAX_SEARCHES_PER_RUN` (3). The agent was observed re-searching with
  barely-different wording, which both wastes tokens and drags unrelated
  pages into the citation list.

Both are tunable in `consts.py` without touching `retrieval.py`.

## Query rewriting pulled in the wrong pages

Asking "How do I perform a self join in polars?" returned sources including
`polars.groups` and `polars.datatypes.Object` - clearly wrong. Querying the
retriever directly with the exact same question showed the correct page
(`user-guide/transformations/joins`) ranked **first** - so the retriever and
the embeddings were never the problem. The agent had rewritten the query into
something like an API name before searching, and the union of multiple
searches' results all landed in the source list.

Fixed in the system prompt: search with the user's own wording first (it's
usually already close to how the docs phrase things), and only reformulate -
meaningfully, not with near-duplicate wording - if the first search
genuinely misses. Full writeup:
[ERRORS.md](ERRORS.md#9-agent-query-rewriting-pulled-in-off-topic-sources).

## Usage

```
python retrieval.py "how do I join two dataframes in polars?"
python retrieval.py                          # interactive REPL, memory on
python retrieval.py "..." --show-chunks      # also print the retrieved chunks
python retrieval.py "..." --k 10             # more chunks per search
python retrieval.py "..." --search-type mmr  # diversified retrieval
python retrieval.py "..." --model gpt-4.1    # a deeper model
```

From Python - this is the interface `app.py` uses:

```python
from retrieval import ask

answer = ask("how do I do a left join in polars?")
answer.answer   # the text
answer.sources  # ['https://docs.pola.rs/...', ...]
answer.titles   # [('Joins', 'https://...'), ...] - cleaned, UI-ready
```

`--show-chunks` is the first thing to reach for when an answer looks wrong -
it tells you whether the problem was retrieval (wrong chunks came back) or
generation (right chunks, bad answer).

## Model choice

`CHAT_MODEL = "gpt-4.1-mini"` (in `consts.py`) - cheap, fast, reliable at tool
calling, and has no restrictions on `temperature` (set to `0.0` for
consistency). The `gpt-5` family was checked and is available on the account,
but restricts some sampling params, so switching to it means also dropping
`CHAT_TEMPERATURE`.

## LangSmith tracing

`.env` has `LANGSMITH_TRACING=true`, so every run is traced to the project
named in `LANGSMITH_PROJECT`. Because retrieval goes through a proper
`Retriever` (see above), the trace shows a distinct Retriever span nested
under the agent's tool call, with the query and every document it returned -
this is the view to check first when an answer looks wrong.
