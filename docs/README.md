# Polars Documentation Helper

An agentic RAG chatbot that answers questions about the [Polars](https://docs.pola.rs/)
Python API, sourced from the official documentation.

This is a learning/personal project, built up in stages. This folder documents
what exists, how the pieces fit, and how to run each one. See also
[`ERRORS.md`](ERRORS.md) for a log of every real failure hit along the way and
how it was diagnosed - useful as a reference even though all of them are fixed.

## Why "agentic" RAG, not a fixed pipeline

A naive RAG pipeline is `retrieve(query) -> generate(context + query)`: one
search, always, using the query as typed. This project is a step past that:
an LLM in a loop decides whether to search, rewrites the query in its own
words, decides whether to search again, and only then answers.

```
 __start__ -> model -> [tool call limit check] -> tools -> model -> ... -> __end__
                  ^                                  |
                  +---------- loops back -------------+
```

That loop is what makes citations non-trivial (the model can search more than
once, or not at all) and why several of the bugs in `ERRORS.md` exist at all -
a fixed pipeline can't reformulate a query badly, or let context balloon
across turns, because it has no loop and no memory to misbehave in.

## Pipeline at a glance

The project is four independent stages, each with its own doc page:

| Stage | File | Doc | Costs money? |
|---|---|---|---|
| 1. Crawl | [`scrape.py`](../scrape.py) | [crawling.md](crawling.md) | Tavily credits |
| 2. Ingest | [`ingest.py`](../ingest.py) | [ingestion.md](ingestion.md) | OpenAI embedding tokens |
| 3. Retrieve + answer | [`retrieval.py`](../retrieval.py) | [retrieval.md](retrieval.md) | OpenAI chat tokens |
| 4. Frontend | [`app.py`](../app.py) | [frontend.md](frontend.md) | (uses stage 3) |

They're separated deliberately: stage 1 is the only one that spends Tavily
credits, so it writes its output to a durable file (`data/polars_docs.jsonl`)
instead of a throwaway cache. Everything downstream re-runs against that file
for cents, as many times as needed while tuning chunk size, the embedding
model, or the retrieval strategy.

```
scrape.py  --(sitemap + Tavily Extract)-->  data/polars_docs.jsonl
                                                    |
ingest.py  --(clean, chunk, embed)-------->  Pinecone index
                                                    |
retrieval.py --(agent + search tool)------->  Answer(text, sources)
                                                    |
app.py     --(Streamlit chat UI)----------->  browser
```

## Repo layout

```
consts.py       shared config for every stage (see "Configuration" below)
logger.py       colored console logging (log_info/success/warning/error/header)
scrape.py       stage 1: discover URLs, extract page content -> data/*.jsonl
ingest.py       stage 2: clean, chunk, embed, upsert -> Pinecone
retrieval.py    stage 3: agent, retriever, tool, CLI/REPL
app.py          stage 4: Streamlit chat frontend
data/           scrape output + ingest state (gitignored, but not disposable -
                regenerating it costs real Tavily credits)
docs/           this documentation
```

## Setup

Requires Python 3.11+, [`uv`](https://docs.astral.sh/uv/), and API keys for
OpenAI, Tavily, and Pinecone in a `.env` file at the repo root:

```
OPENAI_API_KEY=...
TAVILY_API_KEY=...
PINECONE_API_KEY=...
INDEX_NAME=your-pinecone-index-name

# optional, for LangSmith tracing (recommended - see retrieval.md)
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
LANGSMITH_PROJECT=your-project-name
```

Install dependencies:

```
uv sync
```

## Running it, start to finish

```
# 1. Discover URLs for free (site sitemaps), see the credit estimate, stop
uv run python scrape.py --urls-only

# 2. Actually scrape (costs Tavily credits - see crawling.md for the estimate)
uv run python scrape.py

# 3. Chunk, embed, upsert into Pinecone
uv run python ingest.py

# 4a. Try it from the terminal
uv run python retrieval.py "how do I join two dataframes in polars?"
uv run python retrieval.py            # interactive REPL

# 4b. Or launch the chat UI
uv run streamlit run app.py
```

Each stage has its own doc page with the full flag reference, cost model, and
the specific failure modes to watch for - read those before changing defaults
in `consts.py`.

## Configuration

Every tunable lives in [`consts.py`](../consts.py), grouped by which stage
reads it:

- **Shared**: `INDEX_NAME`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSION`,
  `DOCS_ROOT_URL`, `SITEMAP_URLS`, and the `data/` file paths.
- **Ingest shaping**: `CHUNK_SIZE`, `CHUNK_OVERLAP`, `CHUNK_SEPARATORS`,
  `MIN_PAGE_CHARS`, `MAX_CHROME_CHARS`, `CHUNK_ID_SCHEME`. These are
  fingerprinted - see [ingestion.md](ingestion.md#the-orphan-problem) for why
  changing any of them can trigger an automatic index wipe.
- **Retrieval**: `CHAT_MODEL`, `CHAT_TEMPERATURE`, `SEARCH_K`, `SEARCH_TYPE`,
  `CONTEXT_TRIGGER`, `CONTEXT_KEEP`, `MAX_SEARCHES_PER_RUN`. None of these
  affect ingestion, so changing them never needs a re-ingest.

## Status / what's next

Working: crawl, ingest, agentic retrieval with citations, a Streamlit chat UI.

Known simplifications, left as-is deliberately for a personal project:

- No streaming in the UI - answers appear all at once behind a spinner.
  `agent.stream(stream_mode="messages")` + `st.write_stream` is the upgrade.
- No auth, no rate limiting, no multi-user isolation beyond the per-browser
  `thread_id` - fine for local/single-user use, not for a public deployment.
- The agent's memory (`InMemorySaver`) is per-process and lost on restart.
  A durable checkpointer (e.g. SQLite) would be needed for anything longer-
  lived.
- `similarity` search has no relevance floor, so a wildly off-topic question
  still returns 6 chunks; the system prompt is relied on to notice and say so.
  `similarity_score_threshold` (documented in `consts.py`) is the fix if this
  proves unreliable in practice.
