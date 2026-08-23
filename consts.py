"""Shared constants for the Polars documentation helper."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# Pinecone index that holds the embedded Polars documentation.
INDEX_NAME: str = os.environ.get("INDEX_NAME", "library-doc-index")

# Embedding model + its vector width (must match the Pinecone index dimension).
EMBEDDING_MODEL: str = "text-embedding-3-small"
EMBEDDING_DIMENSION: int = 1536

# Root of the documentation site we ingest.
DOCS_ROOT_URL: str = "https://docs.pola.rs/"

# Polars publishes sitemaps, so the URL list is free - no Tavily Map credits.
# The API reference lives under its own sitemap, separate from the user guide.
SITEMAP_URLS: list[str] = [
    "https://docs.pola.rs/sitemap.xml",
    "https://docs.pola.rs/api/python/stable/sitemap.xml",
]

# Where the scrape stage parks its output for the ingest stage to pick up.
# This is durable, not a cache: re-creating it costs Tavily credits.
DATA_DIR: Path = Path("data")
URLS_FILE: Path = DATA_DIR / "polars_urls.json"
DOCS_FILE: Path = DATA_DIR / "polars_docs.jsonl"

# Records the settings the last ingest actually ran with, so a change below can
# be detected and the index wiped instead of silently accumulating orphans.
INGEST_STATE_FILE: Path = DATA_DIR / "ingest_state.json"

# --- Ingest shaping ---------------------------------------------------------
# EVERY value in this block feeds INGEST_FINGERPRINT. Change any of them and
# the next `python ingest.py` wipes the index before rewriting it, because the
# chunk ids it generates will no longer line up with the ones already stored.

CHUNK_SIZE: int = 2000
CHUNK_OVERLAP: int = 200
# Markdown-aware separators: headings first, then paragraphs, then lines.
CHUNK_SEPARATORS: list[str] = ["\n## ", "\n### ", "\n#### ", "\n\n", "\n", " ", ""]

# Pages shorter than this are navigation stubs / redirects - not worth a vector.
MIN_PAGE_CHARS: int = 200

# A page H1 further in than this is real content, not a nav preamble.
MAX_CHROME_CHARS: int = 3000

# Bump this by hand if _chunk_id's formula ever changes - old ids would
# otherwise never be regenerated, and every existing vector would orphan.
CHUNK_ID_SCHEME: str = "v1"

# --- Retrieval --------------------------------------------------------------
# Nothing below affects ingestion, so changing it never needs a re-ingest.

# Answering model. gpt-4.1-mini is cheap, fast and good at tool calling; swap
# for "gpt-5-mini" or "gpt-4.1" if answers need more depth (the gpt-5 family
# restricts some sampling params, so drop CHAT_TEMPERATURE if you switch).
CHAT_MODEL: str = "gpt-4.1-mini"
CHAT_TEMPERATURE: float = 0.0

# Chunks pulled per search. Chunks are ~2000 chars, so 6 is ~12k chars of
# context - generous without crowding out the model's own reasoning.
SEARCH_K: int = 6

# Retriever strategy. "similarity" is plain top-k. The alternatives are worth
# knowing about because switching is a one-line change:
#   "mmr"                        - diversifies results, useful when top-k keeps
#                                  returning near-identical API stubs
#   "similarity_score_threshold" - drops weak matches, so an off-topic question
#                                  returns nothing instead of six bad chunks
#                                  (needs score_threshold in search_kwargs)
SEARCH_TYPE: str = "similarity"

# Each search puts ~6 chunks (~3k tokens) of documentation into the thread, and
# those tool results are replayed on every later turn: a five-question session
# grew from 3.6k to 26.1k tokens purely on stale retrievals. Once the thread
# passes CONTEXT_TRIGGER tokens, all but the newest CONTEXT_KEEP tool results
# are replaced with a placeholder. The recent ones stay so follow-ups like
# "what about a left join?" still have their context.
CONTEXT_TRIGGER: int = 12_000
CONTEXT_KEEP: int = 2

# Ceiling on searches per question. The agent sometimes re-searches with barely
# different wording, which costs tokens and drags unrelated pages into the
# citation list without improving the answer.
MAX_SEARCHES_PER_RUN: int = 3
