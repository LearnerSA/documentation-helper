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
