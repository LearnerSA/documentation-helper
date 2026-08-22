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
