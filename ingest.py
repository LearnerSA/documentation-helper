"""Ingest stage: turn scraped pages into vectors in Pinecone.

Reads the JSONL that ``scrape.py`` produced, cleans and chunks it, embeds the
chunks and upserts them. Nothing here touches Tavily, so re-running is cheap
(cents of OpenAI embedding) and safe to repeat while tuning chunk size, the
splitter, the embedding model or the metadata schema.

Chunk ids are deterministic, so a re-run overwrites the previous vectors
instead of duplicating the corpus.

Usage:
    python ingest.py --dry-run          # chunk and inspect, write nothing
    python ingest.py                    # full ingest into Pinecone
    python ingest.py --limit 50         # ingest only the first 50 pages
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Iterator, Sequence
from urllib.parse import urlparse

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec
from tqdm import tqdm

from consts import DOCS_FILE, EMBEDDING_DIMENSION, EMBEDDING_MODEL, INDEX_NAME
from logger import Colors, log_error, log_header, log_info, log_success, log_warning

load_dotenv()

CHUNK_SIZE = 2000
CHUNK_OVERLAP = 200
# Markdown-aware separators: headings first, then paragraphs, then lines.
CHUNK_SEPARATORS = ["\n## ", "\n### ", "\n#### ", "\n\n", "\n", " ", ""]

# Pages shorter than this are navigation stubs / redirects - not worth a vector.
MIN_PAGE_CHARS = 200

# A page H1 further in than this is real content, not a nav preamble.
MAX_CHROME_CHARS = 3000

# Chunks per Pinecone call, and how many such calls run at once. Embedding is
# the bottleneck (Pinecone parallelises its own upserts inside each call), so
# concurrency here is really a cap on simultaneous OpenAI requests.
UPSERT_BATCH_SIZE = 100
UPSERT_CONCURRENCY = 5


def _batched(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


# ---------------------------------------------------------------------------
# Load + clean
# ---------------------------------------------------------------------------


def _clean_markdown(markdown: str) -> str:
    """Trim the site chrome Tavily picks up on every page.

    Every docs.pola.rs page starts with a "Skip to content" link and the
    in-page anchor list. That boilerplate is identical across pages, so it adds
    nothing but noise to the embeddings. Everything before the page H1 is
    chrome, so drop it when an H1 exists near the top.
    """
    match = re.search(r"^#\s+.+$", markdown, flags=re.MULTILINE)
    if match and match.start() < MAX_CHROME_CHARS:
        markdown = markdown[match.start() :]
    return re.sub(r"\n{3,}", "\n\n", markdown).strip()


def _title_of(url: str, markdown: str) -> str:
    """First markdown H1 if the page has one, otherwise the URL slug."""
    match = re.search(r"^#\s+(.+)$", markdown, flags=re.MULTILINE)
    if match:
        return match.group(1).strip()
    slug = urlparse(url).path.rstrip("/").rsplit("/", 1)[-1]
    return slug.replace("-", " ").replace("_", " ").title() or "Polars docs"


def load_pages(source: Path, limit: int | None) -> list[Document]:
    """Read the scrape output into Documents, cleaning as we go."""
    log_header("Stage 1/3 - Loading scraped pages")

    if not source.exists():
        raise FileNotFoundError(
            f"{source} not found. Run 'python scrape.py' first to create it."
        )

    documents: list[Document] = []
    skipped = 0
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            content = _clean_markdown(record["content"])
            if len(content) < MIN_PAGE_CHARS:
                skipped += 1
                continue
            url = record["url"]
            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": url,
                        "title": _title_of(url, content),
                        "path": urlparse(url).path,
                    },
                )
            )
            if limit and len(documents) >= limit:
                break

    if skipped:
        log_info(f"Skipped {skipped} pages under {MIN_PAGE_CHARS} chars")
    log_success(f"Loaded {len(documents)} pages from {source}")
    return documents


# ---------------------------------------------------------------------------
# Chunk
# ---------------------------------------------------------------------------


def chunk_documents(documents: Sequence[Document]) -> list[Document]:
    log_header("Stage 2/3 - Chunking")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=CHUNK_SEPARATORS,
        add_start_index=True,
    )
    chunks = splitter.split_documents(list(documents))

    # Number the chunks per source so the ids below stay stable across runs.
    counters: dict[str, int] = {}
    for chunk in chunks:
        source = chunk.metadata["source"]
        index = counters.get(source, 0)
        counters[source] = index + 1
        chunk.metadata["chunk"] = index

    log_success(
        f"Split {len(documents)} pages into {len(chunks)} chunks "
        f"(size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})"
    )
    return chunks


# ---------------------------------------------------------------------------
# Embed + upsert
# ---------------------------------------------------------------------------


def ensure_index(index_name: str, dimension: int) -> None:
    """Create the Pinecone serverless index if it does not exist yet."""
    client = Pinecone()
    existing = {index["name"] for index in client.list_indexes()}
    if index_name in existing:
        # A dimension mismatch only surfaces as a confusing error mid-upsert,
        # so fail loudly here instead.
        actual = client.describe_index(index_name).dimension
        if actual != dimension:
            raise ValueError(
                f"Index '{index_name}' has dimension {actual}, but "
                f"{EMBEDDING_MODEL} produces {dimension}-d vectors. "
                f"Point INDEX_NAME at a {dimension}-d index, or change "
                f"EMBEDDING_MODEL in consts.py."
            )
        log_info(f"Pinecone index '{index_name}' already exists (dim={actual})")
        return

    log_warning(f"Index '{index_name}' not found - creating it (dim={dimension})...")
    client.create_index(
        name=index_name,
        dimension=dimension,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
    while not client.describe_index(index_name).status.get("ready", False):
        time.sleep(1)
    log_success(f"Index '{index_name}' is ready")


def _chunk_id(chunk: Document) -> str:
    """Deterministic id so a re-run updates vectors instead of duplicating them."""
    key = f"{chunk.metadata['source']}::{chunk.metadata['chunk']}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


async def upsert_chunks(
    chunks: Sequence[Document],
    index_name: str,
    batch_size: int,
    concurrency: int,
) -> None:
    log_header("Stage 3/3 - Embedding and upserting to Pinecone")

    ensure_index(index_name, EMBEDDING_DIMENSION)

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)
    store = PineconeVectorStore(index_name=index_name, embedding=embeddings)

    batches = list(_batched(chunks, batch_size))
    semaphore = asyncio.Semaphore(concurrency)
    failures: list[tuple[int, Exception]] = []

    async def send(number: int, batch: Sequence[Document]) -> None:
        async with semaphore:
            try:
                await store.aadd_documents(
                    list(batch), ids=[_chunk_id(c) for c in batch]
                )
            except Exception as exc:  # noqa: BLE001 - reported in full below
                failures.append((number, exc))

    log_info(
        f"Embedding with {EMBEDDING_MODEL}: {len(chunks)} chunks in "
        f"{len(batches)} batches, {concurrency} at a time"
    )

    # Entering the store keeps one Pinecone HTTP client alive for every batch;
    # without it each call opens and tears down its own.
    async with store:
        tasks = [
            asyncio.create_task(send(number, batch))
            for number, batch in enumerate(batches, start=1)
        ]
        for task in tqdm(
            asyncio.as_completed(tasks), total=len(tasks), desc="upsert", unit="batch"
        ):
            await task

    if failures:
        log_error(f"{len(failures)} of {len(batches)} batches failed:")
        for number, exc in failures:
            log_error(f"  batch {number}: {exc}")
        raise SystemExit(1)

    log_success(f"{len(chunks)} chunks are live in '{index_name}'")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


async def run(
    source: Path,
    limit: int | None,
    dry_run: bool,
    batch_size: int,
    concurrency: int,
) -> None:
    documents = load_pages(source, limit=limit)
    if not documents:
        log_error("No pages loaded - nothing to ingest")
        return

    chunks = chunk_documents(documents)

    if dry_run:
        log_warning("--dry-run: skipping embedding + Pinecone upsert")
        sample = chunks[0]
        log_info(f"Sample chunk metadata: {sample.metadata}", color=Colors.DARKCYAN)
        log_info(f"Sample chunk preview:\n{sample.page_content[:500]}")
        return

    await upsert_chunks(
        chunks, INDEX_NAME, batch_size=batch_size, concurrency=concurrency
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chunk, embed and upsert to Pinecone")
    parser.add_argument(
        "--source", type=Path, default=DOCS_FILE, help="scrape.py output JSONL"
    )
    parser.add_argument("--limit", type=int, help="ingest only the first N pages")
    parser.add_argument(
        "--dry-run", action="store_true", help="chunk only, skip Pinecone"
    )
    parser.add_argument("--batch-size", type=int, default=UPSERT_BATCH_SIZE)
    parser.add_argument("--concurrency", type=int, default=UPSERT_CONCURRENCY)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(
        run(
            args.source,
            limit=args.limit,
            dry_run=args.dry_run,
            batch_size=args.batch_size,
            concurrency=args.concurrency,
        )
    )
