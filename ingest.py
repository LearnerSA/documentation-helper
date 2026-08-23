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
from datetime import datetime, timezone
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

from consts import (
    CHUNK_ID_SCHEME,
    CHUNK_OVERLAP,
    CHUNK_SEPARATORS,
    CHUNK_SIZE,
    DATA_DIR,
    DOCS_FILE,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    INDEX_NAME,
    INGEST_STATE_FILE,
    MAX_CHROME_CHARS,
    MIN_PAGE_CHARS,
)
from logger import Colors, log_error, log_header, log_info, log_success, log_warning

load_dotenv()

# Chunks per Pinecone call, and how many such calls run at once. Embedding is
# the bottleneck (Pinecone parallelises its own upserts inside each call), so
# concurrency here is really a cap on simultaneous OpenAI requests.
UPSERT_BATCH_SIZE = 100
UPSERT_CONCURRENCY = 5

# OpenAI meters embeddings by tokens-per-minute, not by request count, so
# concurrency alone cannot keep a large corpus inside the limit: one request at
# a time still pushes ~2.5M TPM. TOKENS_PER_MINUTE throttles the real thing.
# Default is 80% of the 1M TPM tier-1 ceiling, leaving room for retries and for
# the fact that the estimate below is approximate.
TOKENS_PER_MINUTE = 800_000
CHARS_PER_TOKEN = 4  # good enough for English prose + code

# The SDK default of 2 is far too few once any throttling is in play; the
# OpenAI client honours Retry-After and backs off exponentially between tries.
EMBEDDING_MAX_RETRIES = 10


def _batched(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _estimate_tokens(chunks: Sequence[Document]) -> int:
    return sum(len(c.page_content) for c in chunks) // CHARS_PER_TOKEN


class TokenBucket:
    """Async token-per-minute limiter shared by every in-flight embed call.

    Refills continuously at ``rate`` tokens per minute. A batch waits until its
    estimated token cost is available, which spreads the corpus out over the
    minimum time the rate limit allows instead of firing it all at once.
    """

    def __init__(self, rate: int) -> None:
        self._rate = rate
        # Start empty, not full. A full bucket would let the first minute spend
        # its whole capacity as a burst *plus* the refill - double the ceiling,
        # straight into a 429. Starting empty costs a few seconds up front and
        # holds the true sustained rate from the first request onward.
        self._available = 0.0
        self._updated = time.monotonic()
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: int) -> None:
        # A batch bigger than the whole bucket would never fill; cap it so the
        # limiter degrades to "one batch per window" instead of deadlocking.
        tokens = min(tokens, self._rate)
        while True:
            async with self._lock:
                now = time.monotonic()
                self._available = min(
                    self._rate,
                    self._available + (now - self._updated) * self._rate / 60.0,
                )
                self._updated = now
                if self._available >= tokens:
                    self._available -= tokens
                    return
                wait = (tokens - self._available) * 60.0 / self._rate
            await asyncio.sleep(wait)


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
        # Sphinx puts a permalink inside API-reference headings, so the raw H1
        # reads: polars.DataFrame.join[#](#polars-dataframe-join "Link to ...").
        title = re.sub(r"\[#?\]\([^)]*\)", "", match.group(1))
        return title.strip().rstrip("#").strip()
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


# ---------------------------------------------------------------------------
# Orphan protection
#
# Chunk ids are f(url, position). Re-ingesting overwrites a position that still
# exists, but nothing deletes a position that no longer does - so any setting
# that makes a page produce FEWER chunks strands the surplus vectors in the
# index, where they keep matching queries with stale text. The vector count
# does not drop, so the damage is invisible.
#
# Every setting that can shrink a page's chunk count is fingerprinted below.
# When the fingerprint moves, the index is wiped before rewriting.
# ---------------------------------------------------------------------------


def ingest_fingerprint() -> str:
    """Hash of every setting that changes which chunk ids get generated."""
    payload = json.dumps(
        {
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "separators": CHUNK_SEPARATORS,
            "min_page_chars": MIN_PAGE_CHARS,
            "max_chrome_chars": MAX_CHROME_CHARS,
            "id_scheme": CHUNK_ID_SCHEME,
            # Not an orphan risk (ids are unchanged), but mixing vectors from
            # two embedding models in one index is its own correctness bug.
            "embedding_model": EMBEDDING_MODEL,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _read_last_fingerprint() -> str | None:
    if not INGEST_STATE_FILE.exists():
        return None
    try:
        return json.loads(INGEST_STATE_FILE.read_text(encoding="utf-8")).get(
            "fingerprint"
        )
    except (json.JSONDecodeError, OSError):
        return None


def _save_fingerprint(fingerprint: str, chunk_count: int) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    INGEST_STATE_FILE.write_text(
        json.dumps(
            {
                "fingerprint": fingerprint,
                "chunk_size": CHUNK_SIZE,
                "chunk_overlap": CHUNK_OVERLAP,
                "embedding_model": EMBEDDING_MODEL,
                "chunks": chunk_count,
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def wipe_index(index_name: str, reason: str) -> None:
    """Delete every vector in the index. Used before an incompatible re-ingest."""
    log_warning(f"Wiping '{index_name}': {reason}")
    index = Pinecone().Index(index_name)
    before = index.describe_index_stats().total_vector_count
    try:
        index.delete(delete_all=True)
    except Exception as exc:  # noqa: BLE001
        # Deleting everything from an empty namespace 404s - already the goal.
        if "404" in str(exc) or "not found" in str(exc).lower():
            log_info("Index was already empty")
            return
        raise
    log_success(f"Cleared {before} vectors from '{index_name}'")


def drop_already_ingested(
    chunks: Sequence[Document], index_name: str
) -> list[Document]:
    """Skip chunks whose id is already in the index.

    Only safe because ids are deterministic and the settings fingerprint is
    unchanged - the vector under a given id was built the same way this run
    would build it. Lets a run interrupted by rate limits pick up where it
    stopped instead of paying to re-embed everything.
    """
    index = Pinecone().Index(index_name)
    pending: list[Document] = []
    batches = list(_batched(chunks, 100))
    for batch in tqdm(batches, desc="checking", unit="batch"):
        ids = [_chunk_id(c) for c in batch]
        present = set(index.fetch(ids=ids).vectors)
        pending.extend(c for c, cid in zip(batch, ids) if cid not in present)

    done = len(chunks) - len(pending)
    log_success(f"--resume: {done} chunks already indexed, {len(pending)} to go")
    return pending


async def upsert_chunks(
    chunks: Sequence[Document],
    index_name: str,
    batch_size: int,
    concurrency: int,
    wipe: bool,
    auto_wipe: bool,
    partial: bool,
    resume: bool,
    tokens_per_minute: int,
) -> None:
    log_header("Stage 3/3 - Embedding and upserting to Pinecone")

    ensure_index(index_name, EMBEDDING_DIMENSION)

    # Record the size of the whole corpus, not whatever --resume left to do.
    total_chunks = len(chunks)

    fingerprint = ingest_fingerprint()
    previous = _read_last_fingerprint()

    if wipe:
        wipe_index(index_name, "--wipe requested")
    elif previous and previous != fingerprint:
        if auto_wipe:
            if partial:
                log_warning(
                    "--limit is set, so the wipe below clears the whole index "
                    "but only the limited pages get rewritten."
                )
            wipe_index(
                index_name, f"ingest settings changed ({previous} -> {fingerprint})"
            )
        else:
            log_warning(
                f"Ingest settings changed ({previous} -> {fingerprint}) but "
                f"--no-auto-wipe is set. Stale vectors from the old settings "
                f"will survive this run."
            )
    elif previous:
        log_info(f"Ingest settings unchanged ({fingerprint}) - no wipe needed")

    if resume:
        if wipe:
            log_warning("--resume ignored: the index was just wiped")
        else:
            chunks = drop_already_ingested(chunks, index_name)
            if not chunks:
                log_success("Nothing left to ingest - the index is already complete")
                if not partial:
                    _save_fingerprint(fingerprint, total_chunks)
                return

    embeddings = OpenAIEmbeddings(
        model=EMBEDDING_MODEL, max_retries=EMBEDDING_MAX_RETRIES
    )
    store = PineconeVectorStore(index_name=index_name, embedding=embeddings)

    batches = list(_batched(chunks, batch_size))
    semaphore = asyncio.Semaphore(concurrency)
    bucket = TokenBucket(tokens_per_minute)
    failures: list[tuple[int, Exception]] = []

    async def send(number: int, batch: Sequence[Document]) -> None:
        # Take the tokens first: holding the semaphore while waiting on the
        # bucket would idle a concurrency slot for no reason.
        await bucket.acquire(_estimate_tokens(batch))
        async with semaphore:
            try:
                await store.aadd_documents(
                    list(batch), ids=[_chunk_id(c) for c in batch]
                )
            except Exception as exc:  # noqa: BLE001 - reported in full below
                failures.append((number, exc))

    total_tokens = _estimate_tokens(chunks)
    log_info(
        f"Embedding with {EMBEDDING_MODEL}: {len(chunks)} chunks in "
        f"{len(batches)} batches, {concurrency} at a time"
    )
    log_info(
        f"~{total_tokens:,} tokens throttled to {tokens_per_minute:,} TPM "
        f"-> at least {total_tokens / tokens_per_minute:.1f} min"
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
        log_error(f"{len(failures)} of {len(batches)} batches failed")
        # One line per failure buries the terminal when a rate limit hits every
        # batch at once, so show a few and summarise the rest by error type.
        for number, exc in failures[:3]:
            log_error(f"  batch {number}: {str(exc)[:200]}")
        if len(failures) > 3:
            kinds: dict[str, int] = {}
            for _, exc in failures:
                kinds[type(exc).__name__] = kinds.get(type(exc).__name__, 0) + 1
            summary = ", ".join(f"{n}x {k}" for k, n in sorted(kinds.items()))
            log_error(f"  ... and {len(failures) - 3} more ({summary})")
        if any("rate_limit" in str(exc) for _, exc in failures):
            log_warning(
                "Rate limited. Lower --tpm (currently "
                f"{tokens_per_minute:,}) and re-run with --resume to skip the "
                "chunks that did land."
            )
        log_warning("Settings not recorded - fix the failures and re-run.")
        raise SystemExit(1)

    # Only record the settings once the whole corpus actually landed, so a
    # half-finished run cannot convince the next one that nothing changed.
    if not partial:
        _save_fingerprint(fingerprint, total_chunks)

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
    wipe: bool,
    auto_wipe: bool,
    resume: bool,
    tokens_per_minute: int,
) -> None:
    documents = load_pages(source, limit=limit)
    if not documents:
        log_error("No pages loaded - nothing to ingest")
        return

    chunks = chunk_documents(documents)

    if dry_run:
        log_warning("--dry-run: skipping embedding + Pinecone upsert")
        log_info(f"Ingest fingerprint would be {ingest_fingerprint()}")
        sample = chunks[0]
        log_info(f"Sample chunk metadata: {sample.metadata}", color=Colors.DARKCYAN)
        log_info(f"Sample chunk preview:\n{sample.page_content[:500]}")
        return

    await upsert_chunks(
        chunks,
        INDEX_NAME,
        batch_size=batch_size,
        concurrency=concurrency,
        wipe=wipe,
        auto_wipe=auto_wipe,
        partial=limit is not None,
        resume=resume,
        tokens_per_minute=tokens_per_minute,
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
    parser.add_argument(
        "--wipe",
        action="store_true",
        help="clear the index before ingesting (use when the corpus shrank)",
    )
    parser.add_argument(
        "--no-auto-wipe",
        action="store_true",
        help="do not wipe automatically when the ingest settings change",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip chunks already in the index (use after a partial failure)",
    )
    parser.add_argument(
        "--tpm",
        type=int,
        default=TOKENS_PER_MINUTE,
        help=f"embedding tokens-per-minute ceiling (default {TOKENS_PER_MINUTE:,})",
    )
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
            wipe=args.wipe,
            auto_wipe=not args.no_auto_wipe,
            resume=args.resume,
            tokens_per_minute=args.tpm,
        )
    )
