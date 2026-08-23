# Stage 2: Ingestion — `ingest.py`

Reads `data/polars_docs.jsonl`, cleans and chunks each page, embeds the
chunks, and upserts them into Pinecone. Touches OpenAI and Pinecone only -
never Tavily - so re-running while tuning chunk size or the embedding model
costs cents, not credits.

## Pipeline

```
load_pages()      clean markdown, drop pages < MIN_PAGE_CHARS, build Documents
chunk_documents()  RecursiveCharacterTextSplitter, markdown-aware separators
upsert_chunks()    embed (OpenAI) + upsert (Pinecone), async, rate-limited
```

## Usage

```
python ingest.py                    # full ingest
python ingest.py --dry-run          # chunk + inspect, write nothing
python ingest.py --limit 50         # ingest only the first 50 pages
python ingest.py --wipe             # clear the index before ingesting
python ingest.py --resume           # skip chunks already present in the index
python ingest.py --tpm 500000       # lower the embedding rate limit
python ingest.py --no-auto-wipe     # disable the fingerprint auto-wipe (see below)
python ingest.py --concurrency 10   # more simultaneous Pinecone upsert calls
python ingest.py --batch-size 50    # chunks per Pinecone call
```

## Deterministic chunk IDs

Every chunk's Pinecone ID is `sha256(f"{source_url}::{chunk_index}")[:32]`.
This makes a re-run an **upsert, not an append**: re-ingesting the same page
with the same settings overwrites its existing vectors instead of duplicating
them. Verified directly - ingesting the same 40-page batch twice left the
index at exactly the same vector count both times.

## The orphan problem

Deterministic IDs solve duplication but create a subtler failure: **a setting
that makes a page produce *fewer* chunks than before leaves the excess old
chunks behind.**

Concretely: if a page produced 11 chunks last time (ids `::0` through `::10`)
and a chunk-size change makes it produce 6 chunks this time (ids `::0`
through `::5`), positions `::6`–`::10` are never written to by the new run.
Pinecone doesn't diff "old set vs new set" - an upsert only touches the exact
IDs it's given. The other five rows just sit there: real vectors, matching
real queries, containing text chunked to settings that no longer apply. The
index's total vector count doesn't drop (it can even rise, from other pages
growing), so this is invisible unless you know to look for it.

This was found and demonstrated with real numbers on the actual corpus:
changing `CHUNK_SIZE` from 2000 to 4000 dropped total chunks from 29,124 to
15,155 - meaning **13,969 orphaned vectors** would have survived a naive
re-ingest, indistinguishable from live data. See
[ERRORS.md](ERRORS.md#4-silent-orphaned-vectors-on-a-chunk-size-change).

### The fix: fingerprinting

Every setting that can change chunk counts is hashed into a fingerprint
(`ingest_fingerprint()` in `ingest.py`, sourced from the "Ingest shaping"
block in `consts.py`):

- `CHUNK_SIZE`, `CHUNK_OVERLAP`, `CHUNK_SEPARATORS` - directly change how text
  is split
- `MIN_PAGE_CHARS` - can make a page qualify or not, orphaning *all* its
  chunks
- `MAX_CHROME_CHARS` - changes how much markdown is stripped before chunking
- `CHUNK_ID_SCHEME` - a manual version bump for if the ID formula itself ever
  changes (this would orphan the *entire* index, since every existing ID
  would become unreachable)
- `EMBEDDING_MODEL` - doesn't cause orphans (IDs are unaffected), but mixing
  vectors from two different embedding models in one index is its own
  correctness bug, so it's included too

The fingerprint is saved to `data/ingest_state.json` after every **complete**
run (not on `--limit` runs, and not after a run with failed batches - see
below). On the next run, if the fingerprint differs from what's saved, the
index is **wiped automatically** before the new data is written. This is
verified behavior: bumping `CHUNK_SIZE` 2000→4000 and re-running produced
"Wiping ... settings changed", cleared the old count, wrote the new, smaller
count - no orphans.

**What this does *not* catch:** the fingerprint only tracks *config*, not
*corpus* changes. If a page is deleted from the Polars docs, or you scrape a
narrower `--include` filter, its old vectors orphan silently with no
fingerprint mismatch to catch it. Use `--wipe` manually when the corpus
itself shrinks.

Escape hatches: `--wipe` forces a wipe regardless of the fingerprint;
`--no-auto-wipe` disables the automatic wipe (a warning is printed instead,
and stale vectors are left in place).

## Rate limiting

The first full-corpus ingest attempt failed: 146 of 292 batches hit OpenAI
429s. The measured cause was a **2.3x overshoot of the account's 1,000,000
TPM (tokens-per-minute) limit** - concurrency alone couldn't have fixed this,
since even one request at a time was ~2.6M TPM at the batch sizes involved.
Full diagnosis in
[ERRORS.md](ERRORS.md#5-openai-429-rate-limit-across-the-full-corpus-ingest).

The fix, now built in:

- **`TokenBucket`** (`ingest.py`): an async token-per-minute limiter shared
  across all in-flight embedding calls. Refills continuously; a batch waits
  until its estimated token cost is available. Starts **empty**, not full -
  starting full would let the first minute burn a full bucket *plus* a
  minute's refill, doubling the ceiling and guaranteeing an immediate 429.
  Unit-verified: a 60,000 TPM bucket measured 59,990 TPM actual throughput.
- **`--tpm`** (default 800,000 - 80% of the observed 1M limit, leaving retry
  headroom). Lower it if 429s recur; raise it if your account's limit is
  higher.
- **`EMBEDDING_MAX_RETRIES = 10`** (was the SDK default of 2, which is far too
  few once any throttling is in play - the client honors `Retry-After` and
  backs off exponentially).
- **`--resume`**: fetches which chunk IDs already exist in the index and skips
  them, so a run interrupted by rate limits (or anything else) picks up where
  it left off instead of re-embedding and re-paying for everything.

A rate-limited corpus this size cannot finish faster than
`total_tokens / tpm_limit` minutes, no matter how concurrency is tuned - the
limiter's log line prints this floor before the run starts.

## Failure reporting

Failed batches are reported with a **capped** dump (a few examples + a count
by exception type), not one line per failure - the first rate-limited run
produced 146 near-identical 429 lines that would otherwise flood the
terminal. If any failure looks like a rate limit, the tool suggests lowering
`--tpm` and re-running with `--resume`.

On any failure, the fingerprint is **not** saved - this is deliberate, so a
half-finished run can't convince the next run that the corpus is fully
ingested and current.

## `data/ingest_state.json`

```json
{
  "fingerprint": "5078db2752c508aa",
  "chunk_size": 2000,
  "chunk_overlap": 200,
  "embedding_model": "text-embedding-3-small",
  "chunks": 29124,
  "ingested_at": "2026-08-23T10:42:33Z"
}
```

`chunks` is descriptive only (nothing reads it for decisions) - it should
reflect the **total corpus size**, not just what a particular `--resume` run
processed. This was wrong once in practice (recorded as 14,600, the resumed
remainder, instead of 29,124, the true total) and corrected by hand; the code
now captures `total_chunks = len(chunks)` before `--resume` filters the list,
so this can't recur. See
[ERRORS.md](ERRORS.md#6-ingeststatejson-recorded-the-wrong-chunk-count-after---resume).
