# Error log

Every real failure hit while building this project, in the order encountered.
All are fixed in the current code - this is kept as a reference for why the
code looks the way it does, and as a troubleshooting guide if similar symptoms
show up again (in this project or another one built the same way).

Each entry: **symptom** (what you'd actually see) → **root cause** → **fix**
→ **where in the code**.

---

## 1. Windows console crash on emoji log output

**Symptom**
```
UnicodeEncodeError: 'charmap' codec can't encode character '\U0001f680'
in position 9: character maps to <undefined>
```
Raised from inside `logger.py`'s `log_header`, the first time any log
function using an emoji ran.

**Root cause** Windows defaults `stdout` to the `cp1252` codec, which has no
representation for emoji. `logger.py` was written assuming a UTF-8 terminal.

**Fix** Force UTF-8 on stdout at import time, with a guard for environments
where `reconfigure` isn't available:
```python
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
```

**Where** `logger.py`, top of file.

---

## 2. Tavily Map 504 timeout

**Symptom**
```
RuntimeError: Tavily Map failed: Error 504: [504] Timeout error.
```
Reproduced twice in a row with `max_depth=5, max_breadth=500` - not a
transient network blip.

**Root cause** Those depth/breadth values gave Tavily's crawler far too much
surface area to walk in one request; it timed out server-side before
returning. Empirically, `max_depth=1` returned in ~2s and `max_depth=2` in
~6s for the same site.

**Fix** Two changes:
1. Lowered the Tavily Map defaults to `max_depth=2, max_breadth=50`.
2. More importantly: discovered `docs.pola.rs` publishes standard XML
   sitemaps, and switched URL discovery to read those directly
   (`urls_from_sitemaps()`) - free, exact, and has no crawl to time out.
   Tavily Map is now only a fallback (`--use-map`) for sites without a
   sitemap.

**Where** `scrape.py` - `MAP_MAX_DEPTH`/`MAP_MAX_BREADTH` constants,
`urls_from_sitemaps()`, `discover_urls()`.

---

## 3. Git Bash mangles a leading-slash CLI argument

**Symptom**
```
$ scrape.py --include '/user-guide/' --limit 40
ℹ️  --include 'C:/Program Files/Git/user-guide/' kept 0 of 1603 URLs
❌ No URLs discovered - nothing to scrape
```

**Root cause** Git Bash (MSYS) automatically rewrites any argument that looks
like a POSIX absolute path into a Windows path, before Python ever sees it.
`/user-guide/` matched that heuristic. Not a bug in the script - a shell
quirk specific to Git Bash on Windows.

**Fix** Not a code fix. Either use PowerShell (unaffected), drop the leading
slash (`--include 'user-guide'`), or set `MSYS_NO_PATHCONV=1` for that one
command.

**Where** N/A - environmental, documented in `crawling.md` so it isn't
re-diagnosed from scratch next time.

---

## 4. Silent orphaned vectors on a chunk-size change

**Symptom** No exception, no error message - the failure mode is entirely
silent. After changing `CHUNK_SIZE` and re-ingesting, the index would contain
stale vectors from the *old* chunking that no longer correspond to current
settings, still being returned by similarity search, with the total vector
count looking unremarkable (it can even go *up*, from other pages, hiding the
problem further).

**Root cause** Chunk IDs are `sha256(f"{url}::{chunk_index}")`. An upsert only
writes the exact IDs it's given - Pinecone has no concept of "this page's old
chunks" to reconcile against "this page's new chunks". If a chunk-count-
reducing setting is changed (larger `CHUNK_SIZE`, smaller `CHUNK_OVERLAP`,
raised `MIN_PAGE_CHARS`, changed `MAX_CHROME_CHARS`), the higher-numbered
chunk IDs from the previous run are simply never touched again. They persist
indefinitely, holding text chunked to settings that no longer apply.

Demonstrated with real corpus numbers: `CHUNK_SIZE` 2000→4000 dropped total
chunks from 29,124 to 15,155 - meaning a naive re-ingest would have left
**13,969 orphaned vectors**, 48% of the index, invisible in the vector count.

**Fix** `ingest_fingerprint()` hashes every setting that can change chunk
counts (`CHUNK_SIZE`, `CHUNK_OVERLAP`, `CHUNK_SEPARATORS`, `MIN_PAGE_CHARS`,
`MAX_CHROME_CHARS`, `CHUNK_ID_SCHEME`, plus `EMBEDDING_MODEL` for a related
but distinct reason). The fingerprint is persisted to
`data/ingest_state.json` after every complete run. On the next run, a
fingerprint mismatch triggers an automatic full index wipe before writing -
verified end-to-end: 2000→4000 wiped 58 test vectors and wrote 30; reverting
4000→2000 wiped 30 and wrote 58 again; an unchanged re-run correctly skipped
the wipe ("settings unchanged, no wipe needed").

Known limitation, not fixed: this only detects *config* changes, not *corpus*
changes (e.g. a page deleted from the docs, or a narrower scrape). Those still
orphan silently. `--wipe` is the manual escape hatch.

**Where** `ingest.py` - `ingest_fingerprint()`, `wipe_index()`,
`upsert_chunks()`. Full explanation: `ingestion.md`.

---

## 5. OpenAI 429 rate limit across the full-corpus ingest

**Symptom**
```
❌ 146 of 292 batches failed:
❌   batch 41: Error code: 429 - {'error': {'message': 'Rate limit reached
    for text-embedding-3-small ... on tokens per min (TPM): Limit 1000000,
    Used 986601, Requested 45599. Please try again in 1.932s. ...
    'code': 'rate_limit_exceeded'}}
[... ~145 more, nearly identical ...]
```
50% of batches failed on the first full-corpus ingest attempt (29,124
chunks).

**Root cause** Measured directly: the run pushed **~2,266,495 tokens/minute**
against the account's **1,000,000 TPM** limit - 2.3x over. This could not
have been fixed by lowering concurrency alone: at ~44K tokens per batch, even
one request in flight at a time is ~2.6M TPM. The job is fundamentally
token-metered and cannot complete faster than `total_tokens / tpm_limit`
regardless of how requests are scheduled. The SDK's default `max_retries=2`
also made recovery from transient 429s unlikely.

**Fix**
1. **`TokenBucket`** - an async token-per-minute limiter shared across all
   in-flight embed calls, refilling continuously. Every batch waits for its
   estimated token cost before firing. **Starts empty, not full** - a full
   starting bucket would allow a first-minute burst *plus* a full minute's
   refill, doubling the ceiling and guaranteeing an immediate 429. Unit
   tested: a 60,000 TPM bucket measured 59,990 TPM actual sustained
   throughput, with zero burst above the ceiling.
2. `--tpm` flag (default 800,000 - 80% of the account limit, leaving retry
   headroom).
3. `EMBEDDING_MAX_RETRIES` raised from the SDK default of 2 to 10.
4. `--resume` - fetches which chunk IDs already exist in the index and skips
   them, so a run stopped by rate limiting (or anything else) can continue
   without re-embedding (and re-paying for) work already done. Verified
   against the live index: correctly identified 1,000/1,000 already-indexed
   test chunks as done.

**Where** `ingest.py` - `TokenBucket`, `TOKENS_PER_MINUTE`,
`EMBEDDING_MAX_RETRIES`, `drop_already_ingested()`. Full explanation:
`ingestion.md`.

---

## 6. `ingest_state.json` recorded the wrong chunk count after `--resume`

**Symptom** After a `--resume` run completed, `data/ingest_state.json` showed
`"chunks": 14600` while the actual index held 29,124 vectors - the state file
under-reported the true corpus size by exactly the number of chunks that had
already been ingested before the resume.

**Root cause** `_save_fingerprint()` was called with `len(chunks)` measured
*after* `drop_already_ingested()` had already filtered the list down to only
the pending chunks - so it recorded "how many chunks this particular run
processed" instead of "how many chunks exist in total".

**Fix** Capture `total_chunks = len(chunks)` at the top of `upsert_chunks()`,
before the `--resume` filtering step, and use that captured value at both
`_save_fingerprint()` call sites. The existing bad value in
`data/ingest_state.json` was corrected by hand (14,600 → 29,124) as a
one-time fix; the code fix prevents recurrence.

**Where** `ingest.py` - `upsert_chunks()`, near the top, and both
`_save_fingerprint(...)` calls.

**Note** This field is descriptive only - nothing in the codebase reads
`ingest_state.json`'s `chunks` value for any decision (the fingerprint field
is what drives wipe logic). The bug was cosmetic but worth fixing since the
file is meant to be a trustworthy record.

---

## 7. Checkpointed conversation crash on the second turn

**Symptom**
```
you > self right and self left are also implementable?
⚠️  That question failed: 'dict' object has no attribute 'metadata'
```
First question in a REPL session worked fine; every question after it
failed the same way.

**Root cause** `ToolMessage.artifact` is typed `Any` in LangChain, so
LangGraph's checkpoint serializer (`JsonPlusSerializer`) has no schema to
restore it with. Verified directly: serializing a `ToolMessage` whose
`artifact` was a list of `Document` objects, then deserializing it back,
returned the artifact as plain `dict`s (`{'id': None, 'metadata': {...},
'page_content': ..., 'type': 'Document'}`), not `Document` instances. On
turn 2, `agent.invoke()` returns the full replayed history including turn
1's now-deserialized (dict-typed) `ToolMessage`, and
`_artifacts_from()` called `.metadata` on it, assuming a `Document`.

**Fix** `_as_document()` accepts either a `Document` or a `dict` shaped like
one, reconstructing a `Document` from the dict if needed. Verified: the same
round-trip test that reproduced the crash was re-run through the fixed
`_artifacts_from()` and recovered the source correctly with no exception.

**Where** `retrieval.py` - `_as_document()`.

---

## 8. Cross-turn source leakage (found alongside #7, same root cause area)

**Symptom** Not yet visible in the REPL transcript (masked by bug #7 crashing
first), but would have manifested as: by the Nth question in a conversation,
`Answer.sources` / `Answer.titles` would include documents retrieved for
*all previous* questions, not just the current one - misattributing sources
that had nothing to do with the latest answer.

**Root cause** `_artifacts_from()` was iterating over the entire
`result["messages"]` list, which - with a checkpointer attached - is the
*whole conversation's* message history, not just the current turn's.

**Fix** `_current_turn()` slices the message list back to the most recent
`HumanMessage` before artifact extraction runs. Verified with a synthetic
4-question thread: extracting from the whole thread returned sources from
both an old and a new turn (`['OLD', 'NEW']`); extracting from
`_current_turn()`'s slice correctly returned only `['NEW']`.

**Where** `retrieval.py` - `_current_turn()`, used in `ask()`.

---

## 9. Agent query rewriting pulled in off-topic sources

**Symptom** Asking "How do I perform a self join in polars?" returned a
plausible-looking answer, but its cited sources included clearly unrelated
pages: `polars.groups` and `polars.datatypes.Object`, alongside the correct
join-related pages.

**Root cause** Investigated by calling the retriever directly with the exact
same question - it returned the correct page
(`user-guide/transformations/joins`) ranked **#1** in the top 6. So neither
the embeddings nor the retriever were at fault. The agent was rewriting the
user's question into different search terms before calling the tool (visible
in a later LangSmith trace as `query: "self join in polars"` differing from
the user's actual phrasing), and appears to have issued more than one search
per question, with results from all searches pooled into the source list -
some of those secondary searches were poorly targeted.

**Fix** System prompt now instructs the agent to search with the user's own
wording *first* (docs vocabulary is usually already close to how users ask),
and to only reformulate - meaningfully, not with near-duplicate wording - if
the first search genuinely misses. Combined with the `ToolCallLimitMiddleware`
cap from #10 below, this bounds both how often and how loosely re-searching
happens.

**Where** `retrieval.py` - `SYSTEM_PROMPT`.

---

## 10. Conversation token count ballooning across turns

**Symptom** Observed directly in a LangSmith trace: a 5-question session grew
**3.6K → 9.1K → 14.3K → 20.2K → 26.1K** tokens, turn over turn, with no
corresponding increase in answer quality or question complexity.

**Root cause** Each search tool call injects ~6 chunks (~3K tokens) of
documentation as a `ToolMessage` into the thread. With a checkpointer
attached, **every previous turn's tool messages are replayed in full on every
subsequent turn** - by question 5, the model was re-reading the retrieved
documentation for questions 1 through 4 on every single call, none of which
was relevant to question 5.

Related, same trace: the agent was also issuing multiple near-duplicate
searches per question (see #9), compounding the growth.

**Fix** Two `langchain.agents.middleware` additions to `build_agent()`:
- `ContextEditingMiddleware` + `ClearToolUsesEdit(trigger=12_000, keep=2)` -
  once the thread passes 12K tokens, all but the 2 most recent tool results
  are replaced with a placeholder. (The middleware's own default,
  `trigger=100_000`, would never have fired at the scale actually observed.)
- `ToolCallLimitMiddleware(tool_name="search_polars_docs", run_limit=3)` - a
  hard ceiling on searches per question.

Both thresholds (`CONTEXT_TRIGGER`, `CONTEXT_KEEP`, `MAX_SEARCHES_PER_RUN`)
are exposed in `consts.py` as estimates, not empirically tuned - if a
follow-up question ever seems to have lost earlier context, raising
`CONTEXT_KEEP` is the first thing to try.

**Where** `retrieval.py` - `build_agent()`'s `middleware=[...]` list;
thresholds in `consts.py`.

---

## 11. Sphinx permalink markup leaking into page titles

**Symptom** Titles shown in citations/sources looked like:
```
polars.LazyFrame.join[#](#polars-lazyframe-join "Link to this heading")
```
instead of the clean `polars.LazyFrame.join`.

**Root cause** `_title_of()` extracts a page's title from its first markdown
`<h1>`. Sphinx (used to generate the Polars API reference pages) renders a
clickable permalink *inside* every heading, and that permalink's markdown
source got scraped along with the heading text.

**Fix** A regex strips the `[#](...)` permalink pattern from any extracted
title, in two places:
1. `ingest.py` - `_title_of()`, so **future** ingests store clean titles in
   Pinecone metadata from the start.
2. `retrieval.py` - `clean_title()`, applied when rendering titles for
   display/citations.

Both were needed because ~29,000 vectors had already been ingested with dirty
titles by the time this was found - fixing only the ingest side would have
required a full re-ingest (~$0.30, ~13 minutes) to take effect, whereas
cleaning at read time fixes it immediately for existing data at zero cost.
A future re-ingest will produce clean titles at the source too, going
forward.

**Where** `ingest.py` - `_title_of()`. `retrieval.py` - `clean_title()`,
`_HEADING_ANCHOR` regex.

---

## 12. `.text()` deprecation warning

**Symptom**
```
LangChainDeprecationWarning: Calling .text() as a method is deprecated.
Use .text as a property instead (e.g., message.text).
```

**Root cause** LangChain changed `BaseMessage.text` from a method to a
property in a recent release; the code was calling it as `.text()`.

**Fix** `messages[-1].text()` → `messages[-1].text`.

**Where** `retrieval.py` - `ask()`.
