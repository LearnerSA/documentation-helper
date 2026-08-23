# Stage 1: Crawling — `scrape.py`

Discovers every page under `docs.pola.rs` and pulls its content down via
Tavily, writing one JSON record per page to `data/polars_docs.jsonl`. This is
the only stage that costs Tavily credits, so its output is treated as a
durable artifact, not a cache - regenerating it has a real dollar cost.

## Why it's split from ingestion

Ingestion (chunking, embedding, tuning) is something you want to experiment
with freely - different chunk sizes, different embedding models, different
metadata. Crawling is not: it costs credits and takes minutes. Separating them
means every ingest experiment is a re-run against the same JSONL file, for
cents, instead of a re-crawl.

## How URL discovery works

Two ways to build the URL list, in order of preference:

1. **Sitemaps (default, free).** `docs.pola.rs` publishes standard XML
   sitemaps. `urls_from_sitemaps()` reads them directly with `urllib` -
   0 Tavily credits. Two sitemaps are configured in `consts.py`:
   - `/sitemap.xml` - user guide, ~85 pages
   - `/api/python/stable/sitemap.xml` - full API reference, ~1,518 pages
2. **Tavily Map (`--use-map`, costs credits).** Falls back to this
   automatically if no sitemap URLs are found, or if `--use-map` is passed
   explicitly. Costs ~1 credit per 10 pages mapped.

The discovered list is cached to `data/polars_urls.json` and reused on the
next run unless `--refresh` is passed - so re-running `scrape.py` after a
crash or a `--limit` change doesn't re-discover URLs for free credits you
already spent finding.

## Cost model

Tavily bills in credits (1,000/month free tier):

| Operation | Cost |
|---|---|
| Map | 1 credit per 10 pages returned |
| Extract, `basic` depth | 1 credit per 5 URLs |
| Extract, `advanced` depth | 1 credit per 2.5 URLs (2x basic) |

Default is `basic`. `docs.pola.rs` is static, server-rendered MkDocs - there's
no JavaScript for `advanced` to earn its price on, and a direct comparison
showed no content-quality difference. `report_cost()` prints an estimate
before extraction starts and warns if it would exceed the 1,000-credit free
tier; it does not block the run.

Full-corpus numbers observed on this project: ~1,600 pages, 0 credits to
discover (sitemap), ~320 credits to extract at `basic` depth.

## Usage

```
python scrape.py --urls-only              # discover + cost estimate, stop there
python scrape.py                          # full discover + extract
python scrape.py --limit 100              # cap page count (after --include filtering)
python scrape.py --include 'user-guide'   # regex filter on URL (see note below)
python scrape.py --refresh                # re-discover instead of reusing the saved list
python scrape.py --use-map                # force Tavily Map instead of sitemaps
python scrape.py --depth advanced         # higher extraction fidelity, 2x cost
```

> **Git Bash note:** `--include '/user-guide/'` gets mangled into a Windows
> path by Git Bash's automatic path conversion. Use PowerShell, or drop the
> leading slash (`--include 'user-guide'`) in Git Bash. See
> [ERRORS.md](ERRORS.md#3-git-bash-mangles-a-leading-slash-cli-argument).

## Output format

`data/polars_docs.jsonl`, one JSON object per line:

```json
{
  "url": "https://docs.pola.rs/user-guide/transformations/joins",
  "content": "# Joins\n\n...",
  "scraped_at": "2026-08-23T09:12:00+00:00",
  "content_hash": "3f86ce3b..."
}
```

`content_hash` is a sha256 of the raw content. It isn't used by anything yet,
but it's there for a future incremental-scrape feature: diff hashes against
the last scrape and only re-extract pages that actually changed.

## Design notes

- **Extraction runs in parallel** (`ThreadPoolExecutor`, 8 workers, 20 URLs per
  Tavily call - the API's per-call max). A failed batch logs a warning and is
  skipped; it doesn't kill the run.
- **`_clean_markdown` strips site chrome** - every page starts with a
  "Skip to content" link and an in-page anchor list that Tavily picks up
  as content. Everything before the first `<h1>` is dropped if that H1
  appears within the first 3000 characters (`MAX_CHROME_CHARS`).
- **Page titles are cleaned of Sphinx permalink markup.** API reference pages
  render their H1 as `polars.DataFrame.join[#](#anchor "Link to this
  heading")`; `_title_of` strips the `[#](...)` part. See
  [ERRORS.md](ERRORS.md#11-sphinx-permalink-markup-leaking-into-page-titles) - this was fixed
  after ~29k vectors were already ingested with dirty titles, so `retrieval.py`
  also cleans titles at read time as a belt-and-suspenders fix.
