"""Scrape stage: crawl a documentation site with Tavily and save it locally.

This is the expensive half of the pipeline - it is the only part that spends
Tavily credits - so its output goes to a durable JSONL file that ``ingest.py``
reads. Re-chunking, re-embedding or switching vector stores never has to touch
Tavily again.

The JSONL deliberately holds the *raw* markdown Tavily returned. Cleaning,
titling and chunking are cheap local transforms, so they live in ``ingest.py``
where they are free to re-run and re-tune.

Usage:
    python scrape.py --urls-only     # discover only: see the URL list and cost
    python scrape.py                 # map + extract -> data/polars_docs.jsonl
    python scrape.py --limit 100     # small run while experimenting
    python scrape.py --refresh       # re-map instead of reusing the saved URLs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Iterator, Sequence
from urllib.error import URLError
from urllib.parse import urldefrag, urlparse
from urllib.request import urlopen

from dotenv import load_dotenv
from langchain_tavily import TavilyExtract, TavilyMap
from tqdm import tqdm

from consts import DATA_DIR, DOCS_FILE, DOCS_ROOT_URL, SITEMAP_URLS, URLS_FILE
from logger import log_error, log_header, log_info, log_success, log_warning

load_dotenv()

# How deep/wide Tavily Map is allowed to walk from the root. Keep these small:
# depth 5 / breadth 500 gives Tavily so much ground to cover that the request
# 504s before it returns. Only used with --use-map; sitemaps are the default.
MAP_MAX_DEPTH = 2
MAP_MAX_BREADTH = 50
MAP_LIMIT = 3000

# Keep the Python docs and the user guide; skip the Rust API and dev builds,
# which would triple the corpus without helping a Python-focused bot.
EXCLUDE_PATHS = [
    r"/api/rust/.*",
    r"/api/python/dev/.*",
    r"/api/python/version_.*",
]

# Tavily Extract accepts at most 20 URLs per call.
EXTRACT_BATCH_SIZE = 20
EXTRACT_WORKERS = 8

# "basic" is half the credit cost of "advanced". docs.pola.rs is static,
# server-rendered MkDocs, so there is no JS for "advanced" to earn its price on.
EXTRACT_DEPTH = "basic"

# Tavily's free tier, used only to warn before a run overruns it.
FREE_TIER_CREDITS = 1000

# Credit costs, from https://docs.tavily.com/documentation/api-credits
MAP_PAGES_PER_CREDIT = 10
EXTRACT_URLS_PER_CREDIT = {"basic": 5, "advanced": 2.5}


def _normalize(url: str) -> str:
    """Drop the #fragment so page anchors do not become separate pages."""
    return urldefrag(url)[0].rstrip("/")


def _batched(items: Sequence[Any], size: int) -> Iterator[Sequence[Any]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def urls_from_sitemaps(sitemap_urls: Sequence[str]) -> list[str]:
    """Read the site's own sitemaps. Free, exact, and no crawl to time out."""
    seen: dict[str, None] = {}
    for sitemap in sitemap_urls:
        try:
            with urlopen(sitemap, timeout=30) as response:
                raw = response.read().decode("utf-8", "replace")
        except (URLError, OSError) as exc:
            log_warning(f"Could not read {sitemap}: {exc}")
            continue
        found = re.findall(r"<loc>(.*?)</loc>", raw)
        log_info(f"{sitemap} -> {len(found)} URLs")
        for url in found:
            seen.setdefault(_normalize(url.strip()), None)
    return list(seen)


def urls_from_tavily_map(root_url: str, limit: int) -> list[str]:
    """Fall back to Tavily Map for sites that publish no sitemap. Costs credits."""
    log_info(f"Mapping {root_url} with Tavily (limit={limit})...")
    mapper = TavilyMap(
        max_depth=MAP_MAX_DEPTH,
        max_breadth=MAP_MAX_BREADTH,
        limit=limit,
        exclude_paths=EXCLUDE_PATHS,
    )
    started = time.perf_counter()
    response = mapper.invoke({"url": root_url})

    if isinstance(response, str):  # ToolException surfaced as a message
        raise RuntimeError(f"Tavily Map failed: {response}")
    if "error" in response:
        raise RuntimeError(f"Tavily Map failed: {response['error']}")

    root_host = urlparse(root_url).netloc
    seen: dict[str, None] = {}
    for url in response.get("results", []):
        clean = _normalize(url)
        if urlparse(clean).netloc == root_host:
            seen.setdefault(clean, None)

    urls = list(seen)
    log_success(
        f"Mapped {len(urls)} unique URLs in {time.perf_counter() - started:.1f}s"
    )
    return urls


def discover_urls(
    root_url: str, limit: int, refresh: bool, use_map: bool, include: str | None
) -> tuple[list[str], int]:
    """Build the URL list. Returns the URLs and the credits discovery cost."""
    log_header("Stage 1/2 - Discovering documentation URLs")

    if URLS_FILE.exists() and not refresh:
        urls = json.loads(URLS_FILE.read_text(encoding="utf-8"))
        log_success(f"Reusing {len(urls)} URLs from {URLS_FILE} (0 credits)")
        return _filter(urls, include, limit), 0

    if use_map:
        urls = urls_from_tavily_map(root_url, limit)
        cost = round(len(urls) / MAP_PAGES_PER_CREDIT)
    else:
        log_info("Reading the site's own sitemaps (free)...")
        urls = urls_from_sitemaps(SITEMAP_URLS)
        cost = 0
        if not urls:
            log_warning("No sitemap URLs found - falling back to Tavily Map")
            urls = urls_from_tavily_map(root_url, limit)
            cost = round(len(urls) / MAP_PAGES_PER_CREDIT)

    log_success(f"Discovered {len(urls)} URLs ({cost} credits)")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    URLS_FILE.write_text(json.dumps(urls, indent=2), encoding="utf-8")
    log_info(f"Saved the URL list to {URLS_FILE}")
    return _filter(urls, include, limit), cost


def _filter(urls: Sequence[str], include: str | None, limit: int) -> list[str]:
    """Narrow the URL list by regex and count, so scope stays a CLI decision."""
    selected = list(urls)
    if include:
        selected = [u for u in selected if re.search(include, u)]
        log_info(f"--include '{include}' kept {len(selected)} of {len(urls)} URLs")
    if len(selected) > limit:
        log_warning(f"--limit {limit}: taking the first {limit} of {len(selected)}")
        selected = selected[:limit]
    return selected


def report_cost(page_count: int, depth: str, discovery_credits: int) -> None:
    """Log what this scrape costs, so a free-tier budget stays visible."""
    extract_credits = round(page_count / EXTRACT_URLS_PER_CREDIT[depth])
    total = discovery_credits + extract_credits

    log_info(
        f"Cost: {discovery_credits} credits to discover + "
        f"~{extract_credits} to extract {page_count} pages ({depth}) "
        f"= ~{total} credits"
    )
    if total > FREE_TIER_CREDITS:
        log_warning(
            f"That is over the {FREE_TIER_CREDITS}-credit free tier. "
            f"Lower --limit, or use --urls-only to inspect the list first."
        )


def _extract_batch(
    extractor: TavilyExtract, urls: Sequence[str]
) -> list[dict[str, Any]]:
    """Extract one batch, returning one record per successfully fetched page."""
    try:
        response = extractor.invoke({"urls": list(urls)})
    except Exception as exc:  # noqa: BLE001 - one bad batch must not kill the run
        log_warning(f"Extract batch failed ({len(urls)} urls): {exc}")
        return []

    if isinstance(response, str) or "error" in response:
        log_warning(f"Extract batch returned no results: {response}")
        return []

    scraped_at = datetime.now(timezone.utc).isoformat()
    pages: list[dict[str, Any]] = []
    for result in response.get("results", []):
        content = (result.get("raw_content") or "").strip()
        if not content:
            continue
        pages.append(
            {
                "url": result["url"],
                "content": content,
                "scraped_at": scraped_at,
                # Lets a future run re-embed only the pages that actually changed.
                "content_hash": hashlib.sha256(content.encode("utf-8")).hexdigest(),
            }
        )

    failures = response.get("failed_results", [])
    if failures:
        log_warning(f"Tavily could not extract {len(failures)} of {len(urls)} URLs")

    return pages


def extract_pages(urls: Sequence[str], depth: str, out_file) -> int:
    """Fetch every URL and write one JSON record per page to ``out_file``."""
    log_header("Stage 2/2 - Extracting page content")

    batches = list(_batched(urls, EXTRACT_BATCH_SIZE))
    log_info(
        f"Extracting {len(urls)} URLs in {len(batches)} batches "
        f"({EXTRACT_WORKERS} workers, depth={depth})..."
    )

    extractor = TavilyExtract(extract_depth=depth, format="markdown")
    pages: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=EXTRACT_WORKERS) as pool:
        futures = [pool.submit(_extract_batch, extractor, batch) for batch in batches]
        for future in tqdm(
            as_completed(futures), total=len(futures), desc="extract", unit="batch"
        ):
            pages.extend(future.result())

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with out_file.open("w", encoding="utf-8") as handle:
        for page in pages:
            handle.write(json.dumps(page, ensure_ascii=False) + "\n")

    log_success(f"Extracted {len(pages)} of {len(urls)} pages -> {out_file}")
    return len(pages)


def run(
    root_url: str,
    limit: int,
    depth: str,
    refresh: bool,
    urls_only: bool,
    use_map: bool,
    include: str | None,
) -> None:
    urls, discovery_credits = discover_urls(
        root_url, limit=limit, refresh=refresh, use_map=use_map, include=include
    )
    if not urls:
        log_error("No URLs discovered - nothing to scrape")
        return

    report_cost(len(urls), depth, discovery_credits)

    if urls_only:
        log_warning(f"--urls-only: stopping here. Review {URLS_FILE}, then re-run.")
        return

    count = extract_pages(urls, depth=depth, out_file=DOCS_FILE)

    log_header("Scrape complete")
    log_success(f"{count} pages saved to {DOCS_FILE}")
    log_info(f"Next: python ingest.py --source {DOCS_FILE}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scrape docs with Tavily to JSONL")
    parser.add_argument("--url", default=DOCS_ROOT_URL, help="documentation root URL")
    parser.add_argument("--limit", type=int, default=MAP_LIMIT, help="max pages")
    parser.add_argument(
        "--depth",
        default=EXTRACT_DEPTH,
        choices=["basic", "advanced"],
        help="Tavily extract depth (advanced costs 2x)",
    )
    parser.add_argument(
        "--refresh", action="store_true", help="re-map instead of reusing the URL list"
    )
    parser.add_argument(
        "--urls-only",
        action="store_true",
        help="discover and report cost, skip extraction",
    )
    parser.add_argument(
        "--use-map",
        action="store_true",
        help="use Tavily Map instead of the site's sitemaps (costs credits)",
    )
    parser.add_argument(
        "--include", help="regex; keep only URLs matching it, e.g. '/user-guide/'"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        args.url,
        limit=args.limit,
        depth=args.depth,
        refresh=args.refresh,
        urls_only=args.urls_only,
        use_map=args.use_map,
        include=args.include,
    )
