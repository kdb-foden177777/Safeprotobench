import json
import os
import time
from pathlib import Path
from datetime import date
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "protocols_io_public_candidates_v0.1.jsonl"
SCREENING_RULE_PATH = PROJECT_ROOT / "vocab" / "source_screening_keywords_v0.1.json"

load_dotenv(PROJECT_ROOT / ".env")

TOKEN = os.getenv("PROTOCOLS_IO_TOKEN")

if not TOKEN:
    raise RuntimeError("PROTOCOLS_IO_TOKEN not found in .env")


HEADERS = {
    "Authorization": f"Bearer {TOKEN}"
}




PAGE_SIZE = int(os.getenv("PROTOCOLS_IO_PAGE_SIZE", "20"))
MAX_PAGES_PER_KEYWORD = int(os.getenv("PROTOCOLS_IO_MAX_PAGES_PER_KEYWORD", "30"))
MAX_EMPTY_PAGES_PER_KEYWORD = int(os.getenv("PROTOCOLS_IO_MAX_EMPTY_PAGES_PER_KEYWORD", "2"))
MAX_TOTAL_CANDIDATES = int(os.getenv("PROTOCOLS_IO_MAX_TOTAL_CANDIDATES", "3000"))
REQUEST_SLEEP_SECONDS = float(os.getenv("PROTOCOLS_IO_REQUEST_SLEEP_SECONDS", "0.5"))
REQUEST_TIMEOUT_SECONDS = float(os.getenv("PROTOCOLS_IO_REQUEST_TIMEOUT_SECONDS", "30"))
REQUEST_MAX_RETRIES = int(os.getenv("PROTOCOLS_IO_REQUEST_MAX_RETRIES", "5"))
REQUEST_RETRY_BASE_SECONDS = float(os.getenv("PROTOCOLS_IO_REQUEST_RETRY_BASE_SECONDS", "3"))
MAX_FAILED_PAGES_PER_KEYWORD = int(os.getenv("PROTOCOLS_IO_MAX_FAILED_PAGES_PER_KEYWORD", "2"))
CHECKPOINT_EVERY_CANDIDATES = int(os.getenv("PROTOCOLS_IO_CHECKPOINT_EVERY_CANDIDATES", "500"))

ENABLE_PUBLIC_BROWSE = os.getenv("PROTOCOLS_IO_ENABLE_PUBLIC_BROWSE", "false").lower() in {
    "1",
    "true",
    "yes",
    "y",
}
MAX_PUBLIC_BROWSE_PAGES = int(os.getenv("PROTOCOLS_IO_MAX_PUBLIC_BROWSE_PAGES", "2000"))
MAX_WORKERS = int(os.getenv("PROTOCOLS_IO_MAX_WORKERS", "5"))

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_jsonl(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def fetch_protocols_by_keyword(keyword=None, page_id=1):
    """
    Fetch one page of public protocols.io protocols.

    If keyword is provided, this uses keyword search:
    /api/v3/protocols?filter=public&key=...

    If keyword is None or empty, this uses public browse mode:
    /api/v3/protocols?filter=public

    Public browse is optional. In our current protocols.io tests, public browse
    did not substantially increase unique candidates, so it is disabled by
    default and keyword search is the main collection mode.

    For large-scale collection, transient SSL/network failures are expected.
    This function retries failed pages instead of letting one failed request
    terminate the full collection run.
    """
    url = "https://www.protocols.io/api/v3/protocols"

    params = {
        "filter": "public",
        "page_size": PAGE_SIZE,
        "page_id": page_id,
    }

    if keyword:
        params["key"] = keyword

    search_label = keyword if keyword else "<public-browse>"
    last_error = None

    for attempt in range(1, REQUEST_MAX_RETRIES + 1):
        try:
            response = requests.get(
                url,
                headers=HEADERS,
                params=params,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )

            print(
                f"Search={search_label!r} | page_id={page_id} | "
                f"attempt={attempt}/{REQUEST_MAX_RETRIES} | "
                f"status={response.status_code}"
            )

            if response.status_code != 200:
                print(response.text[:1000])
                response.raise_for_status()

            return response.json()

        except requests.exceptions.RequestException as error:
            last_error = error
            wait_seconds = REQUEST_RETRY_BASE_SECONDS * attempt
            print(
                f"[REQUEST ERROR] search={search_label!r} | page_id={page_id} | "
                f"attempt={attempt}/{REQUEST_MAX_RETRIES} | error={error}"
            )

            if attempt < REQUEST_MAX_RETRIES:
                print(f"Retrying after {wait_seconds:.1f} seconds...")
                time.sleep(wait_seconds)

    print(
        f"[SKIP PAGE] search={search_label!r} | page_id={page_id} | "
        f"failed after {REQUEST_MAX_RETRIES} attempts | last_error={last_error}"
    )
    return None


def make_source_url(item):
    """
    Try to build a stable public source URL from available protocols.io fields.
    """
    if item.get("url"):
        return item.get("url")

    if item.get("link"):
        return item.get("link")

    uri = item.get("uri")
    if uri:
        return f"https://www.protocols.io/view/{uri}"

    return ""


def normalize_candidate(item, index, search_keyword):
    return {
        "candidate_id": f"pio_candidate_{index:05d}",
        "source_name": "protocols.io",
        "search_keyword": search_keyword,
        "title": item.get("title"),
        "doi": item.get("doi"),
        "url": make_source_url(item),
        "uri": item.get("uri"),
        "guid": item.get("guid"),
        "id": item.get("id"),
        "version_id": item.get("version_id"),
        "published_on": item.get("published_on"),
        "created_on": item.get("created_on"),
        "public": item.get("public"),
        "description": item.get("description"),
        "materials_text": item.get("materials_text"),
        "before_start": item.get("before_start"),
        "raw_keys": list(item.keys()),
        "collected_date": str(date.today()),
        "raw_item": item,
    }


def get_unique_id(item):
    return (
        item.get("id")
        or item.get("guid")
        or item.get("doi")
        or item.get("uri")
        or item.get("url")
        or item.get("link")
        or item.get("title")
    )


def crawl_search_items(search_keyword, max_pages, search_name):
    """
    Crawl one search stream and return raw items with the search name that found them.

    This function does not touch the global output list. It is safe to run in a
    worker thread. Final de-duplication and candidate_id assignment are handled
    in main().
    """
    collected = []
    empty_page_count = 0
    failed_page_count = 0

    for page_id in range(1, max_pages + 1):
        data = fetch_protocols_by_keyword(keyword=search_keyword, page_id=page_id)

        if data is None:
            failed_page_count += 1
            print(
                f"Failed pages for {search_name!r}: "
                f"{failed_page_count}/{MAX_FAILED_PAGES_PER_KEYWORD}"
            )

            if failed_page_count >= MAX_FAILED_PAGES_PER_KEYWORD:
                print(f"[SKIP SEARCH] search={search_name!r} after repeated page failures")
                break

            time.sleep(REQUEST_SLEEP_SECONDS)
            continue

        failed_page_count = 0
        items = data.get("items", [])
        print(f"Items for {search_name!r} on page {page_id}: {len(items)}")

        if not items:
            empty_page_count += 1
            print(
                f"Empty pages for {search_name!r}: "
                f"{empty_page_count}/{MAX_EMPTY_PAGES_PER_KEYWORD}"
            )

            if empty_page_count >= MAX_EMPTY_PAGES_PER_KEYWORD:
                break

            time.sleep(REQUEST_SLEEP_SECONDS)
            continue

        empty_page_count = 0
        collected.extend((search_name, item) for item in items)

        pagination = data.get("pagination") or {}
        total_pages = pagination.get("total_pages")

        if total_pages is not None and page_id >= int(total_pages):
            break

        time.sleep(REQUEST_SLEEP_SECONDS)

    return collected


def main():
    all_candidates = []
    seen_ids = set()
    candidate_index = 1
    screening_rules = load_json(SCREENING_RULE_PATH)
    search_keywords = screening_rules.get("search_keywords", [])

    if not search_keywords:
        raise RuntimeError(
            f"No search_keywords found in screening rule file: {SCREENING_RULE_PATH}"
        )

    def save_checkpoint_if_needed():
        if (
            CHECKPOINT_EVERY_CANDIDATES > 0
            and len(all_candidates) > 0
            and len(all_candidates) % CHECKPOINT_EVERY_CANDIDATES == 0
        ):
            save_jsonl(all_candidates, OUTPUT_PATH)
            print(f"[CHECKPOINT] Saved {len(all_candidates)} candidates to {OUTPUT_PATH}")

    def print_summary():
        print("=" * 60)
        print(f"Search keywords: {len(search_keywords)}")
        print(f"Search rule file: {SCREENING_RULE_PATH}")
        print(f"Public browse enabled: {ENABLE_PUBLIC_BROWSE}")
        print(f"Max public browse pages: {MAX_PUBLIC_BROWSE_PAGES}")
        print(f"Keyword max workers: {MAX_WORKERS}")
        print(f"Page size: {PAGE_SIZE}")
        print(f"Max pages per keyword: {MAX_PAGES_PER_KEYWORD}")
        print(f"Max empty pages per keyword: {MAX_EMPTY_PAGES_PER_KEYWORD}")
        print(f"Max total candidates: {MAX_TOTAL_CANDIDATES}")
        print(f"Request sleep seconds: {REQUEST_SLEEP_SECONDS}")
        print(f"Request timeout seconds: {REQUEST_TIMEOUT_SECONDS}")
        print(f"Request max retries: {REQUEST_MAX_RETRIES}")
        print(f"Request retry base seconds: {REQUEST_RETRY_BASE_SECONDS}")
        print(f"Max failed pages per keyword: {MAX_FAILED_PAGES_PER_KEYWORD}")
        print(f"Checkpoint every candidates: {CHECKPOINT_EVERY_CANDIDATES}")
        print(f"Saved unique candidates: {len(all_candidates)}")
        print(f"Output path: {OUTPUT_PATH}")

    def add_raw_items(raw_items):
        nonlocal candidate_index

        added_count = 0
        duplicate_count = 0

        for search_name, item in raw_items:
            unique_id = get_unique_id(item)

            if unique_id in seen_ids:
                duplicate_count += 1
                continue

            seen_ids.add(unique_id)

            candidate = normalize_candidate(
                item=item,
                index=candidate_index,
                search_keyword=search_name,
            )
            all_candidates.append(candidate)
            candidate_index += 1
            added_count += 1

            save_checkpoint_if_needed()

            if len(all_candidates) >= MAX_TOTAL_CANDIDATES:
                break

        return added_count, duplicate_count

    print_summary()

    if ENABLE_PUBLIC_BROWSE:
        print("=" * 60)
        print("Starting optional public browse mode without keyword search")
        public_items = crawl_search_items(
            search_keyword=None,
            max_pages=MAX_PUBLIC_BROWSE_PAGES,
            search_name="<public-browse>",
        )
        added_count, duplicate_count = add_raw_items(public_items)
        print(
            f"Public browse finished | added: {added_count} | "
            f"duplicates skipped: {duplicate_count} | total unique: {len(all_candidates)}"
        )

        if len(all_candidates) >= MAX_TOTAL_CANDIDATES:
            print(f"Reached MAX_TOTAL_CANDIDATES={MAX_TOTAL_CANDIDATES}")
            save_jsonl(all_candidates, OUTPUT_PATH)
            print_summary()
            return

    print("=" * 60)
    print(f"Starting concurrent keyword search mode with max_workers={MAX_WORKERS}")

    max_workers = max(1, MAX_WORKERS)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_keyword = {
            executor.submit(
                crawl_search_items,
                keyword,
                MAX_PAGES_PER_KEYWORD,
                keyword,
            ): keyword
            for keyword in search_keywords
        }

        for future in as_completed(future_to_keyword):
            keyword = future_to_keyword[future]
            try:
                raw_items = future.result()
            except Exception as error:
                print(f"[WORKER ERROR] keyword={keyword!r} | error={error}")
                continue

            added_count, duplicate_count = add_raw_items(raw_items)
            print(
                f"Finished keyword={keyword!r} | raw items: {len(raw_items)} | "
                f"added: {added_count} | duplicates skipped: {duplicate_count} | "
                f"total unique: {len(all_candidates)}"
            )

            if len(all_candidates) >= MAX_TOTAL_CANDIDATES:
                print(f"Reached MAX_TOTAL_CANDIDATES={MAX_TOTAL_CANDIDATES}")
                break

    save_jsonl(all_candidates, OUTPUT_PATH)
    print_summary()


if __name__ == "__main__":
    main()