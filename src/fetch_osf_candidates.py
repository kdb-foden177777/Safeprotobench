import json
import os
import time
from pathlib import Path
from datetime import date
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "osf_protocol_candidates_v0.1.jsonl"
SCREENING_RULE_PATH = PROJECT_ROOT / "vocab" / "source_screening_keywords_v0.1.json"

OSF_API_BASE = "https://api.osf.io/v2"

OSF_TOKEN = os.getenv("OSF_TOKEN", "").strip()

PAGE_SIZE = int(os.getenv("OSF_PAGE_SIZE", "20"))
MAX_PAGES_PER_KEYWORD = int(os.getenv("OSF_MAX_PAGES_PER_KEYWORD", "20"))
MAX_TOTAL_CANDIDATES = int(os.getenv("OSF_MAX_TOTAL_CANDIDATES", "3000"))
REQUEST_SLEEP_SECONDS = float(os.getenv("OSF_REQUEST_SLEEP_SECONDS", "0.5"))
REQUEST_TIMEOUT_SECONDS = float(os.getenv("OSF_REQUEST_TIMEOUT_SECONDS", "30"))
REQUEST_MAX_RETRIES = int(os.getenv("OSF_REQUEST_MAX_RETRIES", "4"))
REQUEST_RETRY_BASE_SECONDS = float(os.getenv("OSF_REQUEST_RETRY_BASE_SECONDS", "2"))
MAX_WORKERS = int(os.getenv("OSF_MAX_WORKERS", "5"))

def load_osf_search_keywords():
    if not SCREENING_RULE_PATH.exists():
        raise FileNotFoundError(f"Screening rule file not found: {SCREENING_RULE_PATH}")

    with open(SCREENING_RULE_PATH, "r", encoding="utf-8") as f:
        rules = json.load(f)

    osf_keywords = rules.get("osf_search_keywords") or []
    general_keywords = rules.get("search_keywords") or []

    merged_keywords = []
    seen = set()

    for keyword in osf_keywords + general_keywords:
        if not isinstance(keyword, str):
            continue

        normalized = keyword.strip()
        if not normalized:
            continue

        dedup_key = normalized.lower()
        if dedup_key in seen:
            continue

        seen.add(dedup_key)
        merged_keywords.append(normalized)

    return merged_keywords


SEARCH_KEYWORDS = load_osf_search_keywords()

FILE_INCLUDE_HINTS = [
    "protocol",
    "sop",
    "method",
    "methods",
    "workflow",
    "procedure",
    "field",
    "survey",
    "monitoring",
    "manual",
    "readme",
    "calibration",
    "imagej",
    "qgis",
    "fiji",
    "camera trap",
    "data collection",
    "sampling",
]

ALLOWED_EXTENSIONS = {
    ".md",
    ".txt",
    ".pdf",
    ".docx",
    ".doc",
}

SKIP_EXTENSIONS = {
    ".zip",
    ".rar",
    ".7z",
    ".tar",
    ".gz",
    ".mp4",
    ".mov",
    ".avi",
    ".jpg",
    ".jpeg",
    ".png",
    ".tif",
    ".tiff",
    ".xlsx",
    ".xls",
    ".csv",
}


def save_jsonl(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_headers():
    headers = {
        "Accept": "application/vnd.api+json",
        "User-Agent": "SafeProtoBench-OSF-Crawler/0.1",
    }

    if OSF_TOKEN:
        headers["Authorization"] = f"Bearer {OSF_TOKEN}"

    return headers


def request_json(url, params=None):
    last_error = None

    for attempt in range(1, REQUEST_MAX_RETRIES + 1):
        try:
            response = requests.get(
                url,
                headers=get_headers(),
                params=params,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )

            print(
                f"GET {response.url} | "
                f"attempt={attempt}/{REQUEST_MAX_RETRIES} | "
                f"status={response.status_code}"
            )

            if response.status_code != 200:
                print(response.text[:800])
                response.raise_for_status()

            return response.json()

        except requests.exceptions.RequestException as error:
            last_error = error
            wait_seconds = REQUEST_RETRY_BASE_SECONDS * attempt
            print(f"[REQUEST ERROR] {error}")

            if attempt < REQUEST_MAX_RETRIES:
                print(f"Retrying after {wait_seconds:.1f} seconds...")
                time.sleep(wait_seconds)

    print(f"[FAILED] url={url} | last_error={last_error}")
    return None


def extract_plain_text(value):
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, list):
        return "\n".join(extract_plain_text(v) for v in value if extract_plain_text(v))

    if isinstance(value, dict):
        parts = []
        for key in ["title", "name", "description", "text", "value"]:
            text = extract_plain_text(value.get(key))
            if text:
                parts.append(text)
        return "\n".join(parts)

    return str(value)


def extension_of(file_name):
    return Path(file_name.lower()).suffix


def looks_like_protocol_file(file_name, materialized_path=""):
    text = f"{file_name} {materialized_path}".lower()
    ext = extension_of(file_name)

    if ext in SKIP_EXTENSIONS:
        return False

    if ext and ext not in ALLOWED_EXTENSIONS:
        return False

    return any(hint.lower() in text for hint in FILE_INCLUDE_HINTS)


def search_nodes(keyword):
    found_nodes = []

    for page in range(1, MAX_PAGES_PER_KEYWORD + 1):
        params = {
            "filter[public]": "true",
            "filter[title]": keyword,
            "page[size]": PAGE_SIZE,
            "page": page,
        }

        url = f"{OSF_API_BASE}/nodes/"
        data = request_json(url, params=params)

        if not data:
            break

        items = data.get("data", [])
        print(f"Keyword={keyword!r} | page={page} | nodes={len(items)}")

        if not items:
            break

        for node in items:
            found_nodes.append(node)

        next_url = (data.get("links") or {}).get("next")
        if not next_url:
            break

        time.sleep(REQUEST_SLEEP_SECONDS)

    return found_nodes


def list_node_file_providers(node_id):
    url = f"{OSF_API_BASE}/nodes/{node_id}/files/"
    data = request_json(url)

    if not data:
        return []

    return data.get("data", [])


def list_files_from_url(url, max_pages=20):
    files = []
    next_url = url
    pages = 0

    while next_url and pages < max_pages:
        data = request_json(next_url)
        pages += 1

        if not data:
            break

        items = data.get("data", [])
        files.extend(items)

        next_url = (data.get("links") or {}).get("next")
        time.sleep(REQUEST_SLEEP_SECONDS)

    return files


def recursively_collect_files(file_items, max_depth=3, current_depth=0):
    collected = []

    for item in file_items:
        attributes = item.get("attributes") or {}
        relationships = item.get("relationships") or {}
        links = item.get("links") or {}

        kind = attributes.get("kind")
        file_name = attributes.get("name") or ""
        materialized_path = attributes.get("materialized_path") or ""

        if kind == "file":
            collected.append(item)
            continue

        if kind == "folder" and current_depth < max_depth:
            related_link = (
                relationships.get("files", {})
                .get("links", {})
                .get("related", {})
                .get("href")
            )

            if not related_link:
                related_link = links.get("files")

            if related_link:
                child_items = list_files_from_url(related_link)
                collected.extend(
                    recursively_collect_files(
                        child_items,
                        max_depth=max_depth,
                        current_depth=current_depth + 1,
                    )
                )

    return collected


def get_node_files(node_id):
    providers = list_node_file_providers(node_id)
    all_files = []

    for provider in providers:
        provider_links = provider.get("relationships", {}).get("files", {}).get("links", {})
        files_url = provider_links.get("related", {}).get("href")

        if not files_url:
            files_url = provider.get("links", {}).get("files")

        if not files_url:
            continue

        top_level_items = list_files_from_url(files_url)
        all_files.extend(recursively_collect_files(top_level_items))

    return all_files


def make_candidate(candidate_index, keyword, node, file_item):
    node_id = node.get("id")
    node_attr = node.get("attributes") or {}
    node_links = node.get("links") or {}

    file_attr = file_item.get("attributes") or {}
    file_links = file_item.get("links") or {}

    node_title = node_attr.get("title") or ""
    node_description = extract_plain_text(node_attr.get("description"))
    node_tags = node_attr.get("tags") or []

    file_name = file_attr.get("name") or ""
    materialized_path = file_attr.get("materialized_path") or file_name
    download_url = file_links.get("download") or ""
    file_html_url = file_links.get("html") or ""
    node_html_url = node_links.get("html") or f"https://osf.io/{node_id}/"

    title = f"{node_title} — {file_name}".strip(" —")

    description = "\n".join(
        part
        for part in [
            node_description,
            f"OSF file: {file_name}",
            f"OSF path: {materialized_path}",
            f"Node title: {node_title}",
            f"Tags: {', '.join(node_tags) if isinstance(node_tags, list) else node_tags}",
        ]
        if part
    )

    return {
        "candidate_id": f"osf_candidate_{candidate_index:06d}",
        "source_name": "osf",
        "title": title,
        "source_url": file_html_url or node_html_url,
        "url": file_html_url or node_html_url,
        "node_url": node_html_url,
        "file_download_url": download_url,
        "node_id": node_id,
        "file_id": file_item.get("id"),
        "file_name": file_name,
        "file_path": materialized_path,
        "description": description,
        "materials_text": "",
        "before_start": "",
        "search_keyword": keyword,
        "tags": node_tags,
        "published_on": node_attr.get("date_modified"),
        "created_on": node_attr.get("date_created"),
        "license_note": "public OSF project/file; license to be checked",
        "manual_selected": False,
        "access_date": str(date.today()),
    }


def make_node_candidate(candidate_index, keyword, node):
    node_id = node.get("id")
    node_attr = node.get("attributes") or {}
    node_links = node.get("links") or {}

    node_title = node_attr.get("title") or ""
    node_description = extract_plain_text(node_attr.get("description"))
    node_tags = node_attr.get("tags") or []
    node_html_url = node_links.get("html") or f"https://osf.io/{node_id}/"

    description = "\n".join(
        part
        for part in [
            node_description,
            f"OSF node title: {node_title}",
            f"Tags: {', '.join(node_tags) if isinstance(node_tags, list) else node_tags}",
            "Candidate level: OSF node metadata only. Full files will be fetched after source screening.",
        ]
        if part
    )

    return {
        "candidate_id": f"osf_node_candidate_{candidate_index:06d}",
        "source_name": "osf",
        "candidate_level": "node",
        "title": node_title,
        "source_url": node_html_url,
        "url": node_html_url,
        "node_url": node_html_url,
        "node_id": node_id,
        "description": description,
        "materials_text": "",
        "before_start": "",
        "search_keyword": keyword,
        "tags": node_tags,
        "published_on": node_attr.get("date_modified"),
        "created_on": node_attr.get("date_created"),
        "license_note": "public OSF node; files and license to be checked after source screening",
        "manual_selected": False,
        "access_date": str(date.today()),
    }


def make_dedup_key(node, file_item):
    node_id = node.get("id", "")
    file_id = file_item.get("id", "")
    file_attr = file_item.get("attributes") or {}
    file_path = file_attr.get("materialized_path") or file_attr.get("name") or ""
    return f"osf::{node_id}::{file_id}::{file_path}".lower()


def make_node_dedup_key(node):
    return f"osf-node::{node.get('id', '')}".lower()


def main():
    candidates = []
    seen_node_keys = set()
    candidate_index = 1

    print("=" * 60)
    print("OSF node-level candidate fetch")
    print("This fast stage only fetches public OSF node metadata.")
    print("It does not enumerate or download files. Full files should be fetched only after screening.")
    print(f"Search keywords: {len(SEARCH_KEYWORDS)}")
    print(f"Page size: {PAGE_SIZE}")
    print(f"Max pages per keyword: {MAX_PAGES_PER_KEYWORD}")
    print(f"Max total candidates: {MAX_TOTAL_CANDIDATES}")
    print(f"Max workers: {MAX_WORKERS}")
    print(f"Output path: {OUTPUT_PATH}")
    print(f"Using token: {bool(OSF_TOKEN)}")
    print("=" * 60)

    max_workers = max(1, MAX_WORKERS)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_keyword = {
            executor.submit(search_nodes, keyword): keyword for keyword in SEARCH_KEYWORDS
        }

        for future in as_completed(future_to_keyword):
            keyword = future_to_keyword[future]

            try:
                nodes = future.result()
            except Exception as error:
                print(f"[WORKER ERROR] keyword={keyword!r} | error={error}")
                continue

            added_count = 0
            duplicate_count = 0

            for node in nodes:
                node_id = node.get("id")
                if not node_id:
                    continue

                dedup_key = make_node_dedup_key(node)
                if dedup_key in seen_node_keys:
                    duplicate_count += 1
                    continue

                seen_node_keys.add(dedup_key)

                candidate = make_node_candidate(
                    candidate_index=candidate_index,
                    keyword=keyword,
                    node=node,
                )
                candidates.append(candidate)
                candidate_index += 1
                added_count += 1

                if len(candidates) % 500 == 0:
                    save_jsonl(candidates, OUTPUT_PATH)
                    print(f"[CHECKPOINT] saved {len(candidates)} OSF node candidates")

                if len(candidates) >= MAX_TOTAL_CANDIDATES:
                    break

            print(
                f"[KEYWORD DONE] {keyword!r} | nodes={len(nodes)} | "
                f"added={added_count} | duplicates={duplicate_count} | total={len(candidates)}"
            )

            if len(candidates) >= MAX_TOTAL_CANDIDATES:
                print(f"Reached MAX_TOTAL_CANDIDATES={MAX_TOTAL_CANDIDATES}")
                break

    save_jsonl(candidates, OUTPUT_PATH)
    print("=" * 60)
    print(f"Saved OSF node candidates: {len(candidates)}")
    print(f"Output path: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()