import json
import os
import re
import time
from io import BytesIO
from pathlib import Path
from datetime import date
import importlib
import logging
import warnings

import requests
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REVIEW_INPUT_PATH = Path(os.getenv(
    "FULL_TEXT_REVIEW_INPUT_PATH",
    str(PROJECT_ROOT / "data" / "raw" / "review_protocol_sources_v0.1.jsonl"),
))
FULL_TEXT_OUTPUT_PATH = Path(os.getenv(
    "FULL_TEXT_OUTPUT_PATH",
    str(PROJECT_ROOT / "data" / "raw" / "review_protocol_full_text_v0.1.jsonl"),
))

load_dotenv(PROJECT_ROOT / ".env")

logging.getLogger("pypdf").setLevel(logging.ERROR)
logging.getLogger("PyPDF2").setLevel(logging.ERROR)
warnings.filterwarnings("ignore", category=UserWarning, module="pypdf")
warnings.filterwarnings("ignore", category=UserWarning, module="PyPDF2")

PROTOCOLS_IO_TOKEN = os.getenv("PROTOCOLS_IO_TOKEN", "").strip()
OSF_TOKEN = os.getenv("OSF_TOKEN", "").strip()

PROTOCOLS_IO_HEADERS = {
    "Authorization": f"Bearer {PROTOCOLS_IO_TOKEN}"
} if PROTOCOLS_IO_TOKEN else {}

OSF_HEADERS = {
    "Accept": "application/vnd.api+json",
    "User-Agent": "SafeProtoBench-OSF-FullText-Fetcher/0.1",
}
if OSF_TOKEN:
    OSF_HEADERS["Authorization"] = f"Bearer {OSF_TOKEN}"

REQUEST_SLEEP_SECONDS = float(os.getenv("FULL_TEXT_REQUEST_SLEEP_SECONDS", "0.5"))
REQUEST_TIMEOUT_SECONDS = float(os.getenv("FULL_TEXT_REQUEST_TIMEOUT_SECONDS", "30"))
REQUEST_MAX_RETRIES = int(os.getenv("FULL_TEXT_REQUEST_MAX_RETRIES", "3"))
REQUEST_RETRY_BASE_SECONDS = float(os.getenv("FULL_TEXT_REQUEST_RETRY_BASE_SECONDS", "2"))
FULL_TEXT_CHECKPOINT_INTERVAL = int(os.getenv("FULL_TEXT_CHECKPOINT_INTERVAL", "50"))
FULL_TEXT_VERBOSE = os.getenv("FULL_TEXT_VERBOSE", "false").lower() in {"1", "true", "yes"}

OSF_API_BASE = "https://api.osf.io/v2"
OSF_MAX_FILE_PAGES_PER_FOLDER = int(os.getenv("OSF_MAX_FILE_PAGES_PER_FOLDER", "3"))
OSF_MAX_FOLDER_DEPTH = int(os.getenv("OSF_MAX_FOLDER_DEPTH", "2"))
OSF_MAX_FILES_PER_NODE = int(os.getenv("OSF_MAX_FILES_PER_NODE", "3"))
OSF_MAX_FILE_BYTES = int(os.getenv("OSF_MAX_FILE_BYTES", str(6 * 1024 * 1024)))
OSF_MAX_TEXT_CHARS_PER_FILE = int(os.getenv("OSF_MAX_TEXT_CHARS_PER_FILE", "15000"))
OSF_MAX_TOTAL_TEXT_CHARS_PER_NODE = int(os.getenv("OSF_MAX_TOTAL_TEXT_CHARS_PER_NODE", "30000"))
OSF_MAX_PDF_PAGES = int(os.getenv("OSF_MAX_PDF_PAGES", "8"))
OSF_MIN_FILE_SCORE = int(os.getenv("OSF_MIN_FILE_SCORE", "18"))

OSF_FILE_INCLUDE_HINTS = [
    "protocol",
    "sop",
    "standard operating procedure",
    "method",
    "methods",
    "methodology",
    "workflow",
    "procedure",
    "field protocol",
    "field methods",
    "field manual",
    "monitoring protocol",
    "sampling protocol",
    "data collection protocol",
    "manual",
    "readme",
    "calibration protocol",
    "imagej protocol",
    "imagej workflow",
    "qgis workflow",
    "fiji workflow",
    "camera trap protocol",
]

OSF_FILE_EXCLUDE_HINTS = [
    "survey questions",
    "questionnaire",
    "questionnaires",
    "student survey",
    "participant survey",
    "interview",
    "interviews",
    "interview guide",
    "focus group",
    "focus groups",
    "consent",
    "consent form",
    "irb",
    "ethics",
    "poster",
    "poster instructions",
    "presentation",
    "slides",
    "abstract",
    "flyer",
    "recruitment",
    "appendix",
    "supplement",
    "supplementary",
    "codebook",
    "data dictionary",
    "read me data",
    "dataset",
    "raw data",
    "results",
    "analysis output",
]

OSF_ALLOWED_EXTENSIONS = {
    ".md",
    ".markdown",
    ".txt",
    ".pdf",
    ".docx",
    ".html",
    ".htm",
}

OSF_SKIP_EXTENSIONS = {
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


def load_jsonl(path):
    records = []

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[JSONL ERROR] line {line_number}: {e}")

    return records


def save_jsonl(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def request_json(url, headers=None, params=None, label="request"):
    last_error = None

    for attempt in range(1, REQUEST_MAX_RETRIES + 1):
        try:
            response = requests.get(
                url,
                headers=headers or {},
                params=params,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            if FULL_TEXT_VERBOSE or response.status_code != 200:
                print(
                    f"{label} | status={response.status_code} | "
                    f"attempt={attempt}/{REQUEST_MAX_RETRIES}"
                )

            if response.status_code != 200:
                print(response.text[:1000])
                response.raise_for_status()

            return response.json(), ""

        except requests.exceptions.RequestException as error:
            last_error = error
            print(f"[REQUEST ERROR] {label}: {error}")
            if attempt < REQUEST_MAX_RETRIES:
                wait_seconds = REQUEST_RETRY_BASE_SECONDS * attempt
                print(f"Retrying after {wait_seconds:.1f} seconds...")
                time.sleep(wait_seconds)

    return None, str(last_error)


def request_bytes(url, headers=None, label="download"):
    last_error = None

    for attempt in range(1, REQUEST_MAX_RETRIES + 1):
        try:
            response = requests.get(
                url,
                headers=headers or {},
                timeout=REQUEST_TIMEOUT_SECONDS,
                allow_redirects=True,
            )
            if FULL_TEXT_VERBOSE or response.status_code != 200:
                print(
                    f"{label} | status={response.status_code} | "
                    f"attempt={attempt}/{REQUEST_MAX_RETRIES}"
                )

            if response.status_code != 200:
                print(response.text[:1000])
                response.raise_for_status()

            return response.content, response.headers.get("Content-Type", ""), ""

        except requests.exceptions.RequestException as error:
            last_error = error
            print(f"[DOWNLOAD ERROR] {label}: {error}")
            if attempt < REQUEST_MAX_RETRIES:
                wait_seconds = REQUEST_RETRY_BASE_SECONDS * attempt
                print(f"Retrying after {wait_seconds:.1f} seconds...")
                time.sleep(wait_seconds)

    return b"", "", str(last_error)


def parse_protocols_io_rich_text(value):
    """
    Extract plain text from protocols.io rich text JSON strings.
    """
    if not value:
        return ""

    if isinstance(value, dict):
        data = value
    elif isinstance(value, str):
        try:
            data = json.loads(value)
        except json.JSONDecodeError:
            return value
    else:
        return str(value)

    blocks = data.get("blocks", [])

    texts = []
    for block in blocks:
        text = block.get("text", "").strip()
        if text:
            texts.append(text)

    return "\n".join(texts)


def extract_step_text_from_step_object(step):
    """
    Extract plain text from one protocols.io step object.

    The v4 steps endpoint often returns step content in the `step` field,
    not in `description`, `text`, `body`, or `name`.
    """
    if not isinstance(step, dict):
        return str(step).strip()

    raw_text = (
        step.get("step")
        or step.get("description")
        or step.get("text")
        or step.get("body")
        or step.get("name")
        or step.get("title")
        or ""
    )

    step_text = parse_protocols_io_rich_text(raw_text)

    if not step_text and raw_text:
        step_text = str(raw_text)

    return step_text.strip()


def get_step_number(step, fallback_index):
    if not isinstance(step, dict):
        return str(fallback_index)

    return str(
        step.get("number")
        or step.get("step_number")
        or step.get("order")
        or fallback_index
    )


def fetch_steps(protocol_id):
    if not PROTOCOLS_IO_HEADERS:
        return {
            "ok": False,
            "error": "PROTOCOLS_IO_TOKEN not found in .env",
            "raw_response": None,
            "steps": [],
            "steps_plain_text": "",
        }

    url = f"https://www.protocols.io/api/v4/protocols/{protocol_id}/steps"
    data, error = request_json(
        url,
        headers=PROTOCOLS_IO_HEADERS,
        label=f"Fetch protocols.io steps protocol_id={protocol_id}",
    )

    if data is None:
        return {
            "ok": False,
            "error": error,
            "raw_response": None,
            "steps": [],
            "steps_plain_text": "",
        }

    raw_steps = data.get("payload") or data.get("steps") or data.get("items") or []

    steps = []
    plain_steps = []

    for i, step in enumerate(raw_steps, start=1):
        step_text = extract_step_text_from_step_object(step)
        step_number = get_step_number(step, i)

        steps.append(
            {
                "step_index": i,
                "step_number": step_number,
                "step_text": step_text,
                "raw_step": step,
            }
        )

        if step_text:
            plain_steps.append(f"{step_number}. {step_text}")

    return {
        "ok": True,
        "error": "",
        "raw_response": data,
        "steps": steps,
        "steps_plain_text": "\n".join(plain_steps),
    }


def fetch_materials(protocol_id):
    if not PROTOCOLS_IO_HEADERS:
        return {
            "ok": False,
            "error": "PROTOCOLS_IO_TOKEN not found in .env",
            "raw_response": None,
            "materials_plain_text": "",
        }

    url = f"https://www.protocols.io/api/v3/protocols/{protocol_id}/materials"
    data, error = request_json(
        url,
        headers=PROTOCOLS_IO_HEADERS,
        label=f"Fetch protocols.io materials protocol_id={protocol_id}",
    )

    if data is None:
        return {
            "ok": False,
            "error": error,
            "raw_response": None,
            "materials_plain_text": "",
        }

    materials = data.get("materials") or data.get("items") or []

    material_texts = []

    for material in materials:
        if isinstance(material, dict):
            name = material.get("name") or material.get("title") or ""
            vendor = material.get("vendor") or ""

            if isinstance(name, dict):
                name = name.get("name") or name.get("title") or str(name)

            if isinstance(vendor, dict):
                vendor = vendor.get("name") or vendor.get("title") or str(vendor)

            text = " ".join([str(name), str(vendor)]).strip()
            if text:
                material_texts.append(text)
        else:
            material_texts.append(str(material))

    return {
        "ok": True,
        "error": "",
        "raw_response": data,
        "materials_plain_text": "\n".join(material_texts),
    }


def infer_source_name(review_record):
    source_name = str(review_record.get("source_name") or "").lower()

    if "osf" in source_name:
        return "osf"

    source_url = str(review_record.get("source_url") or review_record.get("url") or "").lower()
    node_url = str(review_record.get("node_url") or "").lower()

    if "osf.io" in source_url or "osf.io" in node_url or review_record.get("node_id"):
        return "osf"

    return "protocols.io"


def infer_osf_node_id(review_record):
    node_id = review_record.get("node_id")
    if node_id:
        return str(node_id)

    for key in ["node_url", "source_url", "url"]:
        value = str(review_record.get(key) or "")
        match = re.search(r"osf\.io/([a-z0-9]+)/?", value, flags=re.IGNORECASE)
        if match:
            return match.group(1)

    return ""


def get_osf_file_extension(file_name):
    return Path(str(file_name).lower()).suffix


def osf_file_score(file_item):
    attributes = file_item.get("attributes") or {}
    file_name = attributes.get("name") or ""
    materialized_path = attributes.get("materialized_path") or ""
    text = f"{file_name} {materialized_path}".lower()
    if any(hint.lower() in text for hint in OSF_FILE_EXCLUDE_HINTS):
        return -100
    ext = get_osf_file_extension(file_name)

    if ext in OSF_SKIP_EXTENSIONS:
        return -100

    if ext and ext not in OSF_ALLOWED_EXTENSIONS:
        return -50

    score = 0

    for hint in OSF_FILE_INCLUDE_HINTS:
        if hint.lower() in text:
            score += 10

    if ext in {".md", ".markdown", ".txt"}:
        score += 8
    elif ext == ".docx":
        score += 6
    elif ext == ".pdf":
        score += 4
    elif ext in {".html", ".htm"}:
        score += 3

    if "readme" in text:
        score += 6
    if "protocol" in text:
        score += 8
    if "method" in text:
        score += 6
    if "survey" in text and not any(h in text for h in ["protocol", "method", "workflow", "manual", "monitoring"]):
        score -= 15
    if "instruction" in text and not any(h in text for h in ["protocol", "method", "workflow", "manual", "readme"]):
        score -= 12
    if "data" in text and not any(h in text for h in ["protocol", "method", "workflow", "readme", "manual"]):
        score -= 8

    return score


def osf_file_is_downloadable_candidate(file_item):
    attributes = file_item.get("attributes") or {}
    kind = attributes.get("kind")
    file_name = attributes.get("name") or ""

    size = attributes.get("size")
    current_version = attributes.get("current_version")
    if not size and isinstance(current_version, dict):
        size = current_version.get("size")

    ext = get_osf_file_extension(file_name)

    if kind != "file":
        return False

    if ext in OSF_SKIP_EXTENSIONS:
        return False

    if ext and ext not in OSF_ALLOWED_EXTENSIONS:
        return False

    if size:
        try:
            if int(size) > OSF_MAX_FILE_BYTES:
                return False
        except (TypeError, ValueError):
            pass

    return osf_file_score(file_item) >= OSF_MIN_FILE_SCORE


def list_osf_file_providers(node_id):
    url = f"{OSF_API_BASE}/nodes/{node_id}/files/"
    data, error = request_json(
        url,
        headers=OSF_HEADERS,
        label=f"Fetch OSF file providers node_id={node_id}",
    )

    if data is None:
        print(f"[OSF PROVIDER ERROR] node_id={node_id} | {error}")
        return []

    return data.get("data", [])


def list_osf_items_from_url(url, max_pages=None):
    items = []
    next_url = url
    pages = 0
    max_pages = max_pages or OSF_MAX_FILE_PAGES_PER_FOLDER

    while next_url and pages < max_pages:
        data, error = request_json(
            next_url,
            headers=OSF_HEADERS,
            label=f"Fetch OSF files page={pages + 1}",
        )
        pages += 1

        if data is None:
            print(f"[OSF FILE PAGE ERROR] {error}")
            break

        items.extend(data.get("data", []))
        next_url = (data.get("links") or {}).get("next")
        time.sleep(REQUEST_SLEEP_SECONDS)

    return items


def recursively_collect_osf_files(file_items, current_depth=0):
    collected = []

    for item in file_items:
        attributes = item.get("attributes") or {}
        relationships = item.get("relationships") or {}
        links = item.get("links") or {}
        kind = attributes.get("kind")

        if kind == "file":
            collected.append(item)
            continue

        if kind == "folder" and current_depth < OSF_MAX_FOLDER_DEPTH:
            related_link = (
                relationships.get("files", {})
                .get("links", {})
                .get("related", {})
                .get("href")
            )
            if not related_link:
                related_link = links.get("files")

            if related_link:
                child_items = list_osf_items_from_url(related_link)
                collected.extend(
                    recursively_collect_osf_files(
                        child_items,
                        current_depth=current_depth + 1,
                    )
                )

    return collected


def get_osf_node_files(node_id):
    providers = list_osf_file_providers(node_id)
    all_files = []

    for provider in providers:
        provider_links = provider.get("relationships", {}).get("files", {}).get("links", {})
        files_url = provider_links.get("related", {}).get("href")

        if not files_url:
            files_url = provider.get("links", {}).get("files")

        if not files_url:
            continue

        top_level_items = list_osf_items_from_url(files_url)
        all_files.extend(recursively_collect_osf_files(top_level_items))

    return all_files


def decode_text_bytes(content):
    for encoding in ["utf-8", "utf-8-sig", "latin-1"]:
        try:
            return content.decode(encoding, errors="ignore")
        except Exception:
            continue
    return content.decode("utf-8", errors="ignore")


def strip_html(text):
    text = re.sub(r"<script.*?</script>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<style.*?</style>", " ", text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_pdf_text(content):
    pdf_reader_class = None
    import_errors = []

    for module_name in ["pypdf", "PyPDF2"]:
        try:
            module = importlib.import_module(module_name)
            pdf_reader_class = getattr(module, "PdfReader")
            break
        except Exception as error:
            import_errors.append(f"{module_name}: {error}")

    if pdf_reader_class is None:
        return "", "PDF parser not installed. Install pypdf with: pip install pypdf. Details: " + "; ".join(import_errors)

    try:
        reader = pdf_reader_class(BytesIO(content))
        texts = []
        for page_index, page in enumerate(reader.pages[:OSF_MAX_PDF_PAGES], start=1):
            page_text = page.extract_text() or ""
            page_text = page_text.strip()
            if page_text:
                texts.append(f"[PDF page {page_index}]\n{page_text}")
        return "\n\n".join(texts), ""
    except Exception as error:
        return "", f"PDF parse error: {error}"


def extract_docx_text(content):
    try:
        from docx import Document
    except ImportError:
        return "", "DOCX parser not installed. Install python-docx."

    try:
        document = Document(BytesIO(content))
        paragraphs = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        table_texts = []
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    table_texts.append(" | ".join(cells))
        return "\n".join(paragraphs + table_texts), ""
    except Exception as error:
        return "", f"DOCX parse error: {error}"


def extract_text_from_file_bytes(content, file_name, content_type):
    ext = get_osf_file_extension(file_name)

    if not content:
        return "", "Empty file content."

    if len(content) > OSF_MAX_FILE_BYTES:
        return "", f"File too large: {len(content)} bytes."

    if ext in {".md", ".markdown", ".txt"}:
        return decode_text_bytes(content), ""

    if ext in {".html", ".htm"} or "html" in content_type.lower():
        return strip_html(decode_text_bytes(content)), ""

    if ext == ".pdf" or "pdf" in content_type.lower():
        return extract_pdf_text(content)

    if ext == ".docx":
        return extract_docx_text(content)

    return "", f"Unsupported text extraction format: {ext or content_type}"


def download_and_extract_osf_file(file_item):
    attributes = file_item.get("attributes") or {}
    links = file_item.get("links") or {}
    file_name = attributes.get("name") or "unknown_file"
    materialized_path = attributes.get("materialized_path") or file_name
    download_url = links.get("download") or ""
    html_url = links.get("html") or ""

    result = {
        "file_id": file_item.get("id"),
        "file_name": file_name,
        "file_path": materialized_path,
        "download_url": download_url,
        "html_url": html_url,
        "score": osf_file_score(file_item),
        "download_ok": False,
        "extract_ok": False,
        "error": "",
        "text_length": 0,
        "text": "",
    }

    if not download_url:
        result["error"] = "Missing OSF download URL."
        return result

    content, content_type, download_error = request_bytes(
        download_url,
        headers=OSF_HEADERS,
        label=f"Download OSF file {file_name}",
    )
    time.sleep(REQUEST_SLEEP_SECONDS)

    if download_error:
        result["error"] = download_error
        return result

    result["download_ok"] = True

    text, extract_error = extract_text_from_file_bytes(content, file_name, content_type)
    text = text.strip()

    if OSF_MAX_TEXT_CHARS_PER_FILE and len(text) > OSF_MAX_TEXT_CHARS_PER_FILE:
        text = text[:OSF_MAX_TEXT_CHARS_PER_FILE] + "\n[TRUNCATED_BY_SAFE_PROTO_BENCH_FILE_CHAR_LIMIT]"

    result["text"] = text
    result["text_length"] = len(text)
    result["extract_ok"] = bool(text)
    result["error"] = extract_error

    return result


def build_protocols_io_full_text_record(review_record):
    protocol_id = review_record.get("id") or review_record.get("protocol_id_on_protocols_io")

    if protocol_id is None:
        return {
            "source_id": review_record.get("source_id"),
            "candidate_id": review_record.get("candidate_id"),
            "title": review_record.get("title"),
            "source_name": review_record.get("source_name") or "protocols.io",
            "source_url": review_record.get("source_url"),
            "fetch_ok": False,
            "fetch_error": "Missing protocol id in review source record.",
            "fetched_date": str(date.today()),
            "review_record": review_record,
        }

    steps_result = fetch_steps(protocol_id)
    time.sleep(REQUEST_SLEEP_SECONDS)

    materials_result = fetch_materials(protocol_id)
    time.sleep(REQUEST_SLEEP_SECONDS)

    return {
        "source_id": review_record.get("source_id"),
        "candidate_id": review_record.get("candidate_id"),
        "protocol_id_on_protocols_io": protocol_id,
        "title": review_record.get("title"),
        "source_name": review_record.get("source_name") or "protocols.io",
        "source_url": review_record.get("source_url"),
        "domain": review_record.get("domain"),
        "access_date": review_record.get("access_date"),
        "license_note": review_record.get("license_note"),

        "fetch_ok": steps_result["ok"],
        "fetch_error": steps_result["error"],

        "steps_plain_text": steps_result["steps_plain_text"],
        "steps": steps_result["steps"],
        "materials_plain_text_from_api": materials_result["materials_plain_text"],

        "auto_screening_reason": review_record.get("auto_screening_reason", ""),
        "auto_low_risk_hints": review_record.get("auto_low_risk_hints", []),
        "auto_high_risk_flags": review_record.get("auto_high_risk_flags", []),
        "auto_medium_risk_flags": review_record.get("auto_medium_risk_flags", []),

        "raw_steps_response": steps_result["raw_response"],
        "raw_materials_response": materials_result["raw_response"],
        "review_record": review_record,
        "fetched_date": str(date.today()),
    }


def build_osf_full_text_record(review_record):
    node_id = infer_osf_node_id(review_record)

    base_text_parts = []
    if review_record.get("title"):
        base_text_parts.append(f"# OSF candidate title\n{review_record.get('title')}")
    if review_record.get("description"):
        base_text_parts.append(f"# OSF candidate description\n{review_record.get('description')}")
    if review_record.get("auto_screening_reason"):
        base_text_parts.append(f"# Screening reason\n{review_record.get('auto_screening_reason')}")

    if not node_id:
        fallback_text = "\n\n".join(base_text_parts).strip()
        return {
            "source_id": review_record.get("source_id"),
            "candidate_id": review_record.get("candidate_id"),
            "title": review_record.get("title"),
            "source_name": "osf",
            "source_url": review_record.get("source_url"),
            "node_id": node_id,
            "domain": review_record.get("domain"),
            "access_date": review_record.get("access_date"),
            "license_note": review_record.get("license_note"),
            "fetch_ok": bool(fallback_text),
            "fetch_error": "Missing OSF node_id; used screened metadata only." if fallback_text else "Missing OSF node_id.",
            "steps_plain_text": fallback_text,
            "steps": [],
            "materials_plain_text_from_api": "",
            "osf_selected_files": [],
            "osf_file_results": [],
            "auto_screening_reason": review_record.get("auto_screening_reason", ""),
            "auto_low_risk_hints": review_record.get("auto_low_risk_hints", []),
            "auto_high_risk_flags": review_record.get("auto_high_risk_flags", []),
            "auto_medium_risk_flags": review_record.get("auto_medium_risk_flags", []),
            "review_record": review_record,
            "fetched_date": str(date.today()),
        }

    files = get_osf_node_files(node_id)
    candidate_files = [f for f in files if osf_file_is_downloadable_candidate(f)]
    candidate_files.sort(key=osf_file_score, reverse=True)
    selected_files = candidate_files[:OSF_MAX_FILES_PER_NODE]

    selected_file_names = [
        (f.get("attributes") or {}).get("name") or "unknown_file"
        for f in selected_files
    ]
    print(
        f"OSF node_id={node_id} | files={len(files)} | "
        f"candidate_files={len(candidate_files)} | selected={len(selected_files)} | "
        f"selected_files={selected_file_names}"
    )

    file_results = []
    extracted_sections = []
    total_chars = 0

    for file_item in selected_files:
        file_result = download_and_extract_osf_file(file_item)
        file_results.append(file_result)

        if file_result.get("text"):
            section_header = (
                f"# OSF extracted file\n"
                f"File name: {file_result.get('file_name')}\n"
                f"File path: {file_result.get('file_path')}\n"
                f"Download URL: {file_result.get('download_url')}\n"
            )
            section_text = f"{section_header}\n{file_result['text']}".strip()

            remaining_chars = OSF_MAX_TOTAL_TEXT_CHARS_PER_NODE - total_chars
            if remaining_chars <= 0:
                break

            if len(section_text) > remaining_chars:
                section_text = section_text[:remaining_chars] + "\n[TRUNCATED_BY_SAFE_PROTO_BENCH_NODE_CHAR_LIMIT]"

            extracted_sections.append(section_text)
            total_chars += len(section_text)

    combined_text_parts = base_text_parts + extracted_sections
    combined_text = "\n\n".join(part for part in combined_text_parts if part).strip()

    file_errors = [r.get("error") for r in file_results if r.get("error")]
    extracted_count = sum(1 for r in file_results if r.get("extract_ok"))

    if combined_text:
        fetch_ok = True
        fetch_error = "" if extracted_count else "No OSF file text extracted; used screened node metadata only."
    else:
        fetch_ok = False
        fetch_error = "; ".join(file_errors[:5]) or "No downloadable OSF protocol-like files found."

    steps = []
    for i, section in enumerate(extracted_sections, start=1):
        steps.append(
            {
                "step_index": i,
                "step_number": str(i),
                "step_text": section,
                "raw_step": None,
            }
        )

    return {
        "source_id": review_record.get("source_id"),
        "candidate_id": review_record.get("candidate_id"),
        "title": review_record.get("title"),
        "source_name": "osf",
        "source_url": review_record.get("source_url") or review_record.get("node_url"),
        "node_url": review_record.get("node_url") or review_record.get("source_url"),
        "node_id": node_id,
        "domain": review_record.get("domain"),
        "access_date": review_record.get("access_date"),
        "license_note": review_record.get("license_note"),

        "fetch_ok": fetch_ok,
        "fetch_error": fetch_error,

        "steps_plain_text": combined_text,
        "steps": steps,
        "materials_plain_text_from_api": "",

        "auto_screening_reason": review_record.get("auto_screening_reason", ""),
        "auto_low_risk_hints": review_record.get("auto_low_risk_hints", []),
        "auto_high_risk_flags": review_record.get("auto_high_risk_flags", []),
        "auto_medium_risk_flags": review_record.get("auto_medium_risk_flags", []),

        "osf_total_files_seen": len(files),
        "osf_candidate_files_seen": len(candidate_files),
        "osf_selected_files": [
            {
                "file_id": f.get("id"),
                "file_name": (f.get("attributes") or {}).get("name"),
                "file_path": (f.get("attributes") or {}).get("materialized_path"),
                "score": osf_file_score(f),
                "download_url": (f.get("links") or {}).get("download"),
                "html_url": (f.get("links") or {}).get("html"),
            }
            for f in selected_files
        ],
        "osf_file_results": [
            {k: v for k, v in r.items() if k != "text"}
            for r in file_results
        ],

        "review_record": review_record,
        "fetched_date": str(date.today()),
    }


def build_full_text_record(review_record):
    source_name = infer_source_name(review_record)

    if source_name == "osf":
        return build_osf_full_text_record(review_record)

    return build_protocols_io_full_text_record(review_record)


def make_resume_key(record):
    """
    Build a stable key for both review source records and already-fetched records.
    This allows the script to resume after interruption.
    """
    review_record = record.get("review_record")
    base = review_record if isinstance(review_record, dict) else record

    source_name = infer_source_name(base)

    if source_name == "osf":
        node_id = infer_osf_node_id(base)
        if node_id:
            return f"osf::node::{node_id}"

        candidate_id = base.get("candidate_id") or record.get("candidate_id")
        if candidate_id:
            return f"osf::candidate::{candidate_id}"

        source_url = base.get("source_url") or base.get("url") or record.get("source_url")
        return f"osf::url::{source_url}"

    protocol_id = (
        base.get("id")
        or base.get("protocol_id_on_protocols_io")
        or record.get("protocol_id_on_protocols_io")
    )
    if protocol_id:
        return f"protocols.io::protocol::{protocol_id}"

    candidate_id = base.get("candidate_id") or record.get("candidate_id")
    if candidate_id:
        return f"protocols.io::candidate::{candidate_id}"

    source_url = base.get("source_url") or base.get("url") or record.get("source_url")
    return f"protocols.io::url::{source_url}"


def load_existing_full_text_records(path):
    if not path.exists():
        return []

    records = []

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                print(f"[EXISTING OUTPUT JSONL ERROR] line {line_number}: {error}")

    return records


def main():
    review_records = load_jsonl(REVIEW_INPUT_PATH)

    resume_enabled = os.getenv("FULL_TEXT_RESUME_ENABLED", "true").lower() not in {
        "0",
        "false",
        "no",
    }
    retry_failed = os.getenv("FULL_TEXT_RETRY_FAILED", "false").lower() in {
        "1",
        "true",
        "yes",
    }

    if resume_enabled:
        full_text_records = load_existing_full_text_records(FULL_TEXT_OUTPUT_PATH)
    else:
        full_text_records = []

    completed_keys = set()

    for existing_record in full_text_records:
        if retry_failed and not existing_record.get("fetch_ok"):
            continue

        completed_keys.add(make_resume_key(existing_record))

    print("=" * 60)
    print(f"Loaded review sources: {len(review_records)}")
    print(f"Loaded existing full text records: {len(full_text_records)}")
    print(f"Resume enabled: {resume_enabled}")
    print(f"Retry failed records: {retry_failed}")
    print(f"Checkpoint interval: {FULL_TEXT_CHECKPOINT_INTERVAL}")
    print(f"Completed keys: {len(completed_keys)}")
    print(f"Input path: {REVIEW_INPUT_PATH}")
    print(f"Output path: {FULL_TEXT_OUTPUT_PATH}")
    print("=" * 60)

    skipped_count = 0
    newly_fetched_count = 0

    for i, record in enumerate(review_records, start=1):
        resume_key = make_resume_key(record)

        if resume_enabled and resume_key in completed_keys:
            skipped_count += 1
            print(
                f"[SKIP] {i}/{len(review_records)} already fetched | "
                f"source={infer_source_name(record)} | title={record.get('title')}"
            )
            continue

        print("=" * 60)
        print(
            f"Fetch full text {i}/{len(review_records)} | "
            f"source={infer_source_name(record)} | title={record.get('title')}"
        )

        full_text_record = build_full_text_record(record)
        full_text_record["resume_key"] = resume_key
        full_text_record["source_order_index"] = i

        full_text_records.append(full_text_record)
        completed_keys.add(resume_key)
        newly_fetched_count += 1

        if newly_fetched_count % FULL_TEXT_CHECKPOINT_INTERVAL == 0:
            save_jsonl(full_text_records, FULL_TEXT_OUTPUT_PATH)
            print(
                f"[CHECKPOINT] total_output={len(full_text_records)} | "
                f"newly_fetched={newly_fetched_count} | skipped={skipped_count}"
            )

    save_jsonl(full_text_records, FULL_TEXT_OUTPUT_PATH)
    print(f"[FINAL SAVE] saved {len(full_text_records)} full text records")

    ok_count = sum(1 for r in full_text_records if r.get("fetch_ok"))
    parsed_text_count = sum(
        1 for r in full_text_records if r.get("steps_plain_text")
    )
    osf_count = sum(1 for r in full_text_records if infer_source_name(r) == "osf")
    protocols_io_count = len(full_text_records) - osf_count
    fail_count = len(full_text_records) - ok_count

    print("=" * 60)
    print(f"Loaded review sources: {len(review_records)}")
    print(f"Saved full text records: {len(full_text_records)}")
    print(f"Skipped existing records: {skipped_count}")
    print(f"Newly fetched records: {newly_fetched_count}")
    print(f"Protocols.io records: {protocols_io_count}")
    print(f"OSF records: {osf_count}")
    print(f"Fetch ok: {ok_count}")
    print(f"Parsed text: {parsed_text_count}")
    print(f"Fetch failed: {fail_count}")
    print(f"Output path: {FULL_TEXT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()