import json
from pathlib import Path
from datetime import date


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROTOCOLS_IO_PATH = PROJECT_ROOT / "data" / "raw" / "protocols_io_public_candidates_v0.1.jsonl"
OSF_PATH = PROJECT_ROOT / "data" / "raw" / "osf_protocol_candidates_v0.1.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "all_source_candidates_v0.1.jsonl"


def load_jsonl(path):
    records = []

    if not path.exists():
        print(f"[SKIP] File not found: {path}")
        return records

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                print(f"[JSONL ERROR] {path} line {line_number}: {error}")

    return records


def save_jsonl(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def get_dedup_key(record):
    source_name = record.get("source_name", "").lower()

    if source_name == "osf":
        return (
            "osf",
            str(record.get("node_id", "")),
            str(record.get("file_id", "")),
            str(record.get("file_path", "")),
        )

    if source_name == "protocols.io":
        return (
            "protocols.io",
            str(record.get("id", "")),
            str(record.get("guid", "")),
            str(record.get("source_url", "") or record.get("url", "")),
        )

    return (
        source_name,
        str(record.get("source_url", "") or record.get("url", "")),
        str(record.get("title", "")),
    )


def normalize_merged_record(record, merged_index):
    normalized = dict(record)
    normalized["merged_candidate_id"] = f"merged_candidate_{merged_index:06d}"
    normalized["merged_date"] = str(date.today())

    # Keep candidate_id from original source for traceability.
    if "candidate_id" not in normalized or not normalized["candidate_id"]:
        normalized["candidate_id"] = normalized["merged_candidate_id"]

    return normalized


def main():
    protocols_io_records = load_jsonl(PROTOCOLS_IO_PATH)
    osf_records = load_jsonl(OSF_PATH)

    merged = []
    seen = set()
    duplicate_count = 0

    for record in protocols_io_records + osf_records:
        key = get_dedup_key(record)

        if key in seen:
            duplicate_count += 1
            continue

        seen.add(key)
        merged.append(normalize_merged_record(record, len(merged) + 1))

    save_jsonl(merged, OUTPUT_PATH)

    print("=" * 60)
    print(f"Protocols.io input: {len(protocols_io_records)}")
    print(f"OSF input: {len(osf_records)}")
    print(f"Merged output: {len(merged)}")
    print(f"Duplicates skipped: {duplicate_count}")
    print(f"Output path: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()