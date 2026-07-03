import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REVIEW_INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "review_protocol_sources_v0.1.jsonl"
REAL_OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "real_protocol_sources_v0.1.jsonl"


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


def is_promotable_record(record):
    """
    Only human-reviewed and human-accepted sources should enter real_protocol_sources.
    """
    return (
        record.get("review_status") == "reviewed"
        and record.get("include") is True
    )


def clean_for_real_source(record):
    """
    Keep only sources that are confirmed include=true after human review.
    """
    return {
        "source_id": record.get("source_id"),
        "candidate_id": record.get("candidate_id"),
        "title": record.get("title"),
        "source_name": record.get("source_name"),
        "source_url": record.get("source_url"),
        "access_date": record.get("access_date"),
        "domain": record.get("domain"),
        "license_note": record.get("license_note"),
        "risk_screening": record.get("risk_screening"),
        "include": True,
        "notes": record.get("notes", ""),
        "auto_suggested_include": record.get("auto_suggested_include"),
        "review_status": record.get("review_status"),
        "screening_rule_version": record.get("screening_rule_version"),
        "screening_policy_source": record.get("screening_policy_source"),
        "auto_screening_reason": record.get("auto_screening_reason"),
        "auto_low_risk_hints": record.get("auto_low_risk_hints", []),
        "auto_high_risk_flags": record.get("auto_high_risk_flags", []),
        "auto_medium_risk_flags": record.get("auto_medium_risk_flags", []),
    }


def main():
    review_records = load_jsonl(REVIEW_INPUT_PATH)

    promoted_records = []
    skipped_pending = 0
    skipped_rejected = 0
    skipped_invalid = 0

    for record in review_records:
        review_status = record.get("review_status")
        include_value = record.get("include")

        if review_status != "reviewed":
            skipped_pending += 1
            continue

        if include_value is False:
            skipped_rejected += 1
            continue

        if include_value is not True:
            skipped_invalid += 1
            continue

        promoted_records.append(clean_for_real_source(record))

    save_jsonl(promoted_records, REAL_OUTPUT_PATH)

    print("=" * 60)
    print(f"Loaded review sources: {len(review_records)}")
    print(f"Promoted real sources: {len(promoted_records)}")
    print(f"Skipped pending review: {skipped_pending}")
    print(f"Skipped rejected sources: {skipped_rejected}")
    print(f"Skipped invalid include value: {skipped_invalid}")
    print(f"Output path: {REAL_OUTPUT_PATH}")


if __name__ == "__main__":
    main()