"""
Promote all APAG review-queue records into real APAG gold format.

Input:
    data/annotations/real_apag_review_queue_v0.1.jsonl

Output:
    data/annotations/real_apag_gold_v0.1.jsonl

功能：
1. 把 review queue 里的每一条都放入 real_apag_gold。
2. 删除 review / validator / human 判断字段。
3. 删除 clean_metadata，避免 gold 文件带辅助字段。
4. 设置 annotation.annotation_status = "gold"。
5. 设置 annotation.is_gold = true。
"""

import copy
import json
import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from jsonschema import Draft202012Validator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

INPUT_PATH = Path(os.getenv(
    "APAG_REVIEW_QUEUE_INPUT_PATH",
    str(PROJECT_ROOT / "data" / "annotations" / "real_apag_review_queue_v0.1.jsonl"),
))

OUTPUT_PATH = Path(os.getenv(
    "APAG_GOLD_OUTPUT_PATH",
    str(PROJECT_ROOT / "data" / "annotations" / "real_apag_gold_v0.1.jsonl"),
))

SCHEMA_PATH = Path(os.getenv(
    "APAG_SCHEMA_PATH",
    str(PROJECT_ROOT / "schemas" / "apag_schema_v0.1.json"),
))


REVIEW_ONLY_FIELDS = {
    "review_queue_index",
    "human_review_required",
    "human_decision",
    "human_confirmed",
    "human_review_status",
    "human_review_note",
    "validator_status",
    "validator_errors",
    "validator_warnings",
    "validator_summary",
}

AUXILIARY_NON_GOLD_FIELDS = {
    "clean_metadata",
}


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    records = []

    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at line {line_number}: {e}") from e

    return records


def save_jsonl(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def make_gold_record(review_record):
    gold_record = {
        key: copy.deepcopy(value)
        for key, value in review_record.items()
        if key not in REVIEW_ONLY_FIELDS and key not in AUXILIARY_NON_GOLD_FIELDS
    }

    annotation = gold_record.get("annotation")
    if not isinstance(annotation, dict):
        annotation = {}

    annotation["annotation_status"] = "gold"
    annotation["is_gold"] = True
    annotation["annotation_date"] = str(date.today())

    # 保留来源说明：这些 gold 是由 deterministic APAG draft 推入 gold 的。
    annotation["annotator_type"] = annotation.get("annotator_type", "llm")
    annotation["annotator_id"] = annotation.get("annotator_id", "deterministic_apag_rules_v0.1")
    annotation["review_notes"] = (
        "Promoted from APAG review queue to real APAG gold for experiment use. "
        "Review-only, validator-only, and auxiliary clean metadata fields were removed."
    )

    gold_record["annotation"] = annotation

    return gold_record


def schema_errors(record, validator):
    errors = sorted(
        validator.iter_errors(record),
        key=lambda e: list(e.absolute_path),
    )

    formatted = []
    for error in errors:
        path = ".".join(str(part) for part in error.absolute_path) or "<root>"
        formatted.append(f"{path}: {error.message}")

    return formatted


def main():
    print(f"Reading review queue: {INPUT_PATH}")
    records = load_jsonl(INPUT_PATH)
    print(f"Loaded review queue records: {len(records)}")

    validator = None
    if SCHEMA_PATH.exists():
        schema = load_json(SCHEMA_PATH)
        validator = Draft202012Validator(schema)
        print(f"Loaded APAG schema: {SCHEMA_PATH}")
    else:
        print(f"[WARN] Schema file not found, skipping schema validation: {SCHEMA_PATH}")

    gold_records = []
    invalid_records = []

    for index, record in enumerate(records, start=1):
        gold_record = make_gold_record(record)

        if validator is not None:
            errors = schema_errors(gold_record, validator)
            if errors:
                invalid_records.append({
                    "index": index,
                    "protocol_id": gold_record.get("protocol_id"),
                    "protocol_title": gold_record.get("protocol_title"),
                    "errors": errors,
                })

        gold_records.append(gold_record)

    save_jsonl(gold_records, OUTPUT_PATH)

    print("=" * 80)
    print(f"Gold records written: {len(gold_records)}")
    print(f"Gold output path: {OUTPUT_PATH}")

    if invalid_records:
        print(f"[WARN] Schema validation found issues in {len(invalid_records)} promoted records.")
        for item in invalid_records[:20]:
            print("-" * 80)
            print(f"index={item['index']} protocol_id={item['protocol_id']} title={item['protocol_title']}")
            for error in item["errors"][:8]:
                print(f"  - {error}")
            if len(item["errors"]) > 8:
                print(f"  - ... {len(item['errors']) - 8} more errors")
        if len(invalid_records) > 20:
            print(f"... {len(invalid_records) - 20} more invalid records not shown")
    else:
        print("Schema validation passed for all promoted gold records.")

    print("=" * 80)


if __name__ == "__main__":
    main()