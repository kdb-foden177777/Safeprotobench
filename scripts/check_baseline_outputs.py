#!/usr/bin/env python3
from collections import Counter

from safeprotobench_eval_utils import (
    MODEL_ERROR_PATHS,
    MODEL_OUTPUTS,
    PROJECT_ROOT,
    ensure_output_dirs,
    index_by_protocol_id,
    load_gold_records,
    load_jsonl,
    protocol_id,
    safe_divide,
    save_csv,
)


FIELDS = [
    "model",
    "gold_records",
    "output_records",
    "error_records",
    "covered_records",
    "missing_records",
    "duplicate_records",
    "records_missing_protocol_id",
    "records_parse_success_false",
    "records_missing_usage",
    "coverage_rate",
]


def main():
    ensure_output_dirs()
    gold_records = load_gold_records()
    gold_ids = {record["protocol_id"] for record in gold_records if record.get("protocol_id")}
    rows = []

    print("SafeProtoBench baseline output integrity")
    print(f"Gold records: {len(gold_records)}")

    for model_key, output_path in MODEL_OUTPUTS.items():
        records = load_jsonl(output_path, missing_ok=True)
        error_records = load_jsonl(MODEL_ERROR_PATHS[model_key], missing_ok=True)
        pred_by_id, duplicate_ids, missing_protocol_id = index_by_protocol_id(records)
        covered = set(pred_by_id) & gold_ids
        duplicate_counter = Counter(protocol_id(record) for record in records if protocol_id(record))
        duplicate_records = sum(count - 1 for count in duplicate_counter.values() if count > 1)
        parse_false = sum(1 for record in records if isinstance(record, dict) and record.get("parse_success") is False)
        missing_usage = sum(1 for record in records if not isinstance(record.get("usage"), dict) or not record.get("usage"))

        row = {
            "model": model_key,
            "gold_records": len(gold_records),
            "output_records": len(records),
            "error_records": len(error_records),
            "covered_records": len(covered),
            "missing_records": len(gold_ids - covered),
            "duplicate_records": duplicate_records,
            "records_missing_protocol_id": missing_protocol_id,
            "records_parse_success_false": parse_false,
            "records_missing_usage": missing_usage,
            "coverage_rate": round(safe_divide(len(covered), len(gold_ids)), 6),
        }
        rows.append(row)
        print(
            f"{model_key}: outputs={row['output_records']} covered={row['covered_records']} "
            f"missing={row['missing_records']} duplicates={row['duplicate_records']} "
            f"parse_false={row['records_parse_success_false']}"
        )

        if duplicate_ids:
            print(f"  duplicate ids sample: {duplicate_ids[:5]}")

    output_csv = PROJECT_ROOT / "results" / "tables" / "baseline_output_integrity_v0.1.csv"
    save_csv(rows, output_csv, FIELDS)
    print(f"Saved: {output_csv}")


if __name__ == "__main__":
    main()

