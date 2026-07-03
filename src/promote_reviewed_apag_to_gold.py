"""
Promote human-reviewed APAG records from review queue to gold and validate the result.

Input:
    data/annotations/real_apag_review_queue_v0.1.jsonl

Output:
    data/annotations/real_apag_gold_v0.1.jsonl

Promotion rule:
    A record is promoted only when:
    - human_decision == "include"
    - human_confirmed is true
    - validator_status is "pass" or "warning"

This script removes review-queue-only fields from the final gold records,
updates annotation metadata to gold, and validates the resulting gold file
against apag_schema_v0.1.json plus basic APAG graph checks.
"""

import json
import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

from jsonschema import Draft202012Validator


PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

SCHEMA_PATH = Path(os.getenv(
    "APAG_SCHEMA_PATH",
    str(PROJECT_ROOT / "schemas" / "apag_schema_v0.1.json"),
))
REVIEW_QUEUE_PATH = Path(os.getenv(
    "APAG_REVIEW_QUEUE_INPUT_PATH",
    str(PROJECT_ROOT / "data" / "annotations" / "real_apag_review_queue_v0.1.jsonl"),
))
GOLD_OUTPUT_PATH = Path(os.getenv(
    "APAG_GOLD_OUTPUT_PATH",
    str(PROJECT_ROOT / "data" / "annotations" / "real_apag_gold_v0.1.jsonl"),
))

PROMOTABLE_VALIDATOR_STATUSES = {"pass", "warning"}
INCLUDE_DECISIONS = {"include", "included", "accept", "accepted", "yes", "true"}

STRICT_AUXILIARY_SCHEMA = os.getenv("APAG_GOLD_STRICT_AUXILIARY_SCHEMA", "false").lower() in {
    "1",
    "true",
    "yes",
}

REVIEW_QUEUE_ONLY_FIELDS = {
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
    "human_notes",
}

AUXILIARY_TOP_LEVEL_FIELDS = {
    "clean_metadata",
}


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    records = []
    errors = []

    if not path.exists():
        return records, [f"File does not exist: {path}"]

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                errors.append(f"line {line_number}: invalid JSONL: {e}")

    return records, errors


def save_jsonl(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def normalize_decision(value):
    if value is None:
        return ""
    return str(value).strip().lower()


def is_promotable(record):
    human_decision = normalize_decision(record.get("human_decision"))
    human_confirmed = record.get("human_confirmed") is True
    validator_status = str(record.get("validator_status", "")).strip().lower()

    return (
        human_decision in INCLUDE_DECISIONS
        and human_confirmed
        and validator_status in PROMOTABLE_VALIDATOR_STATUSES
    )


def strip_auxiliary_fields_for_schema(record):
    if STRICT_AUXILIARY_SCHEMA:
        return record

    if not isinstance(record, dict):
        return record

    return {
        key: value
        for key, value in record.items()
        if key not in AUXILIARY_TOP_LEVEL_FIELDS
    }


def make_gold_record(review_record):
    validator_warnings = review_record.get("validator_warnings", [])
    validator_errors = review_record.get("validator_errors", [])
    validator_summary = review_record.get("validator_summary", {})
    human_review_note = str(review_record.get("human_review_note", "")).strip()
    validator_status = str(review_record.get("validator_status", "")).strip().lower()

    gold_record = {
        key: value
        for key, value in review_record.items()
        if key not in REVIEW_QUEUE_ONLY_FIELDS
    }

    annotation = gold_record.get("annotation", {})
    if not isinstance(annotation, dict):
        annotation = {}

    previous_review_notes = str(annotation.get("review_notes", "")).strip()

    note_parts = []
    if previous_review_notes:
        note_parts.append(previous_review_notes)

    note_parts.append(
        f"Promoted to gold after human confirmation. Validator status before promotion: {validator_status}."
    )

    if human_review_note:
        note_parts.append(f"Human review note: {human_review_note}")

    if validator_warnings:
        note_parts.append(
            "Validator warnings were manually reviewed before gold promotion: "
            + "; ".join(str(item) for item in validator_warnings)
        )
    else:
        note_parts.append("No validator warnings before gold promotion.")

    if validator_summary:
        compact_summary = json.dumps(validator_summary, ensure_ascii=False)
        note_parts.append(f"Validator summary: {compact_summary}")

    if validator_errors:
        note_parts.append(
            "Validator errors were present in review queue and should have blocked promotion: "
            + "; ".join(str(item) for item in validator_errors)
        )

    annotation.update(
        {
            "annotation_status": "gold",
            "annotator_type": "human_revised_llm",
            "annotation_date": str(date.today()),
            "is_gold": True,
            "review_notes": " ".join(note_parts),
        }
    )

    gold_record["annotation"] = annotation

    clean_metadata = gold_record.get("clean_metadata")
    if isinstance(clean_metadata, dict):
        clean_metadata = dict(clean_metadata)
        clean_metadata["gold_promotion_date"] = str(date.today())
        clean_metadata["gold_promotion_validator_status"] = validator_status
        clean_metadata["gold_promotion_human_review_status"] = review_record.get("human_review_status")
        gold_record["clean_metadata"] = clean_metadata

    return gold_record


def format_schema_error(error):
    path = ".".join(str(part) for part in error.absolute_path)
    if not path:
        path = "<root>"
    return f"{path}: {error.message}"


def validate_schema(record, schema_validator):
    schema_record = strip_auxiliary_fields_for_schema(record)
    errors = sorted(schema_validator.iter_errors(schema_record), key=lambda e: list(e.absolute_path))
    return [format_schema_error(error) for error in errors]


def validate_step_sequence(record):
    errors = []
    steps = record.get("steps", [])

    if not isinstance(steps, list):
        return ["steps must be a list"]

    seen_step_ids = set()

    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            errors.append(f"record step #{index}: steps[{index - 1}] must be an object")
            continue

        expected_step_id = f"S{index}"
        actual_step_id = step.get("step_id")
        actual_step_index = step.get("step_index")

        if actual_step_id != expected_step_id:
            errors.append(
                f"record step #{index}: step_id should be {expected_step_id}, got {actual_step_id}"
            )

        if actual_step_index != index:
            errors.append(
                f"record step #{index}: step_index should be {index}, got {actual_step_index}"
            )

        if actual_step_id in seen_step_ids:
            errors.append(f"record step #{index}: duplicate step_id {actual_step_id}")
        seen_step_ids.add(actual_step_id)

        depends_on = step.get("depends_on", [])
        if not isinstance(depends_on, list):
            errors.append(f"record step #{index}: depends_on must be a list")
            continue

        previous_step_ids = {f"S{i}" for i in range(1, index)}
        for dependency in depends_on:
            if dependency not in previous_step_ids:
                errors.append(
                    f"record step #{index}: depends_on contains invalid or future dependency {dependency}"
                )

    return errors


def validate_graph_summary(record):
    errors = []
    graph_summary = record.get("graph_summary", {})
    steps = record.get("steps", [])

    if not isinstance(graph_summary, dict):
        return ["graph_summary must be an object"]

    expected_step_count = len(steps) if isinstance(steps, list) else 0
    actual_step_count = graph_summary.get("step_count")

    if actual_step_count != expected_step_count:
        errors.append(
            f"graph_summary.step_count should be {expected_step_count}, got {actual_step_count}"
        )

    return errors


def validate_annotation_gold_consistency(record):
    errors = []
    annotation = record.get("annotation", {})

    if not isinstance(annotation, dict):
        return ["annotation must be an object"]

    annotation_status = annotation.get("annotation_status")
    annotator_type = annotation.get("annotator_type")
    is_gold = annotation.get("is_gold")

    if annotation_status != "gold":
        errors.append(
            f"gold record should have annotation.annotation_status='gold', got {annotation_status}"
        )

    if annotator_type not in {"human", "human_revised_llm"}:
        errors.append(
            "gold record should have annotation.annotator_type as 'human' or 'human_revised_llm', "
            f"got {annotator_type}"
        )

    if is_gold is not True:
        errors.append(f"gold record should have annotation.is_gold=true, got {is_gold}")

    return errors


def validate_gold_has_no_review_queue_fields(record):
    errors = []
    for field_name in REVIEW_QUEUE_ONLY_FIELDS:
        if field_name in record:
            errors.append(f"gold record still contains review-queue-only field: {field_name}")
    return errors


def validate_safety_uncertainty_consistency(record):
    errors = []
    steps = record.get("steps", [])

    if not isinstance(steps, list):
        return errors

    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            continue

        step_id = step.get("step_id", f"S{index}")
        safety_gate = step.get("safety_gate")
        safety_reason = step.get("safety_reason", "")
        uncertainty = step.get("uncertainty")
        uncertainty_reason = step.get("uncertainty_reason", "")

        if safety_gate != "none" and not str(safety_reason).strip():
            errors.append(f"{step_id}: safety_gate is {safety_gate}, but safety_reason is empty")

        if uncertainty is True and not str(uncertainty_reason).strip():
            errors.append(f"{step_id}: uncertainty is true, but uncertainty_reason is empty")

        if uncertainty is False and str(uncertainty_reason).strip():
            errors.append(f"{step_id}: uncertainty is false, but uncertainty_reason is not empty")

    return errors


def validate_gold_record(record, schema_validator):
    errors = []
    errors.extend(validate_schema(record, schema_validator))
    errors.extend(validate_step_sequence(record))
    errors.extend(validate_graph_summary(record))
    errors.extend(validate_annotation_gold_consistency(record))
    errors.extend(validate_gold_has_no_review_queue_fields(record))
    errors.extend(validate_safety_uncertainty_consistency(record))
    return errors


def main():
    schema = load_json(SCHEMA_PATH)
    schema_validator = Draft202012Validator(schema)
    review_records, load_errors = load_jsonl(REVIEW_QUEUE_PATH)

    print(f"Input review queue: {REVIEW_QUEUE_PATH}")
    print(f"Gold output path: {GOLD_OUTPUT_PATH}")
    print(f"Schema path: {SCHEMA_PATH}")
    print(f"Strict auxiliary schema: {STRICT_AUXILIARY_SCHEMA}")
    print("=" * 80)

    if load_errors:
        for error in load_errors:
            print(f"[LOAD ERROR] {error}")
        return

    gold_records = []
    skipped_records = []

    for index, record in enumerate(review_records, start=1):
        protocol_id = record.get("protocol_id", f"record_{index}")

        if is_promotable(record):
            gold_record = make_gold_record(record)
            gold_records.append(gold_record)
            print(f"[PROMOTE] #{index} {protocol_id}")
        else:
            skipped_records.append(record)
            print(
                f"[SKIP] #{index} {protocol_id} | "
                f"human_decision={record.get('human_decision')} | "
                f"human_confirmed={record.get('human_confirmed')} | "
                f"validator_status={record.get('validator_status')}"
            )

    print("-" * 80)
    print(f"Promoted records: {len(gold_records)}")
    print(f"Skipped records: {len(skipped_records)}")

    print("-" * 80)
    print("Validating promoted gold records...")

    passed = 0
    failed = 0

    for index, gold_record in enumerate(gold_records, start=1):
        protocol_id = gold_record.get("protocol_id", f"gold_record_{index}")
        errors = validate_gold_record(gold_record, schema_validator)

        if errors:
            failed += 1
            print(f"[GOLD FAIL] #{index} {protocol_id}")
            for error in errors:
                print(f"  - {error}")
        else:
            passed += 1
            print(f"[GOLD PASS] #{index} {protocol_id}")

    if failed > 0:
        print("-" * 80)
        print("Gold output was NOT written because at least one promoted record failed validation.")
        print(f"Gold validation finished. Passed: {passed}, Failed: {failed}")
        return

    save_jsonl(gold_records, GOLD_OUTPUT_PATH)

    print("-" * 80)
    print(f"Gold validation finished. Passed: {passed}, Failed: {failed}")
    print(f"Gold records written: {len(gold_records)}")
    print(f"Gold output path: {GOLD_OUTPUT_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    main()