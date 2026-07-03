

"""
Promote human-confirmed real protocol drafts into the formal SafeProtoBench v0.1 dataset.

Input:
    data/processed/real_protocols_draft_v0.1.jsonl

Output:
    data/processed/real_protocols_v0.1.jsonl

Only records manually confirmed by the human reviewer are promoted.

This promotion step preserves near-final LLM-cleaned fields so downstream APAG generation
can use protocol_steps, materials_or_inputs, outputs_or_records, key_parameters,
safety_notes, quality_score, source_text_type, and source provenance.
"""

import json
from pathlib import Path
from datetime import date


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "real_protocols_draft_v0.1.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "real_protocols_v0.1.jsonl"


INCLUDE_DECISIONS = {"include", "included", "accept", "accepted", "true", "yes"}
REJECT_DECISIONS = {"exclude", "excluded", "reject", "rejected", "false", "no"}

REVIEW_ONLY_FIELDS = {
    "human_decision",
    "human_confirmed",
    "human_review_status",
    "human_notes",
    "human_review_note",
}

PROMOTED_CLEAN_FIELDS = [
    "protocol_title_clean",
    "original_protocol_title",
    "source_text_type",
    "exclusion_category",
    "quality_score",
    "needs_human_review",
    "protocol_steps",
    "materials_or_inputs",
    "outputs_or_records",
    "key_parameters",
    "safety_notes",
    "osf_selected_files",
    "osf_file_results",
    "node_id",
    "resume_key",
]


def load_jsonl(path):
    records = []

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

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


def normalize_human_decision(record):
    decision = record.get("human_decision")

    if decision is None:
        return None

    decision = str(decision).strip().lower()

    if decision in INCLUDE_DECISIONS:
        return "include"

    if decision in REJECT_DECISIONS:
        return "exclude"

    return decision


def is_human_confirmed_include(record):
    decision = normalize_human_decision(record)
    human_confirmed = bool(record.get("human_confirmed"))
    human_review_status = str(record.get("human_review_status", "")).strip().lower()

    if decision == "include":
        return True

    if human_confirmed and human_review_status in {"confirmed", "accepted", "include", "included"}:
        return True

    return False


def is_rejected_by_human(record):
    decision = normalize_human_decision(record)
    human_review_status = str(record.get("human_review_status", "")).strip().lower()

    if decision == "exclude":
        return True

    if human_review_status in {"rejected", "exclude", "excluded"}:
        return True

    return False


def normalize_string_list(value):
    if value is None:
        return []

    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]

    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        return [line.strip(" -\t") for line in text.splitlines() if line.strip(" -\t")]

    return [str(value).strip()] if str(value).strip() else []


def normalized_protocol_steps(draft_record):
    protocol_steps = normalize_string_list(draft_record.get("protocol_steps"))

    if protocol_steps:
        return protocol_steps

    protocol_text = str(draft_record.get("protocol_text", "")).strip()
    if not protocol_text:
        return []

    lines = []
    for line in protocol_text.splitlines():
        line = line.strip()
        if not line:
            continue
        line = line.lstrip("0123456789.、)） ").strip()
        if line:
            lines.append(line)

    return lines


def normalized_protocol_text(draft_record):
    protocol_text = str(draft_record.get("protocol_text", "")).strip()
    if protocol_text:
        return protocol_text

    protocol_steps = normalized_protocol_steps(draft_record)
    return "\n".join(
        f"{index}. {step}" for index, step in enumerate(protocol_steps, start=1)
    )


def quality_score_value(draft_record):
    try:
        value = int(draft_record.get("quality_score", 0))
    except (TypeError, ValueError):
        value = 0
    return max(0, min(5, value))


def has_required_content(record):
    protocol_text = normalized_protocol_text(record)
    protocol_title = str(record.get("protocol_title", "") or record.get("protocol_title_clean", "")).strip()
    protocol_steps = normalized_protocol_steps(record)

    return bool(protocol_text) and bool(protocol_title) and bool(protocol_steps)


def make_final_record(draft_record, final_index):
    protocol_steps = normalized_protocol_steps(draft_record)
    protocol_text = normalized_protocol_text(draft_record)
    protocol_title = (
        draft_record.get("protocol_title_clean")
        or draft_record.get("protocol_title")
        or draft_record.get("original_protocol_title")
        or ""
    )

    final_record = {
        "protocol_id": f"real_{final_index:05d}",
        "protocol_title": protocol_title,
        "protocol_title_clean": draft_record.get("protocol_title_clean", protocol_title),
        "original_protocol_title": draft_record.get("original_protocol_title", draft_record.get("protocol_title", "")),
        "source_name": draft_record.get("source_name", ""),
        "source_url": draft_record.get("source_url", ""),
        "access_date": draft_record.get("access_date", ""),
        "finalized_date": str(date.today()),

        "risk_level": draft_record.get("risk_level", "unknown"),
        "domain": draft_record.get("domain", "other"),
        "source_text_type": draft_record.get("source_text_type", "unknown"),
        "exclusion_category": draft_record.get("exclusion_category", "none"),
        "quality_score": quality_score_value(draft_record),
        "needs_human_review": bool(draft_record.get("needs_human_review", False)),

        "protocol_text": protocol_text,
        "protocol_steps": protocol_steps,
        "materials_or_inputs": normalize_string_list(draft_record.get("materials_or_inputs")),
        "outputs_or_records": normalize_string_list(draft_record.get("outputs_or_records")),
        "key_parameters": normalize_string_list(draft_record.get("key_parameters")),
        "safety_notes": normalize_string_list(draft_record.get("safety_notes")),

        "human_decision": "include",
        "human_confirmed": True,
        "human_review_status": "confirmed",
        "human_notes": draft_record.get("human_notes", ""),

        "llm_provider": draft_record.get("llm_provider", ""),
        "llm_model": draft_record.get("llm_model", ""),
        "llm_include_decision": draft_record.get("llm_include_decision", None),
        "llm_include_reason": draft_record.get("llm_include_reason", ""),
        "cleaning_note": draft_record.get("cleaning_note", ""),

        "source_id": draft_record.get("source_id", ""),
        "candidate_id": draft_record.get("candidate_id", ""),
        "resume_key": draft_record.get("resume_key", ""),
        "protocols_io_id": draft_record.get("protocols_io_id", ""),
        "node_id": draft_record.get("node_id", ""),
        "draft_protocol_id": draft_record.get("protocol_id", ""),

        "osf_selected_files": draft_record.get("osf_selected_files", []),
        "osf_file_results": draft_record.get("osf_file_results", []),
    }

    # Preserve any future clean-stage fields unless they are large raw text fields or review-only fields.
    for key, value in draft_record.items():
        if key in final_record:
            continue
        if key in REVIEW_ONLY_FIELDS:
            continue
        if key in {"original_steps_plain_text", "materials_plain_text_from_api"}:
            continue
        if key.startswith("raw_"):
            continue
        final_record[key] = value

    return final_record


def promote_records(draft_records):
    final_records = []
    skipped_pending = 0
    skipped_rejected = 0
    skipped_missing_content = 0
    skipped_llm_excluded = 0

    for draft_record in draft_records:
        if is_rejected_by_human(draft_record):
            skipped_rejected += 1
            continue

        if draft_record.get("llm_include_decision") is False:
            skipped_llm_excluded += 1
            continue

        if not is_human_confirmed_include(draft_record):
            skipped_pending += 1
            continue

        if not has_required_content(draft_record):
            skipped_missing_content += 1
            continue

        final_index = len(final_records) + 1
        final_records.append(make_final_record(draft_record, final_index))

    stats = {
        "input_records": len(draft_records),
        "promoted_records": len(final_records),
        "skipped_pending": skipped_pending,
        "skipped_rejected": skipped_rejected,
        "skipped_llm_excluded": skipped_llm_excluded,
        "skipped_missing_content": skipped_missing_content,
    }

    return final_records, stats


def main():
    draft_records = load_jsonl(INPUT_PATH)
    final_records, stats = promote_records(draft_records)
    save_jsonl(final_records, OUTPUT_PATH)

    print("=" * 60)
    print("Promote human-confirmed real protocols")
    print(f"Input path: {INPUT_PATH}")
    print(f"Output path: {OUTPUT_PATH}")
    print(f"Input records: {stats['input_records']}")
    print(f"Promoted records: {stats['promoted_records']}")
    print(f"Skipped pending/unconfirmed: {stats['skipped_pending']}")
    print(f"Skipped rejected: {stats['skipped_rejected']}")
    print(f"Skipped LLM-excluded: {stats['skipped_llm_excluded']}")
    print(f"Skipped missing content: {stats['skipped_missing_content']}")
    print("=" * 60)


if __name__ == "__main__":
    main()