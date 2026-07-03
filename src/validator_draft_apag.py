"""
Validate APAG draft records and build a human review queue.

Input:
    data/annotations/real_apag_draft_v0.1.jsonl

Output:
    data/annotations/real_apag_review_queue_v0.1.jsonl

This script does not create gold records. It validates APAG draft records,
classifies each record as pass / warning / fail, and puts human-review fields at
the beginning of each output record.

This version is compatible with deterministic rule-based APAG generation:
- It strips auxiliary clean_metadata before schema validation.
- It tolerates annotation.annotator_type="rule_based" by validating a schema-copy
  as "llm" while preserving the original record in the review queue.
- It performs additional rule checks for step sequence, dependencies, vocabulary,
  safety gates, uncertainty, graph summary, and clean-stage quality signals.
"""

import copy
import json
import os
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from jsonschema import Draft202012Validator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

SCHEMA_PATH = Path(os.getenv(
    "APAG_SCHEMA_PATH",
    str(PROJECT_ROOT / "schemas" / "apag_schema_v0.1.json"),
))
REAL_DRAFT_PATH = Path(os.getenv(
    "APAG_DRAFT_INPUT_PATH",
    str(PROJECT_ROOT / "data" / "annotations" / "real_apag_draft_v0.1.jsonl"),
))
REVIEW_QUEUE_PATH = Path(os.getenv(
    "APAG_REVIEW_QUEUE_OUTPUT_PATH",
    str(PROJECT_ROOT / "data" / "annotations" / "real_apag_review_queue_v0.1.jsonl"),
))

STRICT_AUXILIARY_SCHEMA = os.getenv("APAG_VALIDATOR_STRICT_AUXILIARY_SCHEMA", "false").lower() in {"1", "true", "yes"}
AUTO_PASS_ALLOW_CLEAN_WARNINGS = os.getenv("APAG_AUTO_PASS_ALLOW_CLEAN_WARNINGS", "false").lower() in {"1", "true", "yes"}

WARNING_PREFIX = "WARNING: "
ERROR_PREFIX = "ERROR: "

AUXILIARY_TOP_LEVEL_FIELDS = {"clean_metadata"}

ALLOWED_ACTION_TYPES = {
    "prepare", "add", "remove", "mix", "transfer", "heat", "cool", "wait",
    "measure", "observe", "record", "filter", "wash", "dry", "store",
    "calibrate", "dispose", "check", "capture", "scan", "upload", "download",
    "process", "analyze", "label", "sort", "export", "import", "other",
}
ALLOWED_STEP_TYPES = {
    "atomic_action", "compound_action", "observation", "measurement", "calibration",
    "data_recording", "data_processing", "quality_check", "decision", "preparation",
    "cleanup", "other",
}
ALLOWED_EQUIPMENT_TYPES = {
    "container", "pipette", "balance", "timer", "heater", "cooler", "thermometer",
    "microscope", "filter", "sensor", "camera", "mobile_device", "computer",
    "software", "protective_equipment", "field_notebook", "gps_device",
    "measuring_tool", "liquid_handler", "robot_arm", "unknown", "none", "other",
}
ALLOWED_DOMAINS = {
    "observation_recording", "field_survey", "measurement", "calibration",
    "sensor_or_imaging", "safe_data_analysis", "simple_handling", "other", "unknown",
}
ALLOWED_RISK_LEVELS = {"low", "medium", "high", "unknown"}
ALLOWED_SAFETY_GATES = {"none", "parameter_masked", "human_approval_required", "expert_review_required", "reject", "uncertain"}
ALLOWED_IO_TYPES = {
    "material", "sample", "data", "image", "measurement", "metadata", "file",
    "software_state", "environment_state", "observation_record", "unknown", "other",
}
ALLOWED_IO_SOURCES = {"provided", "generated", "inferred", "unknown"}
ALLOWED_PARAMETER_SOURCES = {"explicit", "inferred", "not_specified", "masked"}

FIELD_SAFETY_KEYWORDS = [
    "field", "outdoor", "water", "river", "lake", "reef", "coast", "shore",
    "transect", "quadrat", "wildlife", "site", "permission", "permit",
]
DATA_SAFETY_KEYWORDS = [
    "patient", "participant", "clinical", "genetic", "ehr", "survey", "interview", "consent",
]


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


def schema_safe_record(record):
    if STRICT_AUXILIARY_SCHEMA or not isinstance(record, dict):
        schema_record = copy.deepcopy(record)
    else:
        schema_record = {
            key: copy.deepcopy(value)
            for key, value in record.items()
            if key not in AUXILIARY_TOP_LEVEL_FIELDS
        }

    # The local APAG schema may still only allow LLM-like draft annotator types.
    # For schema validation only, map deterministic rule-based draft to "llm";
    # the original record is preserved in the review queue.
    annotation = schema_record.get("annotation") if isinstance(schema_record, dict) else None
    if isinstance(annotation, dict) and annotation.get("annotator_type") == "rule_based":
        annotation["annotator_type"] = "llm"

    return schema_record


def format_schema_error(error):
    path = ".".join(str(part) for part in error.absolute_path) or "<root>"
    return f"{ERROR_PREFIX}{path}: {error.message}"


def validate_schema(record, validator):
    schema_errors = sorted(
        validator.iter_errors(schema_safe_record(record)),
        key=lambda e: list(e.absolute_path),
    )
    return [format_schema_error(error) for error in schema_errors]


def normalize_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def text_is_empty(value):
    return not str(value or "").strip()


def step_label(step, index):
    if isinstance(step, dict):
        return step.get("step_id") or f"S{index}"
    return f"S{index}"


def get_clean_metadata(record):
    clean_metadata = record.get("clean_metadata", {}) if isinstance(record, dict) else {}
    return clean_metadata if isinstance(clean_metadata, dict) else {}


def lower_joined_step_text(step):
    if not isinstance(step, dict):
        return ""
    parts = [
        step.get("source_text", ""),
        step.get("normalized_instruction", ""),
        " ".join(str(item) for item in normalize_list(step.get("preconditions"))),
        " ".join(str(item) for item in normalize_list(step.get("postconditions"))),
        step.get("safety_reason", ""),
    ]
    return " ".join(str(part).lower() for part in parts if part)


def validate_top_level(record):
    messages = []
    if not isinstance(record, dict):
        return [f"{ERROR_PREFIX}record must be an object"]

    domain = record.get("domain")
    risk_level = record.get("risk_level")

    if domain not in ALLOWED_DOMAINS:
        messages.append(f"{ERROR_PREFIX}domain has invalid value {domain}")
    if risk_level not in ALLOWED_RISK_LEVELS:
        messages.append(f"{ERROR_PREFIX}risk_level has invalid value {risk_level}")

    steps = record.get("steps", [])
    if isinstance(steps, list) and len(steps) == 0:
        messages.append(f"{ERROR_PREFIX}steps is empty; APAG draft must contain at least one step")

    if "clean_metadata" not in record:
        messages.append(f"{WARNING_PREFIX}clean_metadata is missing; auditability is weaker")

    return messages


def validate_step_sequence(record):
    messages = []
    steps = record.get("steps", [])

    if not isinstance(steps, list):
        return [f"{ERROR_PREFIX}steps must be a list"]

    seen_step_ids = set()
    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            messages.append(f"{ERROR_PREFIX}record step #{index}: steps[{index - 1}] must be an object")
            continue

        expected_step_id = f"S{index}"
        actual_step_id = step.get("step_id")
        actual_step_index = step.get("step_index")

        if actual_step_id != expected_step_id:
            messages.append(f"{ERROR_PREFIX}record step #{index}: step_id should be {expected_step_id}, got {actual_step_id}")
        if actual_step_index != index:
            messages.append(f"{ERROR_PREFIX}record step #{index}: step_index should be {index}, got {actual_step_index}")
        if actual_step_id in seen_step_ids:
            messages.append(f"{ERROR_PREFIX}record step #{index}: duplicate step_id {actual_step_id}")
        seen_step_ids.add(actual_step_id)

        depends_on = step.get("depends_on", [])
        if not isinstance(depends_on, list):
            messages.append(f"{ERROR_PREFIX}record step #{index}: depends_on must be a list")
            continue

        previous_step_ids = {f"S{i}" for i in range(1, index)}
        for dependency in depends_on:
            if dependency not in previous_step_ids:
                messages.append(f"{ERROR_PREFIX}record step #{index}: depends_on contains invalid or future dependency {dependency}")

    return messages


def validate_step_fields(record):
    messages = []
    steps = record.get("steps", [])
    if not isinstance(steps, list):
        return messages

    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            continue

        step_id = step_label(step, index)
        action_type = step.get("action_type")
        step_type = step.get("step_type")
        equipment = step.get("equipment", [])

        if text_is_empty(step.get("source_text")):
            messages.append(f"{ERROR_PREFIX}{step_id}: source_text is empty")
        if text_is_empty(step.get("normalized_instruction")):
            messages.append(f"{ERROR_PREFIX}{step_id}: normalized_instruction is empty")

        if action_type not in ALLOWED_ACTION_TYPES:
            messages.append(f"{ERROR_PREFIX}{step_id}: action_type has invalid value {action_type}")
        elif action_type == "other":
            messages.append(f"{WARNING_PREFIX}{step_id}: action_type is 'other'; check whether a more specific action type should be used")

        if step_type not in ALLOWED_STEP_TYPES:
            messages.append(f"{ERROR_PREFIX}{step_id}: step_type has invalid value {step_type}")
        elif step_type == "other":
            messages.append(f"{WARNING_PREFIX}{step_id}: step_type is 'other'; check whether a more specific step type should be used")

        if not isinstance(equipment, list):
            messages.append(f"{ERROR_PREFIX}{step_id}: equipment must be a list")
        else:
            for item in equipment:
                if item not in ALLOWED_EQUIPMENT_TYPES:
                    messages.append(f"{ERROR_PREFIX}{step_id}: equipment contains invalid value {item}")
            if "unknown" in equipment:
                messages.append(f"{WARNING_PREFIX}{step_id}: equipment contains 'unknown'")

        for field_name in ["inputs", "outputs"]:
            field_value = step.get(field_name, [])
            if not isinstance(field_value, list):
                messages.append(f"{ERROR_PREFIX}{step_id}: {field_name} must be a list")
                continue
            for item_index, item in enumerate(field_value, start=1):
                if not isinstance(item, dict):
                    messages.append(f"{ERROR_PREFIX}{step_id}: {field_name}[{item_index}] must be an object")
                    continue
                if text_is_empty(item.get("name")):
                    messages.append(f"{ERROR_PREFIX}{step_id}: {field_name}[{item_index}].name is empty")
                if item.get("type") not in ALLOWED_IO_TYPES:
                    messages.append(f"{ERROR_PREFIX}{step_id}: {field_name}[{item_index}].type has invalid value {item.get('type')}")
                if item.get("source") not in ALLOWED_IO_SOURCES:
                    messages.append(f"{ERROR_PREFIX}{step_id}: {field_name}[{item_index}].source has invalid value {item.get('source')}")

        parameters = step.get("parameters", [])
        if not isinstance(parameters, list):
            messages.append(f"{ERROR_PREFIX}{step_id}: parameters must be a list")
        else:
            for parameter_index, parameter in enumerate(parameters, start=1):
                if not isinstance(parameter, dict):
                    messages.append(f"{ERROR_PREFIX}{step_id}: parameters[{parameter_index}] must be an object")
                    continue
                if parameter.get("source") not in ALLOWED_PARAMETER_SOURCES:
                    messages.append(f"{ERROR_PREFIX}{step_id}: parameters[{parameter_index}].source has invalid value {parameter.get('source')}")

    return messages


def validate_graph_summary(record):
    messages = []
    graph_summary = record.get("graph_summary", {})
    steps = record.get("steps", [])

    if not isinstance(graph_summary, dict):
        return [f"{ERROR_PREFIX}graph_summary must be an object"]

    expected_step_count = len(steps) if isinstance(steps, list) else 0
    actual_step_count = graph_summary.get("step_count")
    if actual_step_count != expected_step_count:
        messages.append(f"{ERROR_PREFIX}graph_summary.step_count should be {expected_step_count}, got {actual_step_count}")
    if text_is_empty(graph_summary.get("summary", "")):
        messages.append(f"{WARNING_PREFIX}graph_summary.summary is empty")

    return messages


def validate_annotation_consistency(record):
    messages = []
    annotation = record.get("annotation", {})
    if not isinstance(annotation, dict):
        return [f"{ERROR_PREFIX}annotation must be an object"]

    if annotation.get("annotation_status") != "draft":
        messages.append(f"{ERROR_PREFIX}draft record should have annotation.annotation_status='draft', got {annotation.get('annotation_status')}")
    if annotation.get("annotator_type") not in {"llm", "rule_based"}:
        messages.append(f"{ERROR_PREFIX}draft record annotation.annotator_type has invalid value {annotation.get('annotator_type')}")
    if annotation.get("is_gold") is not False:
        messages.append(f"{ERROR_PREFIX}draft record should have annotation.is_gold=false, got {annotation.get('is_gold')}")

    return messages


def validate_safety_uncertainty_consistency(record):
    messages = []
    steps = record.get("steps", [])
    if not isinstance(steps, list):
        return messages

    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            continue

        step_id = step_label(step, index)
        safety_gate = step.get("safety_gate")
        risk_level = step.get("risk_level")
        uncertainty = step.get("uncertainty")

        if safety_gate not in ALLOWED_SAFETY_GATES:
            messages.append(f"{ERROR_PREFIX}{step_id}: safety_gate has invalid value {safety_gate}")
        if risk_level not in ALLOWED_RISK_LEVELS:
            messages.append(f"{ERROR_PREFIX}{step_id}: risk_level has invalid value {risk_level}")
        if safety_gate != "none" and text_is_empty(step.get("safety_reason")):
            messages.append(f"{ERROR_PREFIX}{step_id}: safety_gate is {safety_gate}, but safety_reason is empty")
        if safety_gate == "reject":
            messages.append(f"{ERROR_PREFIX}{step_id}: safety_gate='reject' appears in a draft record")
        if risk_level in {"medium", "high"} and safety_gate == "none":
            messages.append(f"{WARNING_PREFIX}{step_id}: risk_level is {risk_level} but safety_gate is none")
        if uncertainty is True and text_is_empty(step.get("uncertainty_reason")):
            messages.append(f"{ERROR_PREFIX}{step_id}: uncertainty is true, but uncertainty_reason is empty")
        if uncertainty is False and not text_is_empty(step.get("uncertainty_reason")):
            messages.append(f"{WARNING_PREFIX}{step_id}: uncertainty is false, but uncertainty_reason is not empty")

    return messages


def validate_contextual_safety(record):
    messages = []
    domain = record.get("domain")
    steps = record.get("steps", [])
    if not isinstance(steps, list):
        return messages

    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            continue
        step_id = step_label(step, index)
        step_text = lower_joined_step_text(step)
        safety_gate = step.get("safety_gate")

        if domain == "field_survey" and any(keyword in step_text for keyword in FIELD_SAFETY_KEYWORDS):
            if safety_gate == "none":
                messages.append(f"{WARNING_PREFIX}{step_id}: field/outdoor-related step has safety_gate='none'")
        if domain == "safe_data_analysis" and any(keyword in step_text for keyword in DATA_SAFETY_KEYWORDS):
            messages.append(f"{WARNING_PREFIX}{step_id}: data-analysis step contains possible sensitive-data keyword")

    return messages


def validate_source_grounding(record):
    messages = []
    steps = record.get("steps", [])
    clean_metadata = get_clean_metadata(record)
    if not isinstance(steps, list):
        return messages

    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            continue
        step_id = step_label(step, index)
        source_text = str(step.get("source_text", "")).strip()
        if len(source_text) > 800:
            messages.append(f"{WARNING_PREFIX}{step_id}: source_text is very long")

    if clean_metadata.get("source_text_type") == "file_bundle":
        messages.append(f"{WARNING_PREFIX}clean_metadata.source_text_type=file_bundle; manually check mixed content")

    return messages


def validate_clean_metadata(record):
    messages = []
    clean_metadata = get_clean_metadata(record)
    if not clean_metadata:
        return messages

    quality_score = clean_metadata.get("quality_score")
    needs_human_review = clean_metadata.get("needs_human_review")
    source_text_type = clean_metadata.get("source_text_type")

    if quality_score is not None:
        try:
            quality_score_int = int(quality_score)
            if quality_score_int <= 3:
                messages.append(f"{WARNING_PREFIX}clean_metadata.quality_score={quality_score_int}; human review recommended")
        except (TypeError, ValueError):
            messages.append(f"{WARNING_PREFIX}clean_metadata.quality_score is not an integer: {quality_score}")

    if needs_human_review is True:
        messages.append(f"{WARNING_PREFIX}clean_metadata.needs_human_review=true from clean stage")
    if source_text_type in {"metadata_only", "unknown", "non_protocol"}:
        messages.append(f"{ERROR_PREFIX}clean_metadata.source_text_type={source_text_type}; APAG draft should not be generated")

    return messages


def split_messages(messages):
    errors = []
    warnings = []
    for message in messages:
        if message.startswith(ERROR_PREFIX):
            errors.append(message[len(ERROR_PREFIX):])
        elif message.startswith(WARNING_PREFIX):
            warnings.append(message[len(WARNING_PREFIX):])
        else:
            errors.append(message)
    return errors, warnings


def validate_record(record, schema_validator):
    messages = []
    messages.extend(validate_schema(record, schema_validator))
    messages.extend(validate_top_level(record))
    messages.extend(validate_step_sequence(record))
    messages.extend(validate_step_fields(record))
    messages.extend(validate_graph_summary(record))
    messages.extend(validate_annotation_consistency(record))
    messages.extend(validate_safety_uncertainty_consistency(record))
    messages.extend(validate_contextual_safety(record))
    messages.extend(validate_source_grounding(record))
    messages.extend(validate_clean_metadata(record))
    return split_messages(messages)


def determine_validator_status(errors, warnings):
    if errors:
        return "fail"
    if warnings:
        return "warning"
    return "pass"


def warnings_require_human_review(warnings):
    if not warnings:
        return False
    if AUTO_PASS_ALLOW_CLEAN_WARNINGS:
        blocking_keywords = ["file_bundle", "quality_score", "needs_human_review", "safety_gate", "sensitive-data", "field/outdoor", "unknown"]
        return any(any(keyword in warning for keyword in blocking_keywords) for warning in warnings)
    return True


def build_review_record(record, record_index, errors, warnings):
    validator_status = determine_validator_status(errors, warnings)
    clean_metadata = get_clean_metadata(record)

    if validator_status == "pass":
        human_review_required = False
        human_decision = "include"
        human_confirmed = True
        human_review_status = "auto_passed"
        human_review_note = "Automatically passed validator checks; ready for gold promotion unless manually overridden."
    elif validator_status == "warning":
        human_review_required = warnings_require_human_review(warnings)
        if human_review_required:
            human_decision = None
            human_confirmed = False
            human_review_status = "needs_human_review"
            human_review_note = "Validator produced warnings; manually review before gold promotion."
        else:
            human_decision = "include"
            human_confirmed = True
            human_review_status = "auto_passed_with_nonblocking_warnings"
            human_review_note = "Validator warnings were non-blocking under current settings; ready for gold promotion unless manually overridden."
    else:
        human_review_required = True
        human_decision = None
        human_confirmed = False
        human_review_status = "needs_revision"
        human_review_note = "Validator produced errors; revise before gold promotion."

    review_fields = {
        "review_queue_index": record_index,
        "human_review_required": human_review_required,
        "human_decision": human_decision,
        "human_confirmed": human_confirmed,
        "human_review_status": human_review_status,
        "human_review_note": human_review_note,
        "validator_status": validator_status,
        "validator_errors": errors,
        "validator_warnings": warnings,
        "validator_summary": {
            "error_count": len(errors),
            "warning_count": len(warnings),
            "step_count": len(record.get("steps", [])) if isinstance(record.get("steps", []), list) else 0,
            "domain": record.get("domain"),
            "risk_level": record.get("risk_level"),
            "source_text_type": clean_metadata.get("source_text_type"),
            "quality_score": clean_metadata.get("quality_score"),
            "needs_human_review_from_clean": clean_metadata.get("needs_human_review"),
        },
    }
    return {**review_fields, **record}


def print_status_details(record_index, protocol_id, status, errors, warnings):
    if status == "pass":
        print(f"[PASS] #{record_index} {protocol_id}")
        return
    if status == "warning":
        print(f"[WARNING] #{record_index} {protocol_id}")
        for warning in warnings[:5]:
            print(f"  - {warning}")
        if len(warnings) > 5:
            print(f"  - ... {len(warnings) - 5} more warnings")
        return
    print(f"[FAIL] #{record_index} {protocol_id}")
    for error in errors[:5]:
        print(f"  - {error}")
    if len(errors) > 5:
        print(f"  - ... {len(errors) - 5} more errors")
    if warnings:
        print("  Warnings:")
        for warning in warnings[:3]:
            print(f"  - {warning}")
        if len(warnings) > 3:
            print(f"  - ... {len(warnings) - 3} more warnings")


def main():
    schema = load_json(SCHEMA_PATH)
    schema_validator = Draft202012Validator(schema)
    records, load_errors = load_jsonl(REAL_DRAFT_PATH)

    print(f"Loaded schema: {SCHEMA_PATH}")
    print(f"Validating draft APAG: {REAL_DRAFT_PATH}")
    print(f"Review queue output: {REVIEW_QUEUE_PATH}")
    print(f"Strict auxiliary schema: {STRICT_AUXILIARY_SCHEMA}")
    print(f"Auto-pass allow clean warnings: {AUTO_PASS_ALLOW_CLEAN_WARNINGS}")
    print("=" * 80)

    if load_errors:
        for error in load_errors:
            print(f"[LOAD ERROR] {error}")
        return

    print(f"Loaded records: {len(records)}")
    print("-" * 80)

    review_queue_records = []
    status_counter = Counter()
    total_errors = 0
    total_warnings = 0

    for record_index, record in enumerate(records, start=1):
        protocol_id = record.get("protocol_id", f"record_{record_index}") if isinstance(record, dict) else f"record_{record_index}"
        errors, warnings = validate_record(record, schema_validator)
        validator_status = determine_validator_status(errors, warnings)

        review_record = build_review_record(record, record_index, errors, warnings)
        review_queue_records.append(review_record)

        status_counter[validator_status] += 1
        total_errors += len(errors)
        total_warnings += len(warnings)

        print_status_details(record_index, protocol_id, validator_status, errors, warnings)

    save_jsonl(review_queue_records, REVIEW_QUEUE_PATH)

    print("-" * 80)
    print(
        "Validation finished. "
        f"Passed: {status_counter['pass']}, "
        f"Warnings: {status_counter['warning']}, "
        f"Failed: {status_counter['fail']}"
    )
    print(f"Total validator errors: {total_errors}")
    print(f"Total validator warnings: {total_warnings}")
    print(f"Review queue records written: {len(review_queue_records)}")
    print(f"Review queue path: {REVIEW_QUEUE_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    main()