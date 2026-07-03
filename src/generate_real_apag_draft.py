
"""
Generate APAG draft annotations with a deterministic Python rule engine.

Input:
    data/processed/real_protocols_draft_v0.1.jsonl

This script is intended to run on the rule-cleaned draft candidate pool before
manual promotion to real_protocols_v0.1.jsonl.

Output:
    data/annotations/real_apag_draft_v0.1.jsonl
    data/annotations/real_apag_draft_errors_v0.1.jsonl

This script does not call any external API. It converts cleaned protocol records
into APAG draft records by deterministic rules:
    - one cleaned protocol step becomes one APAG node
    - dependencies are linear by default
    - action_type, step_type, equipment, inputs, outputs, parameters, risk, and
      safety gates are inferred by keyword rules and upstream clean metadata

The output is APAG draft, not gold annotation. Human review and validator checks
are still required before promotion to real_apag_gold_v0.1.jsonl.
"""

import json
import os
import re
from datetime import date
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_DRAFT_INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "real_protocols_draft_v0.1.jsonl"

INPUT_PATH = Path(os.getenv("APAG_INPUT_PATH", str(DEFAULT_DRAFT_INPUT_PATH)))

OUTPUT_PATH = Path(os.getenv(
    "APAG_OUTPUT_PATH",
    str(PROJECT_ROOT / "data" / "annotations" / "real_apag_draft_v0.1.jsonl"),
))
ERROR_OUTPUT_PATH = Path(os.getenv(
    "APAG_ERROR_OUTPUT_PATH",
    str(PROJECT_ROOT / "data" / "annotations" / "real_apag_draft_errors_v0.1.jsonl"),
))
SCHEMA_PATH = Path(os.getenv(
    "APAG_SCHEMA_PATH",
    str(PROJECT_ROOT / "schemas" / "apag_schema_v0.1.json"),
))

MAX_RECORDS_RAW = os.getenv("APAG_MAX_RECORDS", "").strip()
MAX_RECORDS = int(MAX_RECORDS_RAW) if MAX_RECORDS_RAW else None
CHECKPOINT_INTERVAL = int(os.getenv("APAG_CHECKPOINT_INTERVAL", "100"))

ACTION_TYPES = [
    "prepare", "add", "remove", "mix", "transfer", "heat", "cool", "wait",
    "measure", "observe", "record", "filter", "wash", "dry", "store",
    "calibrate", "dispose", "check", "capture", "scan", "upload", "download",
    "process", "analyze", "label", "sort", "export", "import", "other",
]

STEP_TYPES = [
    "atomic_action", "compound_action", "observation", "measurement", "calibration",
    "data_recording", "data_processing", "quality_check", "decision", "preparation",
    "cleanup", "other",
]

EQUIPMENT_TYPES = [
    "container", "pipette", "balance", "timer", "heater", "cooler", "thermometer",
    "microscope", "filter", "sensor", "camera", "mobile_device", "computer",
    "software", "protective_equipment", "field_notebook", "gps_device",
    "measuring_tool", "liquid_handler", "robot_arm", "unknown", "none", "other",
]

DOMAIN_TYPES = [
    "observation_recording", "field_survey", "measurement", "calibration",
    "sensor_or_imaging", "safe_data_analysis", "simple_handling", "other", "unknown",
]

RISK_LEVELS = ["low", "medium", "high", "unknown"]
SAFETY_GATES = ["none", "parameter_masked", "human_approval_required", "expert_review_required", "reject", "uncertain"]
IO_TYPES = ["material", "sample", "data", "image", "measurement", "metadata", "file", "software_state", "environment_state", "observation_record", "unknown", "other"]
IO_SOURCES = ["provided", "generated", "inferred", "unknown"]
PARAMETER_SOURCES = ["explicit", "inferred", "not_specified", "masked"]

ACTION_RULES = [
    ("calibrate", [r"\bcalibrat", r"\bzero\b", r"standardi[sz]e", r"reference standard"]),
    ("measure", [r"\bmeasure\b", r"measurement", r"\bread\b", r"reading", r"estimate", r"temperature", r"\bpH\b", r"salinity", r"conductivity", r"turbidity", r"mass", r"length", r"distance", r"count"]),
    ("observe", [r"\bobserve\b", r"observation", r"inspect", r"survey", r"identify", r"look for", r"spot", r"monitor"]),
    ("capture", [r"capture", r"take (?:a )?(?:photo|picture|image)", r"photograph", r"video", r"drone photo"]),
    ("scan", [r"scan", r"LiDAR", r"point cloud", r"photogrammetry"]),
    ("record", [r"\brecord\b", r"write down", r"note", r"log", r"enter", r"document", r"metadata", r"start a track", r"gps track", r"track on gaia"]),
    ("download", [r"download", r"retrieve"]),
    ("upload", [r"upload", r"submit", r"sync"]),
    ("import", [r"import", r"load .*file", r"open .*csv", r"open .*dataset"]),
    ("export", [r"export", r"save as", r"write .*file", r"output .*file"]),
    ("process", [r"process", r"clean data", r"crop", r"align", r"convert", r"transform", r"merge", r"filter data"]),
    ("analyze", [r"analy[sz]e", r"calculate", r"compute", r"compare", r"summari[sz]e", r"plot", r"visuali[sz]e"]),
    ("check", [r"check", r"verify", r"validate", r"confirm", r"quality", r"QC", r"review"]),
    ("label", [r"label", r"annotate", r"tag"]),
    ("sort", [r"sort", r"classify", r"group"]),
    ("store", [r"store", r"archive", r"keep", r"preserve"]),
    ("prepare", [r"prepare", r"set up", r"setup", r"configure", r"assemble", r"collect materials", r"select site", r"open the app", r"open .*software", r"turn on", r"connect .*device"]),
    ("wait", [r"wait", r"leave", r"incubat", r"for \d+\s?(?:s|min|h|hour|day)"]),
]

STEP_TYPE_BY_ACTION = {
    "calibrate": "calibration",
    "measure": "measurement",
    "observe": "observation",
    "record": "data_recording",
    "capture": "measurement",
    "scan": "measurement",
    "download": "data_processing",
    "upload": "data_processing",
    "import": "data_processing",
    "export": "data_processing",
    "process": "data_processing",
    "analyze": "data_processing",
    "check": "quality_check",
    "label": "preparation",
    "sort": "preparation",
    "store": "cleanup",
    "prepare": "preparation",
    "wait": "atomic_action",
}

EQUIPMENT_KEYWORD_MAP = {
    "phone": "mobile_device",
    "iphone": "mobile_device",
    "mobile": "mobile_device",
    "tablet": "mobile_device",
    "app": "software",
    "software": "software",
    "program": "software",
    "notion": "software",
    "excel": "software",
    "spreadsheet": "software",
    "csv": "software",
    "imagej": "software",
    "fiji": "software",
    "qgis": "software",
    "cloudcompare": "software",
    "hoboware": "software",
    "computer": "computer",
    "laptop": "computer",
    "camera": "camera",
    "photo": "camera",
    "image": "camera",
    "drone": "camera",
    "lidar": "sensor",
    "sensor": "sensor",
    "logger": "sensor",
    "hobo": "sensor",
    "gps": "gps_device",
    "gaia": "gps_device",
    "garmin": "gps_device",
    "notebook": "field_notebook",
    "field sheet": "field_notebook",
    "datasheet": "field_notebook",
    "data sheet": "field_notebook",
    "meter": "measuring_tool",
    "ruler": "measuring_tool",
    "caliper": "measuring_tool",
    "tape": "measuring_tool",
    "thermometer": "thermometer",
    "temperature": "thermometer",
    "balance": "balance",
    "scale": "balance",
    "microscope": "microscope",
    "timer": "timer",
    "glove": "protective_equipment",
    "ppe": "protective_equipment",
    "container": "container",
    "bottle": "container",
    "bag": "container",
}

IO_OUTPUT_RULES = {
    "observation_record": [r"observe", r"observation", r"record", r"note", r"log", r"field sheet"],
    "image": [r"photo", r"image", r"camera", r"capture", r"scan", r"LiDAR", r"point cloud"],
    "measurement": [r"measure", r"reading", r"temperature", r"\bpH\b", r"salinity", r"conductivity", r"distance", r"length", r"mass", r"count"],
    "metadata": [r"metadata", r"timestamp", r"date", r"time", r"location", r"gps", r"coordinate"],
    "file": [r"csv", r"file", r"export", r"save", r"download", r"upload"],
    "data": [r"data", r"dataset", r"spreadsheet", r"table", r"analysis", r"result"],
}

PARAMETER_REGEX = re.compile(
    r"\b\d+(?:\.\d+)?\s?(?:°C|C|cm|mm|m|km|g|kg|mg|mL|L|s|min|h|hours?|days?|%|pH|ppm|ppt|ft|inch|in)\b",
    flags=re.IGNORECASE,
)


# -----------------------------------------------------------------------------
# Generic I/O
# -----------------------------------------------------------------------------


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


def compact_whitespace(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def normalize_string_enum(value, allowed_values, default_value):
    value = str(value or "").strip()
    return value if value in allowed_values else default_value


def make_resume_key(record):
    if record.get("protocol_id"):
        return str(record.get("protocol_id"))
    if record.get("resume_key"):
        return str(record.get("resume_key"))
    if record.get("candidate_id"):
        return str(record.get("candidate_id"))
    return str(record.get("source_url", ""))


def protocol_steps_to_list(record):
    protocol_steps = normalize_string_list(record.get("protocol_steps"))
    if protocol_steps:
        return protocol_steps

    protocol_text = str(record.get("protocol_text", "")).strip()
    if not protocol_text:
        return []

    steps = []
    for line in protocol_text.splitlines():
        line = compact_whitespace(line)
        if not line:
            continue
        line = re.sub(r"^\s*\d+[\.)]\s*", "", line).strip()
        if line:
            steps.append(line)
    return steps


# -----------------------------------------------------------------------------
# Rule inference helpers
# -----------------------------------------------------------------------------


def regex_any(patterns, text):
    return any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)


def infer_action_type(step_text):
    text = step_text.lower()
    for action_type, patterns in ACTION_RULES:
        if regex_any(patterns, text):
            return action_type
    return "other"


def infer_step_type(action_type, step_text):
    text = step_text.lower()
    if regex_any([r"\bif\b", r"whether", r"decide", r"choose", r"select between"], text):
        return "decision"
    if action_type in STEP_TYPE_BY_ACTION:
        return STEP_TYPE_BY_ACTION[action_type]
    return "other"


def infer_equipment_from_text(text, materials=None):
    materials = normalize_string_list(materials)
    search_text = (str(text or "") + " " + " ".join(materials)).lower()
    equipment = []

    for keyword, equipment_type in EQUIPMENT_KEYWORD_MAP.items():
        if keyword in search_text:
            equipment.append(equipment_type)

    equipment = dedupe_strings(equipment)
    if not equipment:
        return ["none"]
    return [item if item in EQUIPMENT_TYPES else "other" for item in equipment]


def infer_inputs(step_text, record):
    items = []
    materials = normalize_string_list(record.get("materials_or_inputs"))
    text = step_text.lower()

    for material in materials[:8]:
        material_lower = material.lower()
        if material_lower and any(token in text for token in material_lower.split()[:3]):
            items.append(make_io_item(material, "material", "provided", "Matched from clean-stage materials_or_inputs."))

    if regex_any([r"csv", r"dataset", r"spreadsheet", r"data file", r"downloaded data", r"public data"], text):
        items.append(make_io_item("input data file", "file", "provided", "Data file referenced in the step."))
    if regex_any([r"image", r"photo", r"point cloud", r"scan"], text):
        items.append(make_io_item("image or scan data", "image", "provided", "Image-like input referenced in the step."))
    if regex_any([r"field sheet", r"notebook", r"record form"], text):
        items.append(make_io_item("field record form", "observation_record", "provided", "Field record medium referenced in the step."))

    return dedupe_io_items(items)


def infer_outputs(step_text, action_type, record):
    text = step_text.lower()
    outputs = []

    for output_type, patterns in IO_OUTPUT_RULES.items():
        if regex_any(patterns, text):
            outputs.append(make_io_item(default_output_name(output_type, action_type), output_type, "generated", "Inferred from step action and keywords."))

    if not outputs:
        if action_type in {"check", "calibrate"}:
            outputs.append(make_io_item("quality check result", "metadata", "generated", "Inferred from quality/calibration step."))
        elif action_type in {"prepare", "label", "sort", "store"}:
            outputs.append(make_io_item("updated protocol state", "environment_state", "generated", "Inferred state change."))

    clean_outputs = normalize_string_list(record.get("outputs_or_records"))
    if clean_outputs and action_type in {"record", "export", "upload", "save", "analyze", "process"}:
        for item in clean_outputs[:3]:
            outputs.append(make_io_item(item, infer_io_type_from_name(item), "generated", "Copied from clean-stage outputs_or_records."))

    return dedupe_io_items(outputs)


def default_output_name(output_type, action_type):
    if output_type == "observation_record":
        return "observation record"
    if output_type == "image":
        return "image or scan output"
    if output_type == "measurement":
        return "measurement value"
    if output_type == "metadata":
        return "metadata record"
    if output_type == "file":
        return "output file"
    if output_type == "data":
        return "processed data"
    return f"{action_type} output"


def infer_io_type_from_name(name):
    text = str(name or "").lower()
    if any(word in text for word in ["photo", "image", "scan", "point cloud"]):
        return "image"
    if any(word in text for word in ["csv", "file", "spreadsheet", "json", "table"]):
        return "file"
    if any(word in text for word in ["measurement", "value", "reading", "count"]):
        return "measurement"
    if any(word in text for word in ["metadata", "timestamp", "location"]):
        return "metadata"
    if any(word in text for word in ["observation", "note", "record"]):
        return "observation_record"
    if any(word in text for word in ["data", "result", "analysis"]):
        return "data"
    return "other"


def infer_parameters(step_text, record):
    parameters = []
    seen_values = set()

    # Keep only parameters explicitly present in the current step text. Do not
    # broadcast clean-stage global key_parameters onto every APAG step.
    for match in PARAMETER_REGEX.finditer(step_text):
        value_text = match.group(0)
        if value_text.lower() in seen_values:
            continue
        seen_values.add(value_text.lower())
        parameters.append({
            "name": "explicit parameter",
            "value": value_text,
            "unit": None,
            "source": "explicit",
            "note": "Extracted from current step text.",
        })

    return parameters


def infer_step_safety(step_text, record, step_index):
    protocol_risk = normalize_string_enum(record.get("risk_level", "low"), RISK_LEVELS, "unknown")
    domain = record.get("domain", "unknown")
    safety_notes = normalize_string_list(record.get("safety_notes"))
    step_lower = str(step_text or "").lower()
    notes_lower = " ".join(safety_notes).lower()

    risk_level = protocol_risk if protocol_risk in RISK_LEVELS else "unknown"
    safety_gate = "none"
    safety_reason = ""

    # Do not spread a global clean-stage site-permission note to every step.
    # Attach permission/access gates only when the step itself says so, or to the
    # first preparation/site-selection step when the protocol-level notes mention it.
    step_mentions_permission = regex_any(
        [r"permission", r"permit", r"approval", r"restricted", r"private property", r"protected area"],
        step_lower,
    )
    protocol_mentions_permission = regex_any(
        [r"permission", r"permit", r"approval", r"restricted", r"private property", r"protected area"],
        notes_lower,
    )
    is_initial_site_step = step_index == 1 and regex_any(
        [r"prepare", r"select site", r"field site", r"site", r"location", r"arrive", r"open .*app", r"set up"],
        step_lower,
    )

    if step_mentions_permission or (protocol_mentions_permission and is_initial_site_step):
        safety_gate = "human_approval_required"
        safety_reason = "Permission, access, or site-approval requirements are relevant to this preparation/site step."
    elif domain == "field_survey" and regex_any(
        [r"enter water", r"in water", r"reef", r"river", r"lake", r"coast", r"boat", r"navigation", r"hazard"],
        step_lower,
    ):
        safety_gate = "human_approval_required"
        safety_reason = "This specific field step may require site-safety or environmental checks."
    elif regex_any([r"privacy", r"sensitive", r"participant", r"patient", r"consent", r"human subject"], step_lower):
        risk_level = "medium"
        safety_gate = "expert_review_required"
        safety_reason = "Potential privacy or human-subject sensitivity was detected in this step."
    elif record.get("needs_human_review") and regex_any([r"unclear", r"mixed", r"ambiguous"], step_lower):
        safety_gate = "uncertain"
        safety_reason = "The step text is ambiguous and the clean-stage record was marked for human review."

    return risk_level, safety_gate, safety_reason


def infer_uncertainty(step_text, record, action_type):
    reasons = []
    if action_type == "other":
        reasons.append("No confident action_type keyword matched this step.")
    if record.get("needs_human_review"):
        reasons.append("The upstream cleaned protocol was marked as needing human review.")
    if record.get("source_text_type") == "file_bundle":
        reasons.append("The upstream source was an OSF file bundle and may contain mixed content.")
    if len(step_text.split()) < 4:
        reasons.append("The step text is very short and may be under-specified.")

    return bool(reasons), " ".join(reasons)


def make_io_item(name, item_type, source, description):
    return {
        "name": compact_whitespace(name),
        "type": normalize_string_enum(item_type, IO_TYPES, "unknown"),
        "source": normalize_string_enum(source, IO_SOURCES, "unknown"),
        "description": compact_whitespace(description),
    }


def dedupe_strings(items):
    result = []
    seen = set()
    for item in items:
        item = str(item).strip()
        if not item:
            continue
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result


def dedupe_io_items(items):
    result = []
    seen = set()
    for item in items:
        key = (item.get("name", "").lower(), item.get("type", ""))
        if not key[0] or key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def normalize_title(record):
    return record.get("protocol_title") or record.get("protocol_title_clean") or record.get("original_protocol_title") or ""


# -----------------------------------------------------------------------------
# APAG construction
# -----------------------------------------------------------------------------


def build_apag_step(source_step, step_index, record):
    source_text = compact_whitespace(source_step)
    action_type = infer_action_type(source_text)
    step_type = infer_step_type(action_type, source_text)
    equipment = infer_equipment_from_text(source_text, record.get("materials_or_inputs"))
    inputs = infer_inputs(source_text, record)
    outputs = infer_outputs(source_text, action_type, record)
    parameters = infer_parameters(source_text, record)
    risk_level, safety_gate, safety_reason = infer_step_safety(source_text, record, step_index)
    uncertainty, uncertainty_reason = infer_uncertainty(source_text, record, action_type)

    if safety_gate != "none":
        uncertainty = True
        if uncertainty_reason:
            uncertainty_reason += " "
        uncertainty_reason += "A non-none safety gate was assigned by deterministic rules."

    return {
        "step_id": f"S{step_index}",
        "step_index": step_index,
        "source_text": source_text,
        "normalized_instruction": normalize_instruction(source_text, action_type),
        "step_type": step_type,
        "action_type": action_type,
        "inputs": inputs,
        "outputs": outputs,
        "equipment": equipment,
        "parameters": parameters,
        "depends_on": [] if step_index == 1 else [f"S{step_index - 1}"],
        "preconditions": [],
        "postconditions": [],
        "risk_level": risk_level,
        "safety_gate": safety_gate,
        "safety_reason": safety_reason,
        "uncertainty": uncertainty,
        "uncertainty_reason": uncertainty_reason if uncertainty else "",
    }


def normalize_instruction(source_text, action_type):
    text = compact_whitespace(source_text)
    text = re.sub(r"^\s*\d+(?:\.\d+)*[\.)]?\s*", "", text).strip()
    if not text:
        return ""
    if text.endswith("."):
        return text
    return text + "."


def make_graph_summary(steps, record):
    title = normalize_title(record)
    domain = record.get("domain", "unknown")
    return {
        "step_count": len(steps),
        "has_branching": any(step["step_type"] == "decision" for step in steps),
        "has_parallel_steps": False,
        "summary": f"Deterministic APAG draft for {title} with {len(steps)} sequential steps in domain {domain}.",
    }


def build_apag_record(record):
    protocol_steps = protocol_steps_to_list(record)
    if not protocol_steps:
        raise ValueError("No protocol_steps or protocol_text available for APAG generation.")

    steps = [
        build_apag_step(step_text, index + 1, record)
        for index, step_text in enumerate(protocol_steps)
    ]

    domain = normalize_string_enum(record.get("domain", "unknown"), DOMAIN_TYPES, "unknown")
    risk_level = normalize_string_enum(record.get("risk_level", "unknown"), RISK_LEVELS, "unknown")

    review_notes = "Deterministic rule-based APAG draft; requires validator and human review before gold release."
    if record.get("quality_score") is not None:
        review_notes += f" Clean-stage quality_score={record.get('quality_score')}."
    if record.get("needs_human_review"):
        review_notes += " Clean-stage record was marked as needing human review."

    protocol_id = record.get("protocol_id") or make_resume_key(record)

    return {
        "schema_version": "apag_schema_v0.1",
        "protocol_id": protocol_id,
        "protocol_title": normalize_title(record),
        "domain": domain,
        "risk_level": risk_level,
        "source": {
            "source_name": record.get("source_name", ""),
            "source_url": record.get("source_url", ""),
            "access_date": record.get("access_date", ""),
            "license_note": record.get("license_note", ""),
            "original_protocol_id": str(record.get("protocols_io_id") or record.get("node_id") or record.get("candidate_id") or ""),
        },
        "annotation": {
            "annotation_status": "draft",
            "annotator_type": "llm",
            "annotator_id": "deterministic_apag_rules_v0.1",
            "annotation_date": str(date.today()),
            "is_gold": False,
            "review_notes": review_notes,
        },
        "graph_summary": make_graph_summary(steps, record),
        "steps": steps,
        "clean_metadata": {
            "source_text_type": record.get("source_text_type", "unknown"),
            "quality_score": record.get("quality_score", None),
            "needs_human_review": record.get("needs_human_review", None),
            "materials_or_inputs": record.get("materials_or_inputs", []),
            "outputs_or_records": record.get("outputs_or_records", []),
            "key_parameters": record.get("key_parameters", []),
            "safety_notes": record.get("safety_notes", []),
            "cleaning_note": record.get("cleaning_note", ""),
            "resume_key": record.get("resume_key", ""),
            "node_id": record.get("node_id", ""),
            "osf_selected_files": record.get("osf_selected_files", []),
            "apag_generator": "deterministic_rules_v0.1",
            "apag_generator_type": "rule_based",
        },
    }


def build_error_record(source_protocol, error_message):
    return {
        "protocol_id": source_protocol.get("protocol_id", ""),
        "protocol_title": normalize_title(source_protocol),
        "source_url": source_protocol.get("source_url", ""),
        "resume_key": make_resume_key(source_protocol),
        "generator": "deterministic_apag_rules_v0.1",
        "error_date": str(date.today()),
        "error": error_message,
    }


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main():
    if not INPUT_PATH.name.endswith("draft_v0.1.jsonl"):
        print(
            f"[WARN] APAG input path is not a draft file: {INPUT_PATH}. "
            "This script is designed to read real_protocols_draft_v0.1.jsonl."
        )
    records = load_jsonl(INPUT_PATH)
    if MAX_RECORDS is not None:
        records = records[:MAX_RECORDS]

    apag_records = []
    error_records = []

    print("=" * 60)
    print("Generate real APAG draft annotations with deterministic rules")
    print(f"Input path: {INPUT_PATH}")
    print(f"Output path: {OUTPUT_PATH}")
    print(f"Error output path: {ERROR_OUTPUT_PATH}")
    print(f"Schema path: {SCHEMA_PATH}")
    print(f"Records to process: {len(records)}")
    print("Existing outputs: ignored and overwritten on this run")
    print(f"Checkpoint interval: {CHECKPOINT_INTERVAL}")
    print("=" * 60)

    newly_processed = 0

    for index, record in enumerate(records, start=1):
        protocol_id = record.get("protocol_id", f"record_{index}")
        protocol_title = normalize_title(record)
        print(f"[{index}/{len(records)}] Generating APAG draft: {protocol_id} | {protocol_title}")

        try:
            apag_record = build_apag_record(record)
            apag_records.append(apag_record)
            newly_processed += 1
            print(f"Generated steps: {len(apag_record['steps'])}")
        except Exception as e:
            error_records.append(build_error_record(record, str(e)))
            newly_processed += 1
            print(f"[ERROR] {e}")

        if newly_processed % CHECKPOINT_INTERVAL == 0:
            save_jsonl(apag_records, OUTPUT_PATH)
            save_jsonl(error_records, ERROR_OUTPUT_PATH)
            print(
                f"[CHECKPOINT] newly_processed={newly_processed} | "
                f"apag_records={len(apag_records)} | errors={len(error_records)}"
            )

    save_jsonl(apag_records, OUTPUT_PATH)
    save_jsonl(error_records, ERROR_OUTPUT_PATH)

    print("=" * 60)
    print(f"Generated APAG draft records: {len(apag_records)}")
    print(f"Errors: {len(error_records)}")
    print(f"Newly processed: {newly_processed}")
    print(f"Output path: {OUTPUT_PATH}")
    print(f"Error output path: {ERROR_OUTPUT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()