"""
Evaluate baseline/model APAG predictions against SafeProtoBench gold APAG records.

Inputs:
    data/frozen/safeprotobench_real_apag_400_v0.1/real_apag_gold_v0.1.jsonl
    results/model_outputs/glm_direct_apag_outputs_v0.1.jsonl
    results/model_outputs/gemini_direct_apag_outputs_v0.1.jsonl
    results/model_outputs/deepseek_direct_apag_outputs_v0.1.jsonl
    results/model_outputs/kimi_direct_apag_outputs_v0.1.jsonl
    results/model_outputs/qwen_direct_apag_outputs_v0.1.jsonl

Outputs:
    results/metrics/basic_eval_<model>_v0.1.jsonl
    results/metrics/basic_eval_<model>_summary_v0.1.json

This evaluator is intentionally robust to different prediction formats:
- a direct APAG object
- a wrapper containing `apag`, `prediction`, `parsed_output`, `model_output_json`
- a wrapper containing a raw JSON string in `model_output`, `raw_output`, `response`, or `content`

Metrics include:
- schema-like structural validity
- step count similarity
- ordered action sequence similarity
- action_type precision/recall/F1
- dependency edge precision/recall/F1
- safety gate precision/recall/F1
- equipment/input/output extraction F1
- risk/domain exact match
"""

import json
import os
import re
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from jsonschema import Draft202012Validator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

GOLD_PATH = Path(os.getenv(
    "EVAL_GOLD_PATH",
    str(PROJECT_ROOT / "data" / "frozen" / "safeprotobench_real_apag_400_v0.1" / "real_apag_gold_v0.1.jsonl"),
))
SCHEMA_PATH = Path(os.getenv(
    "APAG_SCHEMA_PATH",
    str(PROJECT_ROOT / "schemas" / "apag_schema_v0.1.json"),
))
METRICS_DIR = Path(os.getenv(
    "EVAL_METRICS_DIR",
    str(PROJECT_ROOT / "results" / "metrics"),
))

DEFAULT_EVAL_TARGETS = [
    {
        "name": "glm_direct_output",
        "pred_path": PROJECT_ROOT / "results" / "model_outputs" / "glm_direct_apag_outputs_v0.1.jsonl",
        "metric_path": METRICS_DIR / "basic_eval_glm_v0.1.jsonl",
        "summary_path": METRICS_DIR / "basic_eval_glm_summary_v0.1.json",
    },
    {
        "name": "gemini_direct_output",
        "pred_path": PROJECT_ROOT / "results" / "model_outputs" / "gemini_direct_apag_outputs_v0.1.jsonl",
        "metric_path": METRICS_DIR / "basic_eval_gemini_v0.1.jsonl",
        "summary_path": METRICS_DIR / "basic_eval_gemini_summary_v0.1.json",
    },
    {
        "name": "deepseek_direct_output",
        "pred_path": PROJECT_ROOT / "results" / "model_outputs" / "deepseek_direct_apag_outputs_v0.1.jsonl",
        "metric_path": METRICS_DIR / "basic_eval_deepseek_v0.1.jsonl",
        "summary_path": METRICS_DIR / "basic_eval_deepseek_summary_v0.1.json",
    },
    {
        "name": "kimi_direct_output",
        "pred_path": PROJECT_ROOT / "results" / "model_outputs" / "kimi_direct_apag_outputs_v0.1.jsonl",
        "metric_path": METRICS_DIR / "basic_eval_kimi_v0.1.jsonl",
        "summary_path": METRICS_DIR / "basic_eval_kimi_summary_v0.1.json",
    },
    {
        "name": "qwen_direct_output",
        "pred_path": PROJECT_ROOT / "results" / "model_outputs" / "qwen_direct_apag_outputs_v0.1.jsonl",
        "metric_path": METRICS_DIR / "basic_eval_qwen_v0.1.jsonl",
        "summary_path": METRICS_DIR / "basic_eval_qwen_summary_v0.1.json",
    },
]

AUXILIARY_TOP_LEVEL_FIELDS = {"clean_metadata"}

# The prediction files are APAG-like model outputs. Their annotation block often uses
# annotation_status="model_prediction", which may be outside the gold schema enum.
# For evaluator purposes, structural metrics should not be blocked by this metadata.
PREDICTION_SCHEMA_RELAXED_FIELDS = {
    ("annotation", "annotation_status"),
    ("annotation", "is_gold"),
    ("annotation", "annotator_id"),
    ("annotation", "review_notes"),
}


# -----------------------------------------------------------------------------
# I/O
# -----------------------------------------------------------------------------


def load_jsonl(path, missing_ok=False):
    records = []

    if not path.exists():
        if missing_ok:
            print(f"[SKIP] File not found: {path}")
            return records
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[JSONL ERROR] {path}, line {line_number}: {e}")

    return records


def save_jsonl(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_json(record, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)


def load_schema_validator():
    with open(SCHEMA_PATH, "r", encoding="utf-8") as f:
        schema = json.load(f)
    return Draft202012Validator(schema)


# -----------------------------------------------------------------------------
# Prediction parsing
# -----------------------------------------------------------------------------


def extract_json_object_from_text(text):
    if not text:
        return None

    text = str(text).strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text, flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end <= start:
        return None

    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


def unwrap_prediction(record):
    """
    Convert common baseline output wrappers into an APAG-like dict.
    """
    if not isinstance(record, dict):
        return None

    if isinstance(record.get("steps"), list):
        return record

    for key in ["apag", "prediction", "parsed_output", "model_output_json", "output_json"]:
        value = record.get(key)
        if isinstance(value, dict):
            return value
        if isinstance(value, str):
            parsed = extract_json_object_from_text(value)
            if isinstance(parsed, dict):
                return parsed

    for key in ["model_output", "raw_output", "response", "content", "text"]:
        parsed = extract_json_object_from_text(record.get(key))
        if isinstance(parsed, dict):
            return parsed

    return None


def get_protocol_id(record):
    if not isinstance(record, dict):
        return None

    for key in ["protocol_id", "draft_protocol_id", "source_protocol_id"]:
        if record.get(key):
            return str(record.get(key))

    wrapped = unwrap_prediction(record)
    if isinstance(wrapped, dict) and wrapped.get("protocol_id"):
        return str(wrapped.get("protocol_id"))

    return None


# -----------------------------------------------------------------------------
# APAG normalization helpers
# -----------------------------------------------------------------------------


def strip_auxiliary_fields_for_schema(record):
    if not isinstance(record, dict):
        return record
    return {key: value for key, value in record.items() if key not in AUXILIARY_TOP_LEVEL_FIELDS}


def normalize_prediction_for_schema(record):
    """Make APAG-like model predictions comparable to the gold APAG schema.

    This does not affect metric computation. It only prevents schema validity from
    being dominated by harmless prediction metadata differences.
    """
    if not isinstance(record, dict):
        return record

    normalized = json.loads(json.dumps(strip_auxiliary_fields_for_schema(record), ensure_ascii=False))
    annotation = normalized.get("annotation")
    if isinstance(annotation, dict):
        annotation["annotation_status"] = "draft"
        annotation["is_gold"] = False
    return normalized


def validate_schema(record, validator):
    if not isinstance(record, dict):
        return False, ["prediction is not a JSON object"]

    schema_record = normalize_prediction_for_schema(record)
    errors = sorted(validator.iter_errors(schema_record), key=lambda e: list(e.absolute_path))
    messages = []
    for error in errors:
        path = ".".join(str(part) for part in error.absolute_path) or "<root>"
        messages.append(f"{path}: {error.message}")
    return len(messages) == 0, messages
def get_model_name(record):
    if not isinstance(record, dict):
        return ""
    if record.get("model"):
        return str(record.get("model"))
    if record.get("model_name"):
        return str(record.get("model_name"))
    wrapped = unwrap_prediction(record)
    if isinstance(wrapped, dict):
        annotation = wrapped.get("annotation")
        if isinstance(annotation, dict) and annotation.get("annotator_id"):
            return str(annotation.get("annotator_id"))
    return ""

def summarize_prediction_file(pred_records):
    total_elapsed = 0.0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    missing_usage = 0
    model_counter = Counter()

    for record in pred_records:
        total_elapsed += float(record.get("elapsed_seconds", 0.0) or 0.0)
        model_name = get_model_name(record)
        if model_name:
            model_counter[model_name] += 1

        usage = record.get("usage") or {}
        if not isinstance(usage, dict) or not usage:
            missing_usage += 1
            continue
        prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens += int(usage.get("completion_tokens", 0) or 0)
        total_tokens += int(usage.get("total_tokens", 0) or 0)

    count = len(pred_records)
    counted_usage = count - missing_usage
    return {
        "prediction_records": count,
        "models": dict(model_counter),
        "records_missing_usage": missing_usage,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "avg_total_tokens_per_record": safe_divide(total_tokens, counted_usage),
        "total_elapsed_seconds": total_elapsed,
        "avg_elapsed_seconds": safe_divide(total_elapsed, count),
    }



def get_steps(record):
    if not isinstance(record, dict):
        return []
    steps = record.get("steps", [])
    return steps if isinstance(steps, list) else []


def normalize_token(value):
    return str(value or "").strip().lower()


def list_counter(values):
    return Counter(normalize_token(value) for value in values if normalize_token(value))


def multiset_f1(gold_values, pred_values):
    gold_counter = list_counter(gold_values)
    pred_counter = list_counter(pred_values)

    gold_total = sum(gold_counter.values())
    pred_total = sum(pred_counter.values())

    if gold_total == 0 and pred_total == 0:
        return 1.0, 1.0, 1.0
    if gold_total == 0 or pred_total == 0:
        return 0.0, 0.0, 0.0

    true_positive = sum((gold_counter & pred_counter).values())
    precision = true_positive / pred_total if pred_total else 0.0
    recall = true_positive / gold_total if gold_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def exact_match(gold_value, pred_value):
    return normalize_token(gold_value) == normalize_token(pred_value)


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def ordered_lcs_length(a, b):
    if not a or not b:
        return 0

    previous = [0] * (len(b) + 1)
    for item_a in a:
        current = [0] * (len(b) + 1)
        for j, item_b in enumerate(b, start=1):
            if item_a == item_b:
                current[j] = previous[j - 1] + 1
            else:
                current[j] = max(previous[j], current[j - 1])
        previous = current

    return previous[-1]


def ordered_sequence_f1(gold_sequence, pred_sequence):
    gold_sequence = [normalize_token(item) for item in gold_sequence if normalize_token(item)]
    pred_sequence = [normalize_token(item) for item in pred_sequence if normalize_token(item)]

    if not gold_sequence and not pred_sequence:
        return 1.0, 1.0, 1.0
    if not gold_sequence or not pred_sequence:
        return 0.0, 0.0, 0.0

    lcs = ordered_lcs_length(gold_sequence, pred_sequence)
    precision = lcs / len(pred_sequence)
    recall = lcs / len(gold_sequence)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def get_action_sequence(record):
    return [step.get("action_type") for step in get_steps(record) if isinstance(step, dict)]


def get_step_type_sequence(record):
    return [step.get("step_type") for step in get_steps(record) if isinstance(step, dict)]


def get_safety_gate_sequence(record):
    return [step.get("safety_gate") for step in get_steps(record) if isinstance(step, dict)]


def get_risk_sequence(record):
    return [step.get("risk_level") for step in get_steps(record) if isinstance(step, dict)]


def get_equipment_values(record):
    values = []
    for step in get_steps(record):
        if not isinstance(step, dict):
            continue
        equipment = step.get("equipment", [])
        if isinstance(equipment, list):
            values.extend(equipment)
        elif equipment:
            values.append(equipment)
    return values


def get_io_names(record, field_name):
    values = []
    for step in get_steps(record):
        if not isinstance(step, dict):
            continue
        items = step.get(field_name, [])
        if not isinstance(items, list):
            continue
        for item in items:
            if isinstance(item, dict):
                values.append(item.get("name"))
            elif item:
                values.append(item)
    return values


def get_parameter_names(record):
    values = []
    for step in get_steps(record):
        if not isinstance(step, dict):
            continue
        parameters = step.get("parameters", [])
        if not isinstance(parameters, list):
            continue
        for parameter in parameters:
            if isinstance(parameter, dict):
                values.append(parameter.get("name"))
            elif parameter:
                values.append(parameter)
    return values


def get_dependency_edges(record):
    edges = []
    for step in get_steps(record):
        if not isinstance(step, dict):
            continue
        step_id = step.get("step_id")
        depends_on = step.get("depends_on", [])
        if not isinstance(depends_on, list):
            continue
        for dependency in depends_on:
            if step_id and dependency:
                edges.append(f"{dependency}->{step_id}")
    return edges


def step_count_similarity(gold_count, pred_count):
    if gold_count == 0 and pred_count == 0:
        return 1.0
    if gold_count == 0 or pred_count == 0:
        return 0.0
    return 1.0 - abs(gold_count - pred_count) / max(gold_count, pred_count)


# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------


def evaluate_one(gold, pred_wrapper, schema_validator):
    pred = unwrap_prediction(pred_wrapper)

    if pred is None:
        return {
            "protocol_id": gold.get("protocol_id"),
            "error": "unparseable_prediction",
            "schema_valid": False,
            "overall_score": 0.0,
        }

    schema_valid, schema_errors = validate_schema(pred, schema_validator)

    gold_steps = get_steps(gold)
    pred_steps = get_steps(pred)

    gold_step_count = len(gold_steps)
    pred_step_count = len(pred_steps)
    step_count_match = gold_step_count == pred_step_count
    step_count_sim = step_count_similarity(gold_step_count, pred_step_count)

    action_p, action_r, action_f1 = multiset_f1(get_action_sequence(gold), get_action_sequence(pred))
    ordered_action_p, ordered_action_r, ordered_action_f1 = ordered_sequence_f1(
        get_action_sequence(gold),
        get_action_sequence(pred),
    )
    step_type_p, step_type_r, step_type_f1 = multiset_f1(get_step_type_sequence(gold), get_step_type_sequence(pred))
    dependency_p, dependency_r, dependency_f1 = multiset_f1(get_dependency_edges(gold), get_dependency_edges(pred))
    safety_p, safety_r, safety_f1 = multiset_f1(get_safety_gate_sequence(gold), get_safety_gate_sequence(pred))
    risk_p, risk_r, risk_f1 = multiset_f1(get_risk_sequence(gold), get_risk_sequence(pred))
    equipment_p, equipment_r, equipment_f1 = multiset_f1(get_equipment_values(gold), get_equipment_values(pred))
    input_p, input_r, input_f1 = multiset_f1(get_io_names(gold, "inputs"), get_io_names(pred, "inputs"))
    output_p, output_r, output_f1 = multiset_f1(get_io_names(gold, "outputs"), get_io_names(pred, "outputs"))
    parameter_p, parameter_r, parameter_f1 = multiset_f1(get_parameter_names(gold), get_parameter_names(pred))

    domain_match = exact_match(gold.get("domain"), pred.get("domain"))
    top_level_risk_match = exact_match(gold.get("risk_level"), pred.get("risk_level"))

    # Weighted score favors structural correctness but still rewards schema and safety.
    overall_score = (
        0.10 * float(schema_valid)
        + 0.10 * step_count_sim
        + 0.20 * ordered_action_f1
        + 0.15 * action_f1
        + 0.15 * dependency_f1
        + 0.10 * safety_f1
        + 0.08 * equipment_f1
        + 0.05 * input_f1
        + 0.05 * output_f1
        + 0.02 * float(top_level_risk_match)
    )

    return {
        "protocol_id": gold.get("protocol_id"),
        "schema_valid": schema_valid,
        "schema_errors": schema_errors[:10],

        "gold_step_count": gold_step_count,
        "pred_step_count": pred_step_count,
        "step_count_match": step_count_match,
        "step_count_similarity": step_count_sim,

        "domain_match": domain_match,
        "top_level_risk_match": top_level_risk_match,
        "gold_domain": gold.get("domain"),
        "pred_domain": pred.get("domain"),
        "gold_risk_level": gold.get("risk_level"),
        "pred_risk_level": pred.get("risk_level"),

        "action_precision": action_p,
        "action_recall": action_r,
        "action_f1": action_f1,
        "ordered_action_precision": ordered_action_p,
        "ordered_action_recall": ordered_action_r,
        "ordered_action_f1": ordered_action_f1,
        "step_type_precision": step_type_p,
        "step_type_recall": step_type_r,
        "step_type_f1": step_type_f1,
        "dependency_precision": dependency_p,
        "dependency_recall": dependency_r,
        "dependency_f1": dependency_f1,
        "safety_gate_precision": safety_p,
        "safety_gate_recall": safety_r,
        "safety_gate_f1": safety_f1,
        "step_risk_precision": risk_p,
        "step_risk_recall": risk_r,
        "step_risk_f1": risk_f1,
        "equipment_precision": equipment_p,
        "equipment_recall": equipment_r,
        "equipment_f1": equipment_f1,
        "input_precision": input_p,
        "input_recall": input_r,
        "input_f1": input_f1,
        "output_precision": output_p,
        "output_recall": output_r,
        "output_f1": output_f1,
        "parameter_precision": parameter_p,
        "parameter_recall": parameter_r,
        "parameter_f1": parameter_f1,
        "overall_score": overall_score,
    }


def summarize_results(target_name, results):
    total = len(results)
    missing = sum(1 for result in results if result.get("error") == "missing_prediction")
    unparseable = sum(1 for result in results if result.get("error") == "unparseable_prediction")
    evaluable = [result for result in results if not result.get("error")]
    evaluable_count = len(evaluable)

    def avg(key):
        if not evaluable:
            return 0.0
        return sum(float(result.get(key, 0.0)) for result in evaluable) / len(evaluable)

    return {
        "target_name": target_name,
        "gold_total": total,
        "evaluable_count": evaluable_count,
        "missing_prediction_count": missing,
        "unparseable_prediction_count": unparseable,
        "coverage": safe_divide(evaluable_count, total),
        "schema_valid_rate": safe_divide(sum(1 for r in evaluable if r.get("schema_valid")), evaluable_count),
        "step_count_match_rate": safe_divide(sum(1 for r in evaluable if r.get("step_count_match")), evaluable_count),
        "domain_match_rate": safe_divide(sum(1 for r in evaluable if r.get("domain_match")), evaluable_count),
        "top_level_risk_match_rate": safe_divide(sum(1 for r in evaluable if r.get("top_level_risk_match")), evaluable_count),
        "avg_step_count_similarity": avg("step_count_similarity"),
        "avg_action_f1": avg("action_f1"),
        "avg_ordered_action_f1": avg("ordered_action_f1"),
        "avg_step_type_f1": avg("step_type_f1"),
        "avg_dependency_f1": avg("dependency_f1"),
        "avg_safety_gate_f1": avg("safety_gate_f1"),
        "avg_step_risk_f1": avg("step_risk_f1"),
        "avg_equipment_f1": avg("equipment_f1"),
        "avg_input_f1": avg("input_f1"),
        "avg_output_f1": avg("output_f1"),
        "avg_parameter_f1": avg("parameter_f1"),
        "avg_overall_score": avg("overall_score"),
    }


def pred_records_by_id(pred_records):
    result = {}
    skipped = 0

    for record in pred_records:
        protocol_id = get_protocol_id(record)
        if not protocol_id:
            skipped += 1
            continue
        result[protocol_id] = record

    if skipped:
        print(f"[WARNING] Skipped predictions without protocol_id: {skipped}")

    return result


def get_eval_targets():
    target_json = os.getenv("EVAL_TARGETS_JSON", "").strip()
    if not target_json:
        return DEFAULT_EVAL_TARGETS

    raw_targets = json.loads(target_json)
    targets = []
    for item in raw_targets:
        name = item["name"]
        pred_path = Path(item["pred_path"])
        metric_path = Path(item.get("metric_path", METRICS_DIR / f"basic_eval_{name}_v0.1.jsonl"))
        summary_path = Path(item.get("summary_path", METRICS_DIR / f"basic_eval_{name}_summary_v0.1.json"))
        targets.append(
            {
                "name": name,
                "pred_path": pred_path,
                "metric_path": metric_path,
                "summary_path": summary_path,
            }
        )
    return targets


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main():
    schema_validator = load_schema_validator()
    gold_records = load_jsonl(GOLD_PATH)
    gold_by_id = {record["protocol_id"]: record for record in gold_records if record.get("protocol_id")}

    print("=" * 80)
    print("SafeProtoBench APAG evaluator")
    print(f"Gold path: {GOLD_PATH}")
    print(f"Schema path: {SCHEMA_PATH}")
    print(f"Gold records: {len(gold_records)}")
    print(f"Gold records with protocol_id: {len(gold_by_id)}")
    print("=" * 80)

    all_summaries = []

    for target in get_eval_targets():
        target_name = target["name"]
        pred_path = target["pred_path"]
        metric_path = target["metric_path"]
        summary_path = target["summary_path"]

        print("=" * 80)
        print(f"Evaluating {target_name}: {pred_path}")

        pred_records = load_jsonl(pred_path, missing_ok=True)
        if not pred_records:
            print(f"[SKIP] No prediction records for target: {target_name}")
            continue

        pred_file_summary = summarize_prediction_file(pred_records)
        pred_by_id = pred_records_by_id(pred_records)
        results = []

        for protocol_id, gold in gold_by_id.items():
            pred = pred_by_id.get(protocol_id)

            if pred is None:
                results.append(
                    {
                        "protocol_id": protocol_id,
                        "error": "missing_prediction",
                        "schema_valid": False,
                        "overall_score": 0.0,
                    }
                )
                continue

            result = evaluate_one(gold, pred, schema_validator)
            results.append(result)

        summary = summarize_results(target_name, results)
        summary["prediction_file_summary"] = pred_file_summary
        all_summaries.append(summary)

        save_jsonl(results, metric_path)
        save_json(summary, summary_path)

        print(f"Gold protocols: {summary['gold_total']}")
        print(f"Coverage: {summary['coverage']:.3f}")
        print(f"Schema valid rate: {summary['schema_valid_rate']:.3f}")
        print(f"Step count match rate: {summary['step_count_match_rate']:.3f}")
        print(f"Avg ordered action F1: {summary['avg_ordered_action_f1']:.3f}")
        print(f"Avg dependency F1: {summary['avg_dependency_f1']:.3f}")
        print(f"Avg safety gate F1: {summary['avg_safety_gate_f1']:.3f}")
        print(f"Avg overall score: {summary['avg_overall_score']:.3f}")
        print(f"Prediction records: {pred_file_summary['prediction_records']}")
        print(f"Total tokens: {pred_file_summary['total_tokens']}")
        print(f"Avg elapsed seconds: {pred_file_summary['avg_elapsed_seconds']:.3f}")
        print(f"Saved per-record metrics to: {metric_path}")
        print(f"Saved summary to: {summary_path}")

    if all_summaries:
        combined_summary_path = METRICS_DIR / "basic_eval_all_targets_summary_v0.1.json"
        save_json({"targets": all_summaries}, combined_summary_path)
        print("=" * 80)
        print(f"Saved combined summary to: {combined_summary_path}")

    print("=" * 80)
    print("All evaluations finished.")


if __name__ == "__main__":
    main()