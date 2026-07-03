#!/usr/bin/env python3
from collections import Counter

from safeprotobench_eval_utils import (
    MODEL_OUTPUTS,
    PROJECT_ROOT,
    ensure_output_dirs,
    index_by_protocol_id,
    load_gold_records,
    load_jsonl,
    load_vocab_sets,
    norm,
    prediction_from,
    save_csv,
    save_jsonl,
    steps,
)


ERROR_TYPES = [
    "missing_prediction",
    "step_count_mismatch",
    "action_type_error",
    "step_type_error",
    "equipment_missing",
    "equipment_hallucination",
    "dependency_error",
    "safety_gate_error",
    "risk_level_error",
    "unsupported_vocab",
]


def set_norm(values):
    return {norm(value) for value in values if norm(value)}


def add_example(examples, counters, model_key, protocol_id, title, step_index, source_text, error_type, gold_step=None, pred_step=None):
    counters[(model_key, error_type)] += 1
    if len([item for item in examples if item["model_key"] == model_key and item["error_type"] == error_type]) >= 20:
        return
    examples.append(
        {
            "model_key": model_key,
            "protocol_id": protocol_id,
            "protocol_title": title,
            "step_index": step_index,
            "source_text": source_text,
            "gold_action_type": (gold_step or {}).get("action_type"),
            "pred_action_type": (pred_step or {}).get("action_type"),
            "gold_step_type": (gold_step or {}).get("step_type"),
            "pred_step_type": (pred_step or {}).get("step_type"),
            "gold_equipment": (gold_step or {}).get("equipment", []),
            "pred_equipment": (pred_step or {}).get("equipment", []),
            "gold_depends_on": (gold_step or {}).get("depends_on", []),
            "pred_depends_on": (pred_step or {}).get("depends_on", []),
            "gold_safety_gate": (gold_step or {}).get("safety_gate"),
            "pred_safety_gate": (pred_step or {}).get("safety_gate"),
            "gold_risk_level": (gold_step or {}).get("risk_level"),
            "pred_risk_level": (pred_step or {}).get("risk_level"),
            "error_type": error_type,
        }
    )


def main():
    ensure_output_dirs()
    gold_records = load_gold_records()
    gold_by_id = {record["protocol_id"]: record for record in gold_records if record.get("protocol_id")}
    vocab = load_vocab_sets()
    counters = Counter()
    examples = []

    for model_key, output_path in MODEL_OUTPUTS.items():
        records = load_jsonl(output_path, missing_ok=True)
        pred_by_id, _, _ = index_by_protocol_id(records)
        for protocol_id, gold in gold_by_id.items():
            wrapper = pred_by_id.get(protocol_id)
            if wrapper is None:
                add_example(examples, counters, model_key, protocol_id, gold.get("protocol_title"), None, "", "missing_prediction")
                continue
            pred = prediction_from(wrapper)
            if not isinstance(pred, dict):
                add_example(examples, counters, model_key, protocol_id, gold.get("protocol_title"), None, "", "missing_prediction")
                continue

            gold_steps = steps(gold)
            pred_steps = steps(pred)
            if len(gold_steps) != len(pred_steps):
                source_text = gold_steps[0].get("source_text", "") if gold_steps else ""
                add_example(examples, counters, model_key, protocol_id, gold.get("protocol_title"), None, source_text, "step_count_mismatch")

            for gold_step, pred_step in zip(gold_steps, pred_steps):
                step_index = gold_step.get("step_index")
                source_text = gold_step.get("source_text", "")
                if norm(gold_step.get("action_type")) != norm(pred_step.get("action_type")):
                    add_example(examples, counters, model_key, protocol_id, gold.get("protocol_title"), step_index, source_text, "action_type_error", gold_step, pred_step)
                if norm(gold_step.get("step_type")) != norm(pred_step.get("step_type")):
                    add_example(examples, counters, model_key, protocol_id, gold.get("protocol_title"), step_index, source_text, "step_type_error", gold_step, pred_step)

                gold_equipment = set_norm(gold_step.get("equipment", []))
                pred_equipment = set_norm(pred_step.get("equipment", []))
                if gold_equipment - pred_equipment:
                    add_example(examples, counters, model_key, protocol_id, gold.get("protocol_title"), step_index, source_text, "equipment_missing", gold_step, pred_step)
                if pred_equipment - gold_equipment:
                    add_example(examples, counters, model_key, protocol_id, gold.get("protocol_title"), step_index, source_text, "equipment_hallucination", gold_step, pred_step)

                if set_norm(gold_step.get("depends_on", [])) != set_norm(pred_step.get("depends_on", [])):
                    add_example(examples, counters, model_key, protocol_id, gold.get("protocol_title"), step_index, source_text, "dependency_error", gold_step, pred_step)
                if norm(gold_step.get("safety_gate")) != norm(pred_step.get("safety_gate")):
                    add_example(examples, counters, model_key, protocol_id, gold.get("protocol_title"), step_index, source_text, "safety_gate_error", gold_step, pred_step)
                if norm(gold_step.get("risk_level")) != norm(pred_step.get("risk_level")):
                    add_example(examples, counters, model_key, protocol_id, gold.get("protocol_title"), step_index, source_text, "risk_level_error", gold_step, pred_step)

                unsupported = False
                if pred_step.get("action_type") and pred_step.get("action_type") not in vocab["action"]:
                    unsupported = True
                for item in pred_step.get("equipment", []) if isinstance(pred_step.get("equipment", []), list) else []:
                    if item and item not in vocab["equipment"]:
                        unsupported = True
                if unsupported:
                    add_example(examples, counters, model_key, protocol_id, gold.get("protocol_title"), step_index, source_text, "unsupported_vocab", gold_step, pred_step)

    rows = []
    for model_key in MODEL_OUTPUTS:
        total = sum(count for (model, _), count in counters.items() if model == model_key)
        for error_type in ERROR_TYPES:
            count = counters[(model_key, error_type)]
            rows.append(
                {
                    "model_key": model_key,
                    "error_type": error_type,
                    "count": count,
                    "share_of_model_errors": round(count / total, 6) if total else 0,
                }
            )

    summary_path = PROJECT_ROOT / "results" / "tables" / "error_type_summary_v0.1.csv"
    examples_path = PROJECT_ROOT / "results" / "tables" / "error_cases_top_examples_v0.1.jsonl"
    save_csv(rows, summary_path, ["model_key", "error_type", "count", "share_of_model_errors"])
    save_jsonl(examples, examples_path)
    print(f"Saved: {summary_path}")
    print(f"Saved: {examples_path}")


if __name__ == "__main__":
    main()

