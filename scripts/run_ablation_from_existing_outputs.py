#!/usr/bin/env python3
import copy
from collections import defaultdict

from safeprotobench_eval_utils import (
    MODEL_DISPLAY_NAMES,
    MODEL_OUTPUTS,
    PROJECT_ROOT,
    avg,
    ensure_output_dirs,
    index_by_protocol_id,
    jaccard,
    load_gold_records,
    load_jsonl,
    norm,
    prediction_from,
    safe_divide,
    save_csv,
    steps,
)


VARIANTS = {
    "full_pipeline": "当前完整 ultra-fast baseline",
    "no_model_step_classifier": "移除模型 step_type/action_type，改用 majority default=other",
    "no_equipment_completion": "移除本地 equipment 补全，设备列表置空",
    "no_dependency_completion": "移除本地 depends_on 补全，依赖列表置空",
    "default_low_none_safety": "风险/安全门控全部默认 low/none",
}


def clone_prediction(prediction):
    return copy.deepcopy(prediction)


def apply_variant(prediction, variant):
    pred = clone_prediction(prediction)
    for step in steps(pred):
        if not isinstance(step, dict):
            continue
        if variant == "no_model_step_classifier":
            step["action_type"] = "other"
            step["step_type"] = "other"
        elif variant == "no_equipment_completion":
            step["equipment"] = []
        elif variant == "no_dependency_completion":
            step["depends_on"] = []
        elif variant == "default_low_none_safety":
            step["risk_level"] = "low"
            step["safety_gate"] = "none"
    return pred


def exact_set(left, right):
    return {norm(x) for x in left if norm(x)} == {norm(x) for x in right if norm(x)}


def metrics_for_prediction(gold, pred):
    gold_steps = steps(gold)
    pred_steps = steps(pred)
    action_matches = step_type_matches = comparable = 0
    equipment_scores = []
    dependency_matches = risk_matches = safety_matches = 0
    dependency_total = risk_total = safety_total = 0

    for gold_step, pred_step in zip(gold_steps, pred_steps):
        comparable += 1
        if norm(gold_step.get("action_type")) == norm(pred_step.get("action_type")):
            action_matches += 1
        if norm(gold_step.get("step_type")) == norm(pred_step.get("step_type")):
            step_type_matches += 1
        equipment_scores.append(jaccard(gold_step.get("equipment", []), pred_step.get("equipment", [])))

        dependency_total += 1
        if exact_set(gold_step.get("depends_on", []), pred_step.get("depends_on", [])):
            dependency_matches += 1

        risk_total += 1
        if norm(gold_step.get("risk_level")) == norm(pred_step.get("risk_level")):
            risk_matches += 1

        safety_total += 1
        if norm(gold_step.get("safety_gate")) == norm(pred_step.get("safety_gate")):
            safety_matches += 1

    return {
        "action_type_accuracy": safe_divide(action_matches, comparable),
        "step_type_accuracy": safe_divide(step_type_matches, comparable),
        "equipment_jaccard": avg(equipment_scores),
        "dependency_exact_match_rate": safe_divide(dependency_matches, dependency_total),
        "risk_level_accuracy": safe_divide(risk_matches, risk_total),
        "safety_gate_accuracy": safe_divide(safety_matches, safety_total),
    }


def main():
    ensure_output_dirs()
    gold_records = load_gold_records()
    gold_by_id = {record["protocol_id"]: record for record in gold_records if record.get("protocol_id")}
    rows = []

    for model_key, output_path in MODEL_OUTPUTS.items():
        records = load_jsonl(output_path, missing_ok=True)
        pred_by_id, _, _ = index_by_protocol_id(records)
        accum = {variant: defaultdict(list) for variant in VARIANTS}

        for protocol_id, gold in gold_by_id.items():
            wrapper = pred_by_id.get(protocol_id)
            pred = prediction_from(wrapper)
            if not isinstance(pred, dict):
                continue
            for variant in VARIANTS:
                variant_pred = pred if variant == "full_pipeline" else apply_variant(pred, variant)
                metrics = metrics_for_prediction(gold, variant_pred)
                for key, value in metrics.items():
                    accum[variant][key].append(value)

        for variant, values in accum.items():
            row = {
                "model_key": model_key,
                "model_name": MODEL_DISPLAY_NAMES.get(model_key, model_key),
                "variant": variant,
                "variant_description": VARIANTS[variant],
            }
            for metric, metric_values in values.items():
                row[metric] = avg(metric_values)
            rows.append(row)

    metric_fields = [
        "action_type_accuracy",
        "step_type_accuracy",
        "equipment_jaccard",
        "dependency_exact_match_rate",
        "risk_level_accuracy",
        "safety_gate_accuracy",
    ]
    aggregate_rows = []
    by_variant = defaultdict(list)
    for row in rows:
        by_variant[row["variant"]].append(row)
    for variant, variant_rows in by_variant.items():
        aggregate = {
            "model_key": "average",
            "model_name": "Five-model average",
            "variant": variant,
            "variant_description": VARIANTS[variant],
        }
        for metric in metric_fields:
            aggregate[metric] = avg([float(row[metric]) for row in variant_rows])
        aggregate_rows.append(aggregate)

    fields = ["model_key", "model_name", "variant", "variant_description", *metric_fields]
    detail_path = PROJECT_ROOT / "results" / "tables" / "ablation_detail_v0.1.csv"
    summary_path = PROJECT_ROOT / "results" / "tables" / "ablation_summary_v0.1.csv"
    save_csv(rows, detail_path, fields)
    save_csv(aggregate_rows, summary_path, fields)
    print(f"Saved: {detail_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
