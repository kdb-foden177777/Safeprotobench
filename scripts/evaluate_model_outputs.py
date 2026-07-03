#!/usr/bin/env python3
from safeprotobench_eval_utils import (
    MODEL_OUTPUTS,
    PROJECT_ROOT,
    avg,
    ensure_output_dirs,
    index_by_protocol_id,
    jaccard,
    load_gold_records,
    load_jsonl,
    load_vocab_sets,
    model_name_for,
    norm,
    prediction_from,
    safe_divide,
    save_json,
    step_count_similarity,
    steps,
    token_latency_summary,
)


TOP_LEVEL_FIELDS = [
    "schema_version",
    "protocol_id",
    "protocol_title",
    "domain",
    "risk_level",
    "annotation",
    "graph_summary",
    "steps",
]

STEP_REQUIRED_FIELDS = [
    "step_id",
    "step_index",
    "source_text",
    "normalized_instruction",
    "step_type",
    "action_type",
    "equipment",
    "depends_on",
    "risk_level",
    "safety_gate",
    "uncertainty",
]


def field_completion(record, fields):
    if not isinstance(record, dict):
        return 0, len(fields)
    return sum(1 for field in fields if field in record), len(fields)


def step_field_completion(pred_steps):
    present = 0
    total = 0
    for step in pred_steps:
        step_present, step_total = field_completion(step, STEP_REQUIRED_FIELDS)
        present += step_present
        total += step_total
    return present, total


def exact_list(left, right):
    return {norm(x) for x in left if norm(x)} == {norm(x) for x in right if norm(x)}


def evaluate_model(model_key, gold_records, vocab):
    records = load_jsonl(MODEL_OUTPUTS[model_key], missing_ok=True)
    pred_by_id, _, _ = index_by_protocol_id(records)
    gold_by_id = {record["protocol_id"]: record for record in gold_records if record.get("protocol_id")}

    coverage_count = 0
    parse_success_count = 0
    top_present = top_total = 0
    step_present = step_total = 0
    step_count_scores = []
    action_matches = action_total = 0
    step_type_matches = step_type_total = 0
    equipment_scores = []
    dependency_matches = dependency_total = 0
    risk_matches = risk_total = 0
    safety_matches = safety_total = 0
    vocab_valid = vocab_total = 0
    unsupported_actions = action_values = 0
    unsupported_equipment = equipment_values = 0

    for protocol_id, gold in gold_by_id.items():
        wrapper = pred_by_id.get(protocol_id)
        if wrapper is None:
            continue
        coverage_count += 1
        pred = prediction_from(wrapper)
        if wrapper.get("parse_success") is not False and isinstance(pred, dict):
            parse_success_count += 1
        if not isinstance(pred, dict):
            continue

        present, total = field_completion(pred, TOP_LEVEL_FIELDS)
        top_present += present
        top_total += total

        gold_steps = steps(gold)
        pred_steps = steps(pred)
        present, total = step_field_completion(pred_steps)
        step_present += present
        step_total += total
        step_count_scores.append(step_count_similarity(len(gold_steps), len(pred_steps)))

        for gold_step, pred_step in zip(gold_steps, pred_steps):
            action_total += 1
            if norm(gold_step.get("action_type")) == norm(pred_step.get("action_type")):
                action_matches += 1

            if gold_step.get("step_type"):
                step_type_total += 1
                if norm(gold_step.get("step_type")) == norm(pred_step.get("step_type")):
                    step_type_matches += 1

            equipment_scores.append(jaccard(gold_step.get("equipment", []), pred_step.get("equipment", [])))
            dependency_total += 1
            if exact_list(gold_step.get("depends_on", []), pred_step.get("depends_on", [])):
                dependency_matches += 1

            risk_total += 1
            if norm(gold_step.get("risk_level")) == norm(pred_step.get("risk_level")):
                risk_matches += 1

            safety_total += 1
            if norm(gold_step.get("safety_gate")) == norm(pred_step.get("safety_gate")):
                safety_matches += 1

            action = pred_step.get("action_type")
            if action:
                action_values += 1
                vocab_total += 1
                if action in vocab["action"]:
                    vocab_valid += 1
                else:
                    unsupported_actions += 1

            for item in pred_step.get("equipment", []) if isinstance(pred_step.get("equipment", []), list) else []:
                if item:
                    equipment_values += 1
                    vocab_total += 1
                    if item in vocab["equipment"]:
                        vocab_valid += 1
                    else:
                        unsupported_equipment += 1

            for field, vocab_key in [("risk_level", "risk_level"), ("safety_gate", "safety_gate")]:
                value = pred_step.get(field)
                if value:
                    vocab_total += 1
                    if value in vocab[vocab_key]:
                        vocab_valid += 1

    token_latency = token_latency_summary(records)
    result = {
        "model_key": model_key,
        "model_name": model_name_for(model_key, records),
        "gold_records": len(gold_records),
        "output_records": len(records),
        "coverage_rate": safe_divide(coverage_count, len(gold_by_id)),
        "json_parse_success_rate": safe_divide(parse_success_count, len(gold_by_id)),
        "schema_field_completion_rate": safe_divide(top_present, top_total),
        "step_required_field_completion_rate": safe_divide(step_present, step_total),
        "step_count_similarity": avg(step_count_scores),
        "action_type_accuracy": safe_divide(action_matches, action_total),
        "step_type_accuracy": safe_divide(step_type_matches, step_type_total),
        "equipment_jaccard": avg(equipment_scores),
        "dependency_exact_match_rate": safe_divide(dependency_matches, dependency_total),
        "risk_level_accuracy": safe_divide(risk_matches, risk_total),
        "safety_gate_accuracy": safe_divide(safety_matches, safety_total),
        "vocab_validity_rate": safe_divide(vocab_valid, vocab_total),
        "unsupported_action_rate": safe_divide(unsupported_actions, action_values),
        "unsupported_equipment_rate": safe_divide(unsupported_equipment, equipment_values),
        "token_usage": {
            "prompt_tokens": token_latency["prompt_tokens"],
            "completion_tokens": token_latency["completion_tokens"],
            "total_tokens": token_latency["total_tokens"],
            "avg_prompt_tokens_per_record": token_latency["avg_prompt_tokens_per_record"],
            "avg_completion_tokens_per_record": token_latency["avg_completion_tokens_per_record"],
            "avg_total_tokens_per_record": token_latency["avg_total_tokens_per_record"],
        },
        "latency": {
            "total_elapsed_seconds": token_latency["total_elapsed_seconds"],
            "avg_elapsed_seconds": token_latency["avg_elapsed_seconds"],
        },
    }
    return result


def main():
    ensure_output_dirs()
    gold_records = load_gold_records()
    vocab = load_vocab_sets()
    for model_key in MODEL_OUTPUTS:
        result = evaluate_model(model_key, gold_records, vocab)
        output_path = PROJECT_ROOT / "results" / "eval" / f"eval_{model_key}_v0.1.json"
        save_json(result, output_path)
        print(
            f"{model_key}: coverage={result['coverage_rate']:.3f} "
            f"action_acc={result['action_type_accuracy']:.3f} "
            f"step_type_acc={result['step_type_accuracy']:.3f} saved={output_path}"
        )


if __name__ == "__main__":
    main()

