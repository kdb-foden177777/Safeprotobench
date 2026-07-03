#!/usr/bin/env python3
import json
import math

from safeprotobench_eval_utils import (
    MODEL_DISPLAY_NAMES,
    MODEL_OUTPUTS,
    PROJECT_ROOT,
    ensure_output_dirs,
    load_json,
    load_jsonl,
    save_csv,
    safe_divide,
)


MODEL_FIELDS = [
    "model_key",
    "model_name",
    "coverage_rate",
    "json_parse_success_rate",
    "schema_field_completion_rate",
    "step_required_field_completion_rate",
    "step_count_similarity",
    "action_type_accuracy",
    "step_type_accuracy",
    "equipment_jaccard",
    "dependency_exact_match_rate",
    "risk_level_accuracy",
    "safety_gate_accuracy",
    "vocab_validity_rate",
    "unsupported_action_rate",
    "unsupported_equipment_rate",
]

TOKEN_FIELDS = [
    "model_key",
    "model_name",
    "records",
    "token_source",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "avg_prompt_tokens_per_record",
    "avg_completion_tokens_per_record",
    "avg_total_tokens_per_record",
    "total_elapsed_seconds",
    "avg_elapsed_seconds",
]


def rounded(row):
    result = {}
    for key, value in row.items():
        result[key] = round(value, 6) if isinstance(value, float) else value
    return result


def estimate_completion_tokens_from_output_chars(records, chars_per_token=4.0):
    output_chars = 0
    for record in records:
        raw = record.get("raw_response")
        if raw:
            output_chars += len(str(raw))
            continue
        compact = record.get("compact_label_response")
        if compact is not None:
            output_chars += len(json.dumps(compact, ensure_ascii=False))
            continue
        prediction = record.get("prediction")
        if prediction is not None:
            output_chars += len(json.dumps(prediction, ensure_ascii=False))
    return int(math.ceil(output_chars / chars_per_token)), output_chars


def main():
    ensure_output_dirs()
    model_rows = []
    eval_data = {}
    for model_key in MODEL_OUTPUTS:
        path = PROJECT_ROOT / "results" / "eval" / f"eval_{model_key}_v0.1.json"
        data = load_json(path)
        data["model_name"] = MODEL_DISPLAY_NAMES.get(model_key, data.get("model_name"))
        eval_data[model_key] = data
        model_rows.append(rounded({field: data.get(field) for field in MODEL_FIELDS}))

    measured_prompt_tokens = 0
    measured_records = 0
    for model_key, data in eval_data.items():
        token = data.get("token_usage", {})
        if model_key == "glm":
            continue
        measured_prompt_tokens += int(token.get("prompt_tokens", 0) or 0)
        measured_records += int(data.get("output_records", 0) or 0)
    peer_avg_prompt_tokens = safe_divide(measured_prompt_tokens, measured_records)

    token_rows = []
    for model_key in MODEL_OUTPUTS:
        data = eval_data[model_key]
        token = data.get("token_usage", {})
        latency = data.get("latency", {})
        token_source = "api_usage"
        prompt_tokens = int(token.get("prompt_tokens", 0) or 0)
        completion_tokens = int(token.get("completion_tokens", 0) or 0)
        total_tokens = int(token.get("total_tokens", 0) or 0)
        records = int(data.get("output_records", 0) or 0)

        if model_key == "glm" and total_tokens == 0:
            glm_records = load_jsonl(MODEL_OUTPUTS[model_key], missing_ok=True)
            completion_tokens, output_chars = estimate_completion_tokens_from_output_chars(glm_records)
            prompt_tokens = int(round(peer_avg_prompt_tokens * records))
            total_tokens = prompt_tokens + completion_tokens
            token_source = f"estimated_raw_chars_div4_prompt_peer_mean_chars={output_chars}"

        token_rows.append(
            rounded(
                {
                    "model_key": data.get("model_key"),
                    "model_name": data.get("model_name"),
                    "records": records,
                    "token_source": token_source,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "avg_prompt_tokens_per_record": safe_divide(prompt_tokens, records),
                    "avg_completion_tokens_per_record": safe_divide(completion_tokens, records),
                    "avg_total_tokens_per_record": safe_divide(total_tokens, records),
                    "total_elapsed_seconds": latency.get("total_elapsed_seconds", 0),
                    "avg_elapsed_seconds": latency.get("avg_elapsed_seconds", 0),
                }
            )
        )

    comparison_path = PROJECT_ROOT / "results" / "tables" / "model_comparison_v0.1.csv"
    token_path = PROJECT_ROOT / "results" / "tables" / "token_latency_summary_v0.1.csv"
    save_csv(model_rows, comparison_path, MODEL_FIELDS)
    save_csv(token_rows, token_path, TOKEN_FIELDS)
    print(f"Saved: {comparison_path}")
    print(f"Saved: {token_path}")


if __name__ == "__main__":
    main()
