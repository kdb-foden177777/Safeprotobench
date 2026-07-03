import csv
import json
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VERSION = "v0.1"

GOLD_CANDIDATES = [
    PROJECT_ROOT / "data" / "frozen" / "safeprotobench_real_apag_400_v0.1" / "real_apag_gold_v0.1.jsonl",
    PROJECT_ROOT / "data" / "annotations" / "real_apag_gold_v0.1.jsonl",
]

VOCAB_CANDIDATES = {
    "action": [
        PROJECT_ROOT / "data" / "frozen" / "safeprotobench_real_apag_400_v0.1" / "vocab" / "action_vocab_v0.1.json",
        PROJECT_ROOT / "vocab" / "action_vocab_v0.1.json",
    ],
    "equipment": [
        PROJECT_ROOT / "data" / "frozen" / "safeprotobench_real_apag_400_v0.1" / "vocab" / "equipment_vocab_v0.1.json",
        PROJECT_ROOT / "vocab" / "equipment_vocab_v0.1.json",
    ],
    "risk": [
        PROJECT_ROOT / "data" / "frozen" / "safeprotobench_real_apag_400_v0.1" / "vocab" / "risk_taxonomy_v0.1.json",
        PROJECT_ROOT / "vocab" / "risk_taxonomy_v0.1.json",
    ],
}

MODEL_OUTPUTS = {
    "glm": PROJECT_ROOT / "results" / "model_outputs" / "glm_direct_apag_outputs_v0.1.jsonl",
    "gemini": PROJECT_ROOT / "results" / "model_outputs" / "gemini_direct_apag_outputs_v0.1.jsonl",
    "deepseek": PROJECT_ROOT / "results" / "model_outputs" / "deepseek_direct_apag_outputs_v0.1.jsonl",
    "kimi": PROJECT_ROOT / "results" / "model_outputs" / "kimi_direct_apag_outputs_v0.1.jsonl",
    "qwen": PROJECT_ROOT / "results" / "model_outputs" / "qwen_direct_apag_outputs_v0.1.jsonl",
}

MODEL_DISPLAY_NAMES = {
    "glm": "GLM-4-Flash",
    "gemini": "Gemini 3.1 Lite",
    "deepseek": "DeepSeek V4 Flash",
    "kimi": "Moonshot 1.6",
    "qwen": "Qwen 3.7 Plus",
}

MODEL_ERROR_PATHS = {
    key: path.with_name(path.name.replace("_outputs_", "_errors_"))
    for key, path in MODEL_OUTPUTS.items()
}


def ensure_output_dirs():
    for relative in ["results/eval", "results/tables", "results/figures", "reports", "scripts"]:
        (PROJECT_ROOT / relative).mkdir(parents=True, exist_ok=True)


def first_existing(paths):
    for path in paths:
        if path.exists():
            return path
    raise FileNotFoundError("No candidate file exists: " + ", ".join(str(p) for p in paths))


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_jsonl(path, missing_ok=False):
    records = []
    if not path.exists():
        if missing_ok:
            return records
        raise FileNotFoundError(path)
    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                records.append({"_json_error": str(exc), "_line_number": line_number})
    return records


def save_jsonl(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_csv(rows, path, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def load_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_gold_records():
    return load_jsonl(first_existing(GOLD_CANDIDATES))


def load_vocab_sets():
    action_vocab = set(load_json(first_existing(VOCAB_CANDIDATES["action"])))
    equipment_vocab = set(load_json(first_existing(VOCAB_CANDIDATES["equipment"])))
    risk_taxonomy = load_json(first_existing(VOCAB_CANDIDATES["risk"]))
    return {
        "action": action_vocab,
        "equipment": equipment_vocab,
        "risk_level": set(risk_taxonomy.get("risk_level", [])),
        "safety_gate": set(risk_taxonomy.get("safety_gate", [])),
    }


def protocol_id(record):
    if not isinstance(record, dict):
        return ""
    return str(record.get("gold_protocol_id") or record.get("protocol_id") or "").strip()


def prediction_from(record):
    if not isinstance(record, dict):
        return None
    value = record.get("prediction")
    if isinstance(value, dict):
        return value
    if isinstance(record.get("steps"), list):
        return record
    return None


def index_by_protocol_id(records):
    indexed = {}
    duplicate_ids = []
    missing = 0
    for record in records:
        pid = protocol_id(record)
        if not pid:
            missing += 1
            continue
        if pid in indexed:
            duplicate_ids.append(pid)
        indexed[pid] = record
    return indexed, duplicate_ids, missing


def steps(record):
    if not isinstance(record, dict):
        return []
    value = record.get("steps")
    return value if isinstance(value, list) else []


def as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def norm(value):
    return str(value or "").strip().lower()


def jaccard(a, b):
    left = {norm(x) for x in as_list(a) if norm(x)}
    right = {norm(x) for x in as_list(b) if norm(x)}
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def avg(values):
    return safe_divide(sum(values), len(values))


def step_count_similarity(gold_count, pred_count):
    if gold_count == 0 and pred_count == 0:
        return 1.0
    if gold_count == 0:
        return 0.0
    return max(0.0, 1.0 - abs(pred_count - gold_count) / max(gold_count, 1))


def model_name_for(model_key, records):
    if model_key in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[model_key]
    names = Counter()
    for record in records:
        if isinstance(record, dict) and record.get("model"):
            names[str(record["model"])] += 1
    if names:
        return names.most_common(1)[0][0]
    return model_key


def token_latency_summary(records):
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    elapsed = 0.0
    for record in records:
        if not isinstance(record, dict):
            continue
        usage = record.get("usage")
        if isinstance(usage, dict):
            prompt_tokens += int(usage.get("prompt_tokens") or 0)
            completion_tokens += int(usage.get("completion_tokens") or 0)
            total_tokens += int(usage.get("total_tokens") or 0)
        elapsed += float(record.get("elapsed_seconds") or 0.0)
    count = len(records)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "avg_prompt_tokens_per_record": safe_divide(prompt_tokens, count),
        "avg_completion_tokens_per_record": safe_divide(completion_tokens, count),
        "avg_total_tokens_per_record": safe_divide(total_tokens, count),
        "total_elapsed_seconds": elapsed,
        "avg_elapsed_seconds": safe_divide(elapsed, count),
    }
