"""
Ultra-fast Qwen baseline for SafeProtoBench.

This script calls Alibaba Cloud DashScope's OpenAI-compatible chat completions API:
- Qwen only predicts ultra-compact per-step labels: step_type and action_type.
- The script reconstructs equipment, risk, safety, dependency, and APAG-like structure locally.

Input:
    data/frozen/safeprotobench_real_apag_400_v0.1/real_apag_gold_v0.1.jsonl

Output:
    results/model_outputs/qwen_direct_apag_outputs_v0.1.jsonl
    results/model_outputs/qwen_direct_apag_errors_v0.1.jsonl

Required environment:
    ALI_API_KEY=your_api_key
or:
    DASHSCOPE_API_KEY=your_api_key
or:
    QWEN_API_KEY=your_api_key

Optional environment:
    QWEN_API_URL=https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions
    QWEN_MODEL=qwen3.7-plus

Examples:
    python src/baseline_direct_qwen.py --limit 1 --overwrite
    python src/baseline_direct_qwen.py --model qwen3.7-plus --max-tokens 400
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_FROZEN_DIR = PROJECT_ROOT / "data" / "frozen" / "safeprotobench_real_apag_400_v0.1"
DEFAULT_GOLD_PATH = DEFAULT_FROZEN_DIR / "real_apag_gold_v0.1.jsonl"
DEFAULT_ACTION_VOCAB_PATH = DEFAULT_FROZEN_DIR / "vocab" / "action_vocab_v0.1.json"
DEFAULT_EQUIPMENT_VOCAB_PATH = DEFAULT_FROZEN_DIR / "vocab" / "equipment_vocab_v0.1.json"
DEFAULT_RISK_TAXONOMY_PATH = DEFAULT_FROZEN_DIR / "vocab" / "risk_taxonomy_v0.1.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "results" / "model_outputs" / "qwen_direct_apag_outputs_v0.1.jsonl"
DEFAULT_ERROR_PATH = PROJECT_ROOT / "results" / "model_outputs" / "qwen_direct_apag_errors_v0.1.jsonl"
DEFAULT_QWEN_API_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"

DEFAULT_STEP_TYPES = [
    "preparation",
    "setup",
    "observation",
    "measurement",
    "data_recording",
    "data_processing",
    "decision",
    "quality_check",
    "cleanup",
    "other",
]


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL in {path} at line {line_no}: {exc}") from exc
    return records


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def load_done_ids(output_path: Path) -> set[str]:
    done: set[str] = set()
    if not output_path.exists():
        return done

    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            protocol_id = record.get("gold_protocol_id") or record.get("protocol_id")
            if protocol_id:
                done.add(str(protocol_id))
    return done


def extract_source_steps(
    gold_record: Dict[str, Any],
    max_steps: int = 30,
    max_step_chars: int = 180,
) -> List[Dict[str, Any]]:
    source_steps: List[Dict[str, Any]] = []
    for step in gold_record.get("steps", [])[:max_steps]:
        text = step.get("source_text") or step.get("normalized_instruction") or ""
        text = " ".join(str(text).split())
        if not text:
            continue
        if len(text) > max_step_chars:
            text = text[:max_step_chars].rstrip() + " ..."
        source_steps.append({
            "step_index": step.get("step_index"),
            "source_text": text,
        })
    return source_steps


def build_system_prompt(action_vocab: List[str]) -> str:
    return f"""
You are a fast protocol step classifier.
Return JSON only. No Markdown. No explanations.

For each input step, predict ONLY:
- step_index
- step_type
- action_type

Return exactly this JSON shape:
{{
  "steps": [
    {{"step_index": 1, "step_type": "measurement", "action_type": "measure"}}
  ]
}}

Allowed step_type values:
{json.dumps(DEFAULT_STEP_TYPES, ensure_ascii=False)}

Allowed action_type values:
{json.dumps(action_vocab, ensure_ascii=False)}

Rules:
- Do not rewrite the source text.
- Do not output equipment.
- Do not output risk fields.
- Do not add extra steps.
- Use the same step_index values as input.
- Use "other" only if no better action_type applies.
""".strip()


def build_user_prompt(gold_record: Dict[str, Any]) -> str:
    source_steps = extract_source_steps(
        gold_record,
        max_steps=30,
        max_step_chars=180,
    )
    source_protocol = {
        "protocol_title": gold_record.get("protocol_title"),
        "domain": gold_record.get("domain"),
        "steps": source_steps,
    }
    return "Classify these protocol steps. Return compact JSON only:\n" + json.dumps(
        source_protocol,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def extract_json_object(text: str) -> Dict[str, Any]:
    text = str(text).strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model response.")
    return json.loads(text[start:end + 1])


def call_qwen(
    api_key: str,
    api_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
    retries: int,
    sleep_seconds: float,
) -> Tuple[Dict[str, Any], str, float, Dict[str, Any]]:
    last_error: Optional[Exception] = None
    current_max_tokens = max_tokens

    for attempt in range(1, retries + 1):
        try:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": temperature,
                "max_tokens": current_max_tokens,
                "response_format": {"type": "json_object"},
                "stream": False,
            }
            request = urllib.request.Request(
                api_url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                method="POST",
            )
            t0 = time.time()
            with urllib.request.urlopen(request, timeout=timeout) as response:
                response_text = response.read().decode("utf-8")
            elapsed = time.time() - t0
            response_json = json.loads(response_text)
            raw_text = response_json["choices"][0]["message"]["content"]
            usage = response_json.get("usage", {}) or {}
            usage["requested_max_tokens"] = current_max_tokens
            return extract_json_object(raw_text), raw_text, elapsed, usage

        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"HTTP {exc.code}: {error_body}")
            print(
                f"[WARN] Qwen HTTP error attempt {attempt}/{retries} with max_tokens={current_max_tokens}: {last_error}",
                flush=True,
            )
            if exc.code in {408, 409, 429, 500, 502, 503, 504} and attempt < retries:
                current_max_tokens = min(max(current_max_tokens * 2, 400), 1200)
                time.sleep(sleep_seconds * attempt)
                continue
            raise last_error

        except Exception as exc:
            last_error = exc
            print(
                f"[WARN] Qwen failed attempt {attempt}/{retries} with max_tokens={current_max_tokens}: {exc}",
                flush=True,
            )
            if attempt < retries:
                current_max_tokens = min(max(current_max_tokens * 2, 400), 1200)
                time.sleep(sleep_seconds * attempt)
                continue

    raise RuntimeError(f"Qwen failed after {retries} attempts: {last_error}")


def safe_choice(value: Any, allowed: List[str], default: str) -> str:
    if isinstance(value, str) and value in allowed:
        return value
    return default


def keyword_in_text(keyword: str, lower_text: str) -> bool:
    if re.search(r"[\s\-_/]", keyword):
        return keyword in lower_text
    return re.search(rf"\b{re.escape(keyword)}\b", lower_text) is not None


def infer_equipment_from_text(text: str, allowed: List[str]) -> List[str]:
    lower = text.lower()
    equipment: List[str] = []
    keyword_map = {
        "computer": ["computer", "pc", "laptop"],
        "software": ["software", "app", "application", "program", "toolbar", "settings", "preference"],
        "spreadsheet_software": ["excel", "spreadsheet", "csv"],
        "gps_device": ["gps", "gaia"],
        "camera": ["camera", "picture", "photo", "image", "photograph"],
        "mobile_device": ["phone", "mobile", "tablet"],
        "sensor": ["sensor"],
        "data_logger": ["logger", "hobo"],
        "temperature_logger": ["temperature logger"],
        "usb_device": ["usb"],
        "base_station": ["base station"],
        "field_notebook": ["notebook", "field notebook"],
        "data_sheet": ["data sheet", "datasheet"],
        "recording_form": ["form"],
        "measuring_tool": ["measure", "measurement", "estimate", "distance", "width"],
        "ruler": ["ruler"],
        "tape_measure": ["tape measure"],
        "lidar_scanner": ["lidar"],
        "drone": ["drone", "uav"],
        "microscope": ["microscope", "microscopy"],
        "timer": ["timer", "timestamp", "time stamp", "time-stamp", "military time"],
    }
    for vocab_item, keywords in keyword_map.items():
        if vocab_item not in allowed:
            continue
        if any(keyword_in_text(keyword, lower) for keyword in keywords):
            equipment.append(vocab_item)
    return equipment


def build_prediction_from_labels(
    gold_record: Dict[str, Any],
    label_obj: Dict[str, Any],
    model_name: str,
    action_vocab: List[str],
    equipment_vocab: List[str],
    risk_taxonomy: Dict[str, Any],
) -> Dict[str, Any]:
    source_steps = extract_source_steps(gold_record, max_steps=999, max_step_chars=10000)
    labels_by_index: Dict[int, Dict[str, Any]] = {}
    for item in label_obj.get("steps", []):
        if isinstance(item, dict) and isinstance(item.get("step_index"), int):
            labels_by_index[item["step_index"]] = item
    predicted_steps: List[Dict[str, Any]] = []
    for i, source in enumerate(source_steps, start=1):
        source_index = source.get("step_index") or i
        label = labels_by_index.get(source_index, {})
        step_type = safe_choice(label.get("step_type"), DEFAULT_STEP_TYPES, "other")
        action_type = safe_choice(label.get("action_type"), action_vocab, "other")
        predicted_steps.append({
            "step_id": f"S{i}",
            "step_index": i,
            "source_text": source["source_text"],
            "normalized_instruction": source["source_text"],
            "step_type": step_type,
            "action_type": action_type,
            "inputs": [],
            "outputs": [],
            "equipment": infer_equipment_from_text(source["source_text"], equipment_vocab),
            "parameters": [],
            "depends_on": [] if i == 1 else [f"S{i - 1}"],
            "preconditions": [],
            "postconditions": [],
            "risk_level": "low",
            "safety_gate": "none",
            "safety_reason": "",
            "uncertainty": False,
            "uncertainty_reason": "",
        })
    return {
        "schema_version": "apag_schema_v0.1",
        "protocol_id": gold_record.get("protocol_id"),
        "protocol_title": gold_record.get("protocol_title"),
        "domain": gold_record.get("domain", "unknown"),
        "risk_level": "low",
        "source": gold_record.get("source", {}),
        "annotation": {
            "annotation_status": "model_prediction",
            "annotator_type": "llm",
            "annotator_id": model_name,
            "annotation_date": datetime.now().date().isoformat(),
            "is_gold": False,
            "review_notes": "Ultra-fast Qwen step-classification baseline; equipment, risk, safety, and APAG structure reconstructed locally.",
        },
        "graph_summary": {
            "step_count": len(predicted_steps),
            "has_branching": False,
            "has_parallel_steps": False,
            "summary": f"Ultra-fast Qwen APAG prediction for {gold_record.get('protocol_title', '')}.",
        },
        "steps": predicted_steps,
    }


def iter_records(records: List[Dict[str, Any]], limit: int, done_ids: set[str]) -> Iterable[Dict[str, Any]]:
    count = 0
    for record in records:
        protocol_id = str(record.get("protocol_id"))
        if protocol_id in done_ids:
            continue
        yield record
        count += 1
        if limit and count >= limit:
            break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ultra-fast Qwen step-classification baseline.")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD_PATH)
    parser.add_argument("--action-vocab", type=Path, default=DEFAULT_ACTION_VOCAB_PATH)
    parser.add_argument("--equipment-vocab", type=Path, default=DEFAULT_EQUIPMENT_VOCAB_PATH)
    parser.add_argument("--risk-taxonomy", type=Path, default=DEFAULT_RISK_TAXONOMY_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--errors", type=Path, default=DEFAULT_ERROR_PATH)
    parser.add_argument("--api-url", default=os.getenv("QWEN_API_URL", DEFAULT_QWEN_API_URL))
    parser.add_argument("--model", default=os.getenv("QWEN_MODEL", "qwen3.7-plus"))
    parser.add_argument("--temperature", type=float, default=float(os.getenv("QWEN_TEMPERATURE", "0")))
    parser.add_argument("--max-tokens", type=int, default=int(os.getenv("QWEN_MAX_TOKENS", "400")))
    parser.add_argument("--limit", type=int, default=int(os.getenv("QWEN_LIMIT", "0")), help="0 means no limit.")
    parser.add_argument("--retries", type=int, default=int(os.getenv("QWEN_RETRIES", "3")))
    parser.add_argument("--timeout", type=int, default=int(os.getenv("QWEN_TIMEOUT", "120")))
    parser.add_argument("--sleep", type=float, default=float(os.getenv("QWEN_RETRY_SLEEP", "1")))
    parser.add_argument("--sleep-between-calls", type=float, default=float(os.getenv("QWEN_SLEEP_BETWEEN_CALLS", "0.8")))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    api_key = os.getenv("ALI_API_KEY") or os.getenv("DASHSCOPE_API_KEY") or os.getenv("QWEN_API_KEY")
    if not api_key:
        raise SystemExit("Missing ALI_API_KEY, DASHSCOPE_API_KEY, or QWEN_API_KEY. Add one to .env or export it in the shell.")
    for path in [args.gold, args.action_vocab, args.equipment_vocab, args.risk_taxonomy]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")
    if args.overwrite:
        args.output.unlink(missing_ok=True)
        args.errors.unlink(missing_ok=True)
    gold_records = read_jsonl(args.gold)
    action_vocab = read_json(args.action_vocab)
    equipment_vocab = read_json(args.equipment_vocab)
    risk_taxonomy = read_json(args.risk_taxonomy)
    if not isinstance(action_vocab, list):
        raise ValueError("action vocab must be a JSON list")
    if not isinstance(equipment_vocab, list):
        raise ValueError("equipment vocab must be a JSON list")
    if not isinstance(risk_taxonomy, dict):
        raise ValueError("risk taxonomy must be a JSON object")
    done_ids = load_done_ids(args.output)
    system_prompt = build_system_prompt(action_vocab)
    print("=" * 80)
    print("SafeProtoBench ULTRA-FAST direct Qwen step-classification baseline")
    print(f"Model: {args.model}")
    print(f"API URL: {args.api_url}")
    print(f"Gold records: {len(gold_records)}")
    print(f"Already completed: {len(done_ids)}")
    print(f"Output: {args.output}")
    print(f"Errors: {args.errors}")
    print(f"Max tokens: {args.max_tokens}")
    print(f"Sleep between calls: {args.sleep_between_calls}s")
    print(f"Limit: {args.limit if args.limit else 'none'}")
    print("=" * 80)
    processed = 0
    failed = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    for record in iter_records(gold_records, args.limit, done_ids):
        protocol_id = str(record.get("protocol_id"))
        title = record.get("protocol_title", "")
        print(f"[{processed + failed + 1}] protocol_id={protocol_id} title={title[:80]}", flush=True)
        try:
            label_obj, raw_text, elapsed, usage = call_qwen(
                api_key=api_key,
                api_url=args.api_url,
                model=args.model,
                system_prompt=system_prompt,
                user_prompt=build_user_prompt(record),
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                retries=args.retries,
                sleep_seconds=args.sleep,
            )
            prediction = build_prediction_from_labels(
                gold_record=record,
                label_obj=label_obj,
                model_name=args.model,
                action_vocab=action_vocab,
                equipment_vocab=equipment_vocab,
                risk_taxonomy=risk_taxonomy,
            )
            append_jsonl(args.output, {
                "gold_protocol_id": protocol_id,
                "protocol_id": protocol_id,
                "protocol_title": title,
                "model": args.model,
                "baseline_name": "ultrafast_direct_qwen_step_classifier",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "elapsed_seconds": round(elapsed, 3),
                "usage": usage,
                "parse_success": True,
                "prediction": prediction,
                "compact_label_response": label_obj,
                "raw_response": raw_text,
            })
            total_prompt_tokens += usage.get("prompt_tokens", 0) or 0
            total_completion_tokens += usage.get("completion_tokens", 0) or 0
            total_tokens += usage.get("total_tokens", 0) or 0
            processed += 1
            print(f"  OK in {elapsed:.1f}s usage={usage} -> {processed} success, {failed} failed", flush=True)
        except Exception as exc:
            append_jsonl(args.errors, {
                "gold_protocol_id": protocol_id,
                "protocol_title": title,
                "model": args.model,
                "baseline_name": "ultrafast_direct_qwen_step_classifier",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "parse_success": False,
                "error": repr(exc),
            })
            failed += 1
            print(f"  ERROR -> {exc}", flush=True)
        if args.sleep_between_calls > 0:
            time.sleep(args.sleep_between_calls)
    print("=" * 80)
    print(f"Finished. New successes: {processed}; new failures: {failed}")
    print(f"Token usage in this run: prompt={total_prompt_tokens}, completion={total_completion_tokens}, total={total_tokens}")
    print(f"Output path: {args.output}")
    print(f"Error path: {args.errors}")
    print("=" * 80)


if __name__ == "__main__":
    main()