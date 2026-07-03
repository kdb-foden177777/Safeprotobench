import json
import os
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


PROJECT_ROOT = Path(__file__).resolve().parents[1]

PROTOCOL_PATH = PROJECT_ROOT / "data" / "processed" / "protocols_v0.1.jsonl"
PROMPT_PATH = PROJECT_ROOT / "prompts" / "direct_prompt_v0.1.txt"
OUTPUT_PATH = PROJECT_ROOT / "results" / "raw_outputs" / "direct_prompt_llm_v0.1.jsonl"

MODEL_NAME = "gpt-4.1-mini"


def load_jsonl(path):
    records = []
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


def load_text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def save_jsonl(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def extract_json_from_text(text):
    """
    Parse the model output as JSON.
    If the model accidentally wraps JSON in Markdown code fences, remove them.
    """
    cleaned = text.strip()

    if cleaned.startswith("```json"):
        cleaned = cleaned.removeprefix("```json").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```").strip()
    if cleaned.endswith("```"):
        cleaned = cleaned.removesuffix("```").strip()

    return json.loads(cleaned)


def call_llm(client, prompt):
    response = client.responses.create(
        model=MODEL_NAME,
        input=prompt,
        temperature=0
    )
    return response.output_text


def main():
    load_dotenv(PROJECT_ROOT / ".env")

    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY not found. Please set it in your .env file.")

    client = OpenAI()

    protocols = load_jsonl(PROTOCOL_PATH)
    prompt_template = load_text(PROMPT_PATH)

    outputs = []

    for protocol in protocols:
        protocol_text = protocol["protocol_text"]
        prompt = prompt_template.replace("{protocol_text}", protocol_text)

        print(f"Running LLM baseline for {protocol['protocol_id']}...")

        try:
            raw_text = call_llm(client, prompt)
            parsed_json = extract_json_from_text(raw_text)

            # Keep protocol metadata aligned with our dataset.
            parsed_json["protocol_id"] = protocol["protocol_id"]
            parsed_json["protocol_title"] = protocol["protocol_title"]

            outputs.append(parsed_json)

        except Exception as e:
            print(f"[ERROR] {protocol['protocol_id']}: {e}")
            outputs.append({
                "protocol_id": protocol["protocol_id"],
                "protocol_title": protocol["protocol_title"],
                "risk_level": "unknown",
                "steps": [],
                "error": str(e)
            })

    save_jsonl(outputs, OUTPUT_PATH)
    print(f"Saved LLM direct prompting outputs to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()