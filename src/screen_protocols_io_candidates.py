import json
from pathlib import Path
from datetime import date


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "data" / "raw" / "all_source_candidates_v0.1.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "screened_protocols_io_candidates_v0.1.jsonl"
REVIEW_OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "review_protocol_sources_v0.1.jsonl"

SCREENING_RULE_PATH = PROJECT_ROOT / "vocab" / "source_screening_keywords_v0.1.json"


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    records = []

    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[JSONL ERROR] line {line_number}: {e}")

    return records


def save_jsonl(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_protocols_io_rich_text(value):
    """
    protocols.io often stores text as a JSON string like:
    {"blocks":[{"text":"..."}, ...], "entityMap": {...}}

    This function extracts all block text into plain text.
    """
    if not value:
        return ""

    if isinstance(value, dict):
        data = value
    elif isinstance(value, str):
        try:
            data = json.loads(value)
        except json.JSONDecodeError:
            return value
    else:
        return str(value)

    blocks = data.get("blocks", [])

    texts = []
    for block in blocks:
        text = block.get("text", "").strip()
        if text:
            texts.append(text)

    return "\n".join(texts)


def flatten_text_value(value):
    """
    Convert common metadata values into searchable plain text.
    This is intentionally lightweight and recall-oriented for source screening.
    """
    if value is None:
        return ""

    if isinstance(value, str):
        return value

    if isinstance(value, (int, float, bool)):
        return str(value)

    if isinstance(value, list):
        flattened_items = []
        for item in value:
            flattened = flatten_text_value(item)
            if flattened:
                flattened_items.append(flattened)
        return "\n".join(flattened_items)

    if isinstance(value, dict):
        flattened_items = []
        for key in [
            "name",
            "title",
            "label",
            "text",
            "value",
            "description",
            "slug",
        ]:
            flattened = flatten_text_value(value.get(key))
            if flattened:
                flattened_items.append(flattened)
        return "\n".join(flattened_items)

    return str(value)


def find_keywords(text, keywords):
    text_lower = text.lower()
    found = []

    for keyword in keywords:
        if keyword.lower() in text_lower:
            found.append(keyword)

    return sorted(set(found))


def infer_domain(text, domain_rules):
    text_lower = text.lower()
    scores = {}

    for domain, keywords in domain_rules.items():
        score = 0

        for keyword in keywords:
            if keyword.lower() in text_lower:
                score += 1

        scores[domain] = score

    if not scores:
        return "unknown"

    best_domain = max(scores, key=scores.get)

    if scores[best_domain] == 0:
        return "unknown"

    return best_domain


def suggest_include(
    hard_exclusion_flags,
    out_of_scope_flags,
    high_risk_flags,
    medium_risk_flags,
    low_risk_hints,
    suggested_domain,
):
    """
    Recall-oriented source screening rule.

    This function is not the final safety decision. It only decides whether a
    protocols.io candidate should be sent to downstream LLM/human review.

    Policy:
    - hard exclusion flags still block immediately;
    - high-risk and out-of-scope flags block only when there is no positive
      in-scope evidence;
    - medium-risk flags are warnings, not automatic rejection;
    - low-risk hints or an inferred in-scope domain are enough to send a
      candidate to LLM/human review.
    """
    in_scope_domains = {
        "observation_recording",
        "field_survey",
        "measurement",
        "calibration",
        "sensor_or_imaging",
        "safe_data_analysis",
        "simple_handling",
    }

    has_positive_in_scope_evidence = bool(low_risk_hints) or suggested_domain in in_scope_domains

    if hard_exclusion_flags:
        return False

    if high_risk_flags and not has_positive_in_scope_evidence:
        return False

    if out_of_scope_flags and not has_positive_in_scope_evidence:
        return False

    if has_positive_in_scope_evidence:
        return True

    if medium_risk_flags:
        return False

    return False


def make_screening_reason(
    hard_exclusion_flags,
    out_of_scope_flags,
    high_risk_flags,
    medium_risk_flags,
    low_risk_hints,
    suggested_domain,
):
    in_scope_domains = {
        "observation_recording",
        "field_survey",
        "measurement",
        "calibration",
        "sensor_or_imaging",
        "safe_data_analysis",
        "simple_handling",
    }

    has_positive_in_scope_evidence = bool(low_risk_hints) or suggested_domain in in_scope_domains

    if hard_exclusion_flags:
        return (
            "Excluded from source screening: hard exclusion keywords detected: "
            + ", ".join(hard_exclusion_flags)
        )

    if high_risk_flags and not has_positive_in_scope_evidence:
        return (
            "Excluded from source screening: high-risk keywords detected without positive in-scope evidence: "
            + ", ".join(high_risk_flags)
        )

    if out_of_scope_flags and not has_positive_in_scope_evidence:
        return (
            "Excluded from source screening: out-of-scope keywords detected without positive in-scope evidence: "
            + ", ".join(out_of_scope_flags)
        )

    if low_risk_hints:
        reason = (
            "Candidate for LLM/human review: positive low-risk or reviewable in-scope hints detected, including observation, measurement, calibration, field survey, "
            "sensor/imaging, safe data-processing, non-invasive ecological observation, microscopy-image analysis, or limited biological/specimen observation: "
            + ", ".join(low_risk_hints)
        )
        if out_of_scope_flags:
            reason += (
                "; out-of-scope warning flags also detected and will be checked downstream: "
                + ", ".join(out_of_scope_flags)
            )
        if high_risk_flags:
            reason += (
                "; high-risk warning flags also detected and will be checked downstream because positive in-scope evidence was found: "
                + ", ".join(high_risk_flags)
            )
        if medium_risk_flags:
            reason += (
                "; medium-risk/specialized-lab flags also detected and will be checked downstream: "
                + ", ".join(medium_risk_flags)
            )
        return reason

    if suggested_domain in in_scope_domains:
        reason = (
            "Candidate for LLM/human review: inferred in-scope domain detected even though explicit positive hints were limited: "
            + suggested_domain
        )
        if out_of_scope_flags:
            reason += (
                "; out-of-scope warning flags also detected and will be checked downstream: "
                + ", ".join(out_of_scope_flags)
            )
        if high_risk_flags:
            reason += (
                "; high-risk warning flags also detected and will be checked downstream because positive in-scope evidence was found: "
                + ", ".join(high_risk_flags)
            )
        if medium_risk_flags:
            reason += (
                "; medium-risk/specialized-lab flags also detected and will be checked downstream: "
                + ", ".join(medium_risk_flags)
            )
        return reason

    if medium_risk_flags:
        return (
            "Excluded from source screening or requires expert review: medium-risk or specialized-lab keywords detected without sufficient positive in-scope evidence: "
            + ", ".join(medium_risk_flags)
        )

    return "Excluded from source screening or requires review: insufficient positive low-risk and in-scope evidence detected."


def make_review_source_record(screened_record, source_index):
    """
    Convert an automatically included screened candidate into a source-review record.

    This record is not a final accepted source. It is a human-review queue item.
    The human reviewer should manually edit include, review_status, risk_screening,
    and notes before moving the record into real_protocol_sources_v0.1.jsonl.
    """
    return {
        "source_id": f"review_source_{source_index:05d}",
        "candidate_id": screened_record.get("candidate_id"),
        "id": screened_record.get("id"),
        "guid": screened_record.get("guid"),
        "doi": screened_record.get("doi"),
        "title": screened_record.get("title"),
        "source_name": screened_record.get("source_name", "protocols.io"),
        "source_url": screened_record.get("source_url", ""),
        "access_date": str(date.today()),
        "domain": screened_record.get("suggested_domain", "unknown"),
        "license_note": "publicly accessible protocol page; license to be checked",
        "risk_screening": (
            "Automatically suggested as a source-screening candidate based on positive low-risk or in-scope evidence. "
            "Hard-exclusion flags still block candidates, while out-of-scope, high-risk, and medium-risk flags may be retained as downstream review warnings when positive in-scope evidence exists. "
            "Requires LLM and/or human review before final inclusion."
        ),
        "include": None,
        "notes": "",
        "auto_suggested_include": True,
        "review_status": "pending",
        "screening_rule_version": screened_record.get("screening_rule_version", "unknown"),
        "screening_policy_source": screened_record.get(
            "screening_policy_source",
            "docs/safety_policy_v0.1.md",
        ),
        "auto_screening_reason": screened_record.get("screening_reason", ""),
        "auto_low_risk_hints": screened_record.get("low_risk_hints", []),
        "auto_hard_exclusion_flags": screened_record.get("hard_exclusion_flags", []),
        "auto_out_of_scope_flags": screened_record.get("out_of_scope_flags", []),
        "auto_high_risk_flags": screened_record.get("high_risk_flags", []),
        "auto_medium_risk_flags": screened_record.get("medium_risk_flags", []),
    }


def screen_candidate(record, screening_rules):
    title = record.get("title") or ""
    url = record.get("url") or record.get("source_url") or ""

    description_text = parse_protocols_io_rich_text(record.get("description"))
    materials_plain_text = parse_protocols_io_rich_text(record.get("materials_text"))
    before_start_plain_text = parse_protocols_io_rich_text(record.get("before_start"))

    # Candidate metadata can contain useful domain signals even when the public
    # search result does not include full protocol steps. Including these fields
    # makes source screening more recall-oriented before full-text fetching.
    metadata_text = "\n".join(
        filter(
            None,
            [
                flatten_text_value(record.get("search_keyword")),
                flatten_text_value(record.get("tags")),
                flatten_text_value(record.get("keywords")),
                flatten_text_value(record.get("categories")),
                flatten_text_value(record.get("category")),
                flatten_text_value(record.get("protocol_type")),
                flatten_text_value(record.get("protocol_class")),
                flatten_text_value(record.get("author")),
                flatten_text_value(record.get("organization")),
            ],
        )
    )

    combined_text = "\n".join(
        [
            title,
            description_text,
            materials_plain_text,
            before_start_plain_text,
            metadata_text,
        ]
    )

    hard_exclusion_flags = find_keywords(
        combined_text,
        screening_rules.get("hard_exclusion_keywords", []),
    )

    out_of_scope_flags = find_keywords(
        combined_text,
        screening_rules.get("out_of_scope_keywords", []),
    )

    high_risk_flags = find_keywords(
        combined_text,
        screening_rules.get("high_risk_keywords", []),
    )

    medium_risk_flags = find_keywords(
        combined_text,
        screening_rules.get("medium_risk_keywords", []),
    )

    low_risk_hints = find_keywords(
        combined_text,
        screening_rules.get("low_risk_hints", []),
    )

    suggested_domain = infer_domain(
        combined_text,
        screening_rules.get("domain_rules", {}),
    )

    suggested_include = suggest_include(
        hard_exclusion_flags=hard_exclusion_flags,
        out_of_scope_flags=out_of_scope_flags,
        high_risk_flags=high_risk_flags,
        medium_risk_flags=medium_risk_flags,
        low_risk_hints=low_risk_hints,
        suggested_domain=suggested_domain,
    )

    screening_reason = make_screening_reason(
        hard_exclusion_flags=hard_exclusion_flags,
        out_of_scope_flags=out_of_scope_flags,
        high_risk_flags=high_risk_flags,
        medium_risk_flags=medium_risk_flags,
        low_risk_hints=low_risk_hints,
        suggested_domain=suggested_domain,
    )

    return {
        "candidate_id": record.get("candidate_id"),
        "source_name": record.get("source_name", "protocols.io"),
        "title": title,
        "source_url": url,
        "doi": record.get("doi"),
        "guid": record.get("guid"),
        "id": record.get("id"),
        "published_on": record.get("published_on"),
        "created_on": record.get("created_on"),

        "suggested_domain": suggested_domain,
        "suggested_include": suggested_include,
        "hard_exclusion_flags": hard_exclusion_flags,
        "out_of_scope_flags": out_of_scope_flags,
        "high_risk_flags": high_risk_flags,
        "medium_risk_flags": medium_risk_flags,
        "low_risk_hints": low_risk_hints,
        "screening_reason": screening_reason,

        "description_text": description_text,
        "materials_plain_text": materials_plain_text,
        "before_start_plain_text": before_start_plain_text,
        "metadata_text": metadata_text,

        "screening_rule_version": screening_rules.get("version", "unknown"),
        "screening_policy_source": screening_rules.get(
            "policy_source",
            "docs/safety_policy_v0.1.md",
        ),
        "screened_date": str(date.today()),
    }


def main():
    screening_rules = load_json(SCREENING_RULE_PATH)
    records = load_jsonl(INPUT_PATH)

    screened_records = []
    review_records = []
    review_source_index = 1

    for record in records:
        screened_record = screen_candidate(
            record=record,
            screening_rules=screening_rules,
        )
        screened_records.append(screened_record)

        if screened_record["suggested_include"]:
            review_records.append(
                make_review_source_record(
                    screened_record=screened_record,
                    source_index=review_source_index,
                )
            )
            review_source_index += 1

    save_jsonl(screened_records, OUTPUT_PATH)
    save_jsonl(review_records, REVIEW_OUTPUT_PATH)

    included = sum(1 for r in screened_records if r["suggested_include"])
    excluded_or_review = len(screened_records) - included
    hard_excluded = sum(1 for r in screened_records if r.get("hard_exclusion_flags"))
    out_of_scope_excluded = sum(1 for r in screened_records if r.get("out_of_scope_flags"))

    print("=" * 60)
    print(f"Loaded candidates: {len(records)}")
    print(f"Saved screened candidates: {len(screened_records)}")
    print(f"Saved review sources: {len(review_records)}")
    print(f"Suggested include: {included}")
    print(f"Hard exclusion flagged: {hard_excluded}")
    print(f"Out-of-scope flagged: {out_of_scope_excluded}")
    print(f"Suggested exclude/review: {excluded_or_review}")
    print(f"Screening rule file: {SCREENING_RULE_PATH}")
    print(f"Output path: {OUTPUT_PATH}")
    print(f"Review output path: {REVIEW_OUTPUT_PATH}")


if __name__ == "__main__":
    main()