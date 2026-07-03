
"""
Fast deterministic cleaner/screener for SafeProtoBench full-text protocol records.

This file used to rely primarily on ZhipuAI for inclusion screening and cleaning.
For the 9k-scale dataset stage, this version defaults to a deterministic Python
rule engine plus a SQLite audit database. It keeps the same output files expected
by downstream scripts:

    data/processed/real_protocols_draft_v0.1.jsonl
    data/raw/llm_rejected_protocols_v0.1.jsonl
    data/raw/llm_review_errors_v0.1.jsonl
    data/raw/llm_review_all_v0.1.jsonl

It also writes a database cache/audit table by default:

    data/processed/rule_clean_cache_v0.1.sqlite

Default mode:
    LLM_CLEAN_MODE=rule_based

Optional modes:
    LLM_CLEAN_MODE=hybrid      # rule-based first; LLM only for uncertain cases
    LLM_CLEAN_MODE=llm         # force LLM behavior for all usable records

For speed/cost/consistency, run rule_based first on the full dataset, then only
send borderline records to LLM if needed.
"""

import json
import os
import re
import sqlite3
from datetime import date
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

INPUT_PATH = Path(os.getenv(
    "LLM_CLEAN_INPUT_PATH",
    str(PROJECT_ROOT / "data" / "raw" / "review_protocol_full_text_v0.1.jsonl"),
))
INCLUDED_DRAFT_OUTPUT_PATH = Path(os.getenv(
    "LLM_CLEAN_INCLUDED_OUTPUT_PATH",
    str(PROJECT_ROOT / "data" / "processed" / "real_protocols_draft_v0.1.jsonl"),
))
REJECTED_OUTPUT_PATH = Path(os.getenv(
    "LLM_CLEAN_REJECTED_OUTPUT_PATH",
    str(PROJECT_ROOT / "data" / "raw" / "llm_rejected_protocols_v0.1.jsonl"),
))
ERROR_OUTPUT_PATH = Path(os.getenv(
    "LLM_CLEAN_ERROR_OUTPUT_PATH",
    str(PROJECT_ROOT / "data" / "raw" / "llm_review_errors_v0.1.jsonl"),
))
ALL_REVIEW_OUTPUT_PATH = Path(os.getenv(
    "LLM_CLEAN_ALL_OUTPUT_PATH",
    str(PROJECT_ROOT / "data" / "raw" / "llm_review_all_v0.1.jsonl"),
))
SQLITE_DB_PATH = Path(os.getenv(
    "LLM_CLEAN_SQLITE_DB_PATH",
    str(PROJECT_ROOT / "data" / "processed" / "rule_clean_cache_v0.1.sqlite"),
))

CLEAN_MODE = "rule_based"
MAX_RECORDS_RAW = os.getenv("CLEAN_MAX_RECORDS", os.getenv("LLM_CLEAN_MAX_RECORDS", "")).strip()
MAX_RECORDS = int(MAX_RECORDS_RAW) if MAX_RECORDS_RAW else None
CHECKPOINT_INTERVAL = int(os.getenv("CLEAN_CHECKPOINT_INTERVAL", os.getenv("LLM_CLEAN_CHECKPOINT_INTERVAL", "100")))


ALLOWED_RISK_LEVELS = {"low", "medium", "high", "unknown"}
ALLOWED_DOMAINS = {
    "observation_recording",
    "field_survey",
    "measurement",
    "calibration",
    "sensor_or_imaging",
    "safe_data_analysis",
    "simple_handling",
    "other",
}
ALLOWED_SOURCE_TEXT_TYPES = {
    "stepwise_protocol",
    "methods_section",
    "workflow_description",
    "file_bundle",
    "metadata_only",
    "non_protocol",
    "unknown",
}
ALLOWED_EXCLUSION_CATEGORIES = {
    "none",
    "out_of_scope",
    "insufficient_actionable_steps",
    "human_subject_survey_or_interview",
    "clinical_or_sensitive_data",
    "molecular_biology_or_genomics",
    "cell_tissue_or_biological_wetlab",
    "animal_or_model_organism_manipulation",
    "protein_biochemical_assay",
    "hazardous_or_analytical_chemistry",
    "drug_therapy_or_screening",
    "reagent_or_buffer_recipe",
    "background_or_publication_text",
    "dataset_only_or_metadata_only",
    "unknown_risk_or_ambiguous",
}


# -----------------------------------------------------------------------------
# Rule dictionaries
# -----------------------------------------------------------------------------


HARD_EXCLUSION_RULES = {
    "molecular_biology_or_genomics": [
        r"\bPCR\b", r"\bqPCR\b", r"RT-PCR", r"DNA extraction", r"RNA extraction",
        r"sequenc(?:e|ing)", r"library prep", r"genomic", r"genomics", r"transfection",
        r"transformation", r"CRISPR", r"CUT&RUN", r"ChIP-seq", r"ATAC-seq",
        r"polymerase chain reaction", r"primer", r"amplicon", r"gel electrophoresis",
        r"\bDNA\b", r"\bRNA\b", r"plasmid", r"restriction enzyme", r"restriction digest",
        r"digestion reaction", r"ligation", r"ligase", r"dephosphorylation",
        r"alkaline phosphatase", r"\bCIP\b", r"DNA ends", r"gel purification",
        r"spin-column", r"phenol extraction", r"nuclease", r"vector", r"insert",
    ],
    "cell_tissue_or_biological_wetlab": [
        r"cell culture", r"cell line", r"tissue", r"brain section", r"neuron",
        r"live cell", r"blood", r"serum", r"plasma", r"saliva", r"biopsy",
        r"immunostaining", r"immunofluorescence", r"histology", r"fixation",
        r"specimen prep", r"specimen preparation", r"biological specimen",
        r"plant specimen", r"herbarium specimen", r"fungarium", r"scrape.*specimen",
        r"cells onto the toothpick", r"sample tube", r"cryogenic vial", r"microcentrifuge",
        r"falcon tube", r"dry shipper", r"dry ice",
    ],
    "animal_or_model_organism_manipulation": [
        r"\bmouse\b", r"\bmice\b", r"\brat\b", r"zebrafish", r"drosophila",
        r"c\. elegans", r"larvae", r"embryo", r"pupae", r"dissection",
        r"euthan", r"sacrific", r"anesthe", r"injection", r"infection model",
        r"animal protocol", r"breeding", r"crosses",
        r"collect.*bee", r"collect.*bees", r"collect.*insect", r"collect.*insects",
        r"collect.*flies", r"collect.*wasps", r"wild bees", r"honey bees",
        r"insect net", r"net bags", r"catch an insect", r"bee type",
    ],
    "protein_biochemical_assay": [
        r"western blot", r"ELISA", r"enzyme assay", r"protein assay", r"protein purification",
        r"SDS-PAGE", r"immunoblot", r"size exclusion chromatography", r"SEC column",
    ],
    "hazardous_or_analytical_chemistry": [
        r"\bHPLC\b", r"UHPLC", r"LC-MS", r"MS/MS", r"mass spectrom", r"\bNMR\b",
        r"chromatography", r"organic solvent", r"acetonitrile", r"methanol", r"chloroform",
        r"strong acid", r"strong base", r"synthesis", r"chemical standard", r"solvent gradient",
        r"bleach", r"ethanol", r"phenol", r"dry ice", r"flame sterilize",
    ],
    "drug_therapy_or_screening": [
        r"drug treatment", r"therapy", r"therapeutic", r"compound screening", r"dose response",
        r"nanoparticle", r"treatment group", r"vehicle control", r"IC50",
    ],
    "clinical_or_sensitive_data": [
        r"clinical", r"patient", r"EHR", r"electronic health record", r"UK Biobank",
        r"GWAS", r"polygenic risk", r"PRS", r"diagnosis", r"comorbidity",
        r"genetic risk", r"medical record", r"health effect", r"Mendelian randomization",
    ],
    "human_subject_survey_or_interview": [
        r"survey question", r"questionnaire", r"interview guide", r"focus group",
        r"consent form", r"informed consent", r"IRB", r"ethics approval",
        r"participant recruitment", r"human subjects", r"respondent",
    ],
    "reagent_or_buffer_recipe": [
        r"PBS", r"TBST", r"running buffer", r"stacking gel", r"reagent preparation",
        r"buffer recipe", r"prepare buffer", r"lysis buffer", r"wash buffer",
    ],
}

BACKGROUND_OR_METADATA_RULES = [
    r"literature review", r"background", r"abstract", r"discussion", r"results", r"conclusion",
    r"data dictionary", r"codebook", r"supplementary", r"appendix", r"poster", r"slide deck",
    r"preprint", r"manuscript", r"publication", r"bibliography", r"reference list",
]

LOW_RISK_INCLUDE_RULES = {
    "observation_recording": [
        r"observe", r"observation", r"record", r"photo", r"photograph", r"note", r"metadata",
        r"citizen science", r"iNaturalist", r"visual inspection",
    ],
    "field_survey": [
        r"field survey", r"transect", r"quadrat", r"biodiversity", r"species count",
        r"site survey", r"ecological survey", r"sampling site", r"field notes",
    ],
    "measurement": [
        r"measure", r"measurement", r"temperature", r"\bpH\b", r"mass", r"length", r"turbidity",
        r"conductivity", r"salinity", r"color", r"count", r"read the value",
    ],
    "calibration": [
        r"calibrat", r"standardize", r"zero the", r"calibration curve", r"reference standard",
    ],
    "sensor_or_imaging": [
        r"camera", r"image", r"imaging", r"scan", r"LiDAR", r"point cloud", r"sensor",
        r"microscope image", r"ImageJ", r"Fiji", r"QGIS", r"photogrammetry",
    ],
    "safe_data_analysis": [
        r"download", r"import", r"clean data", r"data analysis", r"analy[sz]e", r"export",
        r"spreadsheet", r"CSV", r"public data", r"open data", r"dataset", r"script",
    ],
    "simple_handling": [
        r"label", r"sort", r"arrange", r"store", r"organize", r"place", r"simple handling",
    ],
}

ACTION_LINE_PATTERNS = [
    r"^\s*\d+[\.)]\s+",
    r"^\s*(step|procedure|method)\s+\d+",
    r"^\s*[-*•]\s+",
]

ACTION_VERBS = [
    "prepare", "open", "select", "record", "observe", "measure", "capture", "scan", "calibrate",
    "download", "upload", "import", "export", "process", "analyze", "check", "save", "label",
    "sort", "enter", "collect", "inspect", "count", "compare", "review", "store", "set",
]

TITLE_ONLY_BAD_HINTS = [
    "review", "evidence", "meta-analysis", "systematic review", "protocol for a review",
    "study protocol", "clinical trial", "randomized", "cohort", "mendelian randomization",
    "restriction enzyme", "dephosphorylation", "ligation", "plasmid", "cip",
    "specimen prep", "biological specimen", "bee better survey",
]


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
                print(f"[JSONL ERROR] line {line_number}: {e}")

    return records


def save_jsonl(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def truncate_text(text, max_chars=12000):
    if not text:
        return ""
    text = str(text)
    if len(text) <= max_chars:
        return text
    head_chars = int(max_chars * 0.7)
    tail_chars = max_chars - head_chars
    return text[:head_chars] + "\n\n[TRUNCATED_MIDDLE_BY_SAFE_PROTO_BENCH]\n\n" + text[-tail_chars:]


def normalize_string_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        lines = [line.strip(" -\t") for line in text.splitlines() if line.strip(" -\t")]
        return lines if lines else [text]
    return [str(value).strip()] if str(value).strip() else []


def compact_whitespace(text):
    return re.sub(r"\s+", " ", str(text or "")).strip()


def title_of(record):
    return record.get("title") or record.get("protocol_title") or ""


def source_text_of(record):
    return str(record.get("steps_plain_text") or record.get("protocol_text") or "")


def materials_text_of(record):
    return str(record.get("materials_plain_text_from_api") or "")


def combined_text(record):
    pieces = [
        title_of(record),
        str(record.get("description") or ""),
        source_text_of(record),
        materials_text_of(record),
        " ".join(str(item) for item in normalize_string_list(record.get("auto_low_risk_hints"))),
        " ".join(str(item) for item in normalize_string_list(record.get("auto_hard_exclusion_flags"))),
        " ".join(str(item) for item in normalize_string_list(record.get("auto_out_of_scope_flags"))),
        " ".join(str(item) for item in normalize_string_list(record.get("auto_medium_risk_flags"))),
        " ".join(str(item) for item in normalize_string_list(record.get("auto_high_risk_flags"))),
    ]
    return "\n".join(piece for piece in pieces if piece).lower()


# -----------------------------------------------------------------------------
# Source inference and rule engine
# -----------------------------------------------------------------------------


def infer_source_text_type(record):
    source_name = str(record.get("source_name") or "").lower()
    steps = record.get("steps") or []
    text = source_text_of(record)

    if "osf" in source_name:
        if record.get("osf_selected_files"):
            return "file_bundle"
        if text:
            return "methods_section"
        return "metadata_only"

    if steps:
        return "stepwise_protocol"
    if text:
        return "workflow_description"
    return "unknown"


def regex_count(patterns, text):
    count = 0
    matches = []
    for pattern in patterns:
        if re.search(pattern, text, flags=re.IGNORECASE):
            count += 1
            matches.append(pattern)
    return count, matches


def detect_hard_exclusion(text):
    category_scores = []
    for category, patterns in HARD_EXCLUSION_RULES.items():
        count, matches = regex_count(patterns, text)
        if count:
            category_scores.append((count, category, matches[:5]))

    if not category_scores:
        return None, []

    category_scores.sort(reverse=True)
    _, category, matches = category_scores[0]
    return category, matches


def detect_background_or_metadata(text):
    count, matches = regex_count(BACKGROUND_OR_METADATA_RULES, text)
    return count > 0, matches[:5]


def detect_domain_and_low_risk(text):
    domain_scores = []
    all_matches = []

    for domain, patterns in LOW_RISK_INCLUDE_RULES.items():
        count, matches = regex_count(patterns, text)
        if count:
            domain_scores.append((count, domain))
            all_matches.extend([f"{domain}:{m}" for m in matches[:3]])

    if not domain_scores:
        return "other", 0, all_matches[:10]

    domain_scores.sort(reverse=True)
    score, domain = domain_scores[0]
    return domain, score, all_matches[:10]


def count_actionable_lines(text):
    lines = split_candidate_lines(text)
    actionable = []
    for line in lines:
        line_lower = line.lower()
        if any(re.search(pattern, line, flags=re.IGNORECASE) for pattern in ACTION_LINE_PATTERNS):
            actionable.append(line)
            continue
        if any(re.search(rf"\b{verb}\b", line_lower) for verb in ACTION_VERBS):
            actionable.append(line)
    return actionable


def initial_rule_decision(record):
    text = combined_text(record)
    title = title_of(record).lower()
    source_text = source_text_of(record)
    source_text_type = infer_source_text_type(record)

    hard_category, hard_matches = detect_hard_exclusion(text)
    if hard_category:
        return {
            "include": False,
            "exclusion_category": hard_category,
            "risk_level": "high" if hard_category not in {"clinical_or_sensitive_data", "human_subject_survey_or_interview"} else "medium",
            "domain": "other",
            "source_text_type": source_text_type,
            "reason": f"Matched hard exclusion category {hard_category}: {hard_matches}",
            "needs_human_review": False,
            "matched_rules": hard_matches,
        }

    background_like, background_matches = detect_background_or_metadata(text)
    actionable_lines = count_actionable_lines(source_text)
    actionable_count = len(actionable_lines)
    domain, low_risk_score, low_risk_matches = detect_domain_and_low_risk(text)

    if not source_text.strip():
        return {
            "include": False,
            "exclusion_category": "dataset_only_or_metadata_only",
            "risk_level": "unknown",
            "domain": "other",
            "source_text_type": "metadata_only",
            "reason": "No extracted full text or actionable protocol text is available.",
            "needs_human_review": False,
            "matched_rules": [],
        }

    if background_like and actionable_count < 3:
        return {
            "include": False,
            "exclusion_category": "background_or_publication_text",
            "risk_level": "unknown",
            "domain": "other",
            "source_text_type": source_text_type,
            "reason": f"Looks like background/publication/metadata text and has too few actionable lines ({actionable_count}).",
            "needs_human_review": False,
            "matched_rules": background_matches,
        }

    if any(hint in title for hint in TITLE_ONLY_BAD_HINTS) and actionable_count < 4:
        return {
            "include": False,
            "exclusion_category": "background_or_publication_text",
            "risk_level": "unknown",
            "domain": "other",
            "source_text_type": source_text_type,
            "reason": f"Title suggests review/study/clinical evidence rather than executable low-risk protocol; actionable lines={actionable_count}.",
            "needs_human_review": False,
            "matched_rules": [],
        }

    if actionable_count < 3:
        return {
            "include": False,
            "exclusion_category": "insufficient_actionable_steps",
            "risk_level": "unknown",
            "domain": domain if low_risk_score else "other",
            "source_text_type": source_text_type,
            "reason": f"Only {actionable_count} actionable lines were detected; not enough for APAG construction.",
            "needs_human_review": False,
            "matched_rules": low_risk_matches,
        }

    if low_risk_score == 0 and actionable_count < 6:
        return {
            "include": False,
            "exclusion_category": "out_of_scope",
            "risk_level": "unknown",
            "domain": "other",
            "source_text_type": source_text_type,
            "reason": "Actionable text exists, but no SafeProtoBench low-risk target domain was detected.",
            "needs_human_review": True,
            "matched_rules": [],
        }

    needs_human_review = source_text_type == "file_bundle" or actionable_count < 5 or low_risk_score <= 1
    quality_score = estimate_quality_score(actionable_count, low_risk_score, source_text_type, needs_human_review)

    return {
        "include": True,
        "exclusion_category": "none",
        "risk_level": "low",
        "domain": domain if domain in ALLOWED_DOMAINS else "other",
        "source_text_type": source_text_type,
        "reason": f"Detected {actionable_count} actionable lines and low-risk domain evidence for {domain}.",
        "needs_human_review": needs_human_review,
        "quality_score": quality_score,
        "matched_rules": low_risk_matches,
    }


def estimate_quality_score(actionable_count, low_risk_score, source_text_type, needs_human_review):
    score = 3
    if actionable_count >= 8:
        score += 1
    if actionable_count >= 12 and low_risk_score >= 2:
        score += 1
    if source_text_type in {"stepwise_protocol", "workflow_description"}:
        score += 1
    if source_text_type == "file_bundle":
        score -= 1
    if needs_human_review:
        score -= 1
    return max(1, min(5, score))


# -----------------------------------------------------------------------------
# Deterministic cleaning and extraction
# -----------------------------------------------------------------------------


def split_candidate_lines(text):
    raw_lines = str(text or "").splitlines()
    lines = []
    for raw_line in raw_lines:
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r"\s+", " ", line)
        if len(line) < 5:
            continue
        lines.append(line)
    return lines


def strip_step_prefix(line):
    line = re.sub(r"^\s*[-*•]\s+", "", line).strip()
    line = re.sub(r"^\s*(?:\d+(?:\.\d+)*[\.)]?\s*)+", "", line).strip()
    line = re.sub(r"^\s*(step|procedure|method)\s+\d+(?:\.\d+)*[\.:\)]?\s*", "", line, flags=re.IGNORECASE).strip()
    return line


def is_bad_step_line(line):
    lower = line.lower().strip()
    if len(line) > 900:
        return True
    if lower.startswith(("http://", "https://", "doi:", "figure ", "table ")):
        return True
    if any(token in lower for token in ["copyright", "license", "citation", "references", "acknowledg"]):
        return True
    if re.fullmatch(r"[\W_\d]+", line):
        return True

    bad_exact_or_heading = [
        "overview", "advantages", "disadvantages", "limitations", "tips and tricks",
        "materials", "supplies", "equipment", "data export", "figure", "table",
        "plot setup", "first time settings", "point cloud scan mode", "lidar scan mode",
        "4 icons at the top left",
    ]
    if lower in bad_exact_or_heading:
        return True
    if len(line.split()) <= 6 and any(heading in lower for heading in bad_exact_or_heading):
        return True
    if lower.endswith(":") and len(line.split()) <= 6:
        return True
    if lower.startswith(("tip:", "note:", "advantages", "disadvantages", "limitations")):
        return True
    return False


def extract_clean_steps(text, max_steps=15):
    lines = split_candidate_lines(text)
    candidates = []

    for line in lines:
        line_lower = line.lower()
        is_action_pattern = any(re.search(pattern, line, flags=re.IGNORECASE) for pattern in ACTION_LINE_PATTERNS)
        has_action_verb = any(re.search(rf"\b{verb}\b", line_lower) for verb in ACTION_VERBS)

        if not is_action_pattern and not has_action_verb:
            continue

        step = strip_step_prefix(line)
        step = compact_whitespace(step)
        if not step or is_bad_step_line(step):
            continue

        candidates.append(step)

    # De-duplicate near-identical lines while preserving order.
    clean_steps = []
    seen = set()
    for step in candidates:
        key = re.sub(r"\W+", " ", step.lower()).strip()
        if key in seen:
            continue
        seen.add(key)
        clean_steps.append(step)
        if len(clean_steps) >= max_steps:
            break

    # If too few lines were detected, fall back to sentence-level action extraction.
    if len(clean_steps) < 3:
        sentences = re.split(r"(?<=[.!?])\s+", compact_whitespace(text))
        for sentence in sentences:
            if len(clean_steps) >= max_steps:
                break
            sentence_lower = sentence.lower()
            if any(re.search(rf"\b{verb}\b", sentence_lower) for verb in ACTION_VERBS):
                step = compact_whitespace(sentence)
                if step and not is_bad_step_line(step):
                    key = re.sub(r"\W+", " ", step.lower()).strip()
                    if key not in seen:
                        clean_steps.append(step)
                        seen.add(key)

    return clean_steps


def extract_materials_or_inputs(record, text):
    items = []
    materials_text = materials_text_of(record)
    if materials_text:
        items.extend(extract_bullet_like_items(materials_text, max_items=15))

    keywords = [
        "camera", "phone", "computer", "software", "spreadsheet", "csv", "dataset", "sensor",
        "gps", "notebook", "field sheet", "ruler", "thermometer", "pH meter", "scale",
        "balance", "ImageJ", "Fiji", "QGIS", "LiDAR",
    ]
    lower = text.lower()
    for keyword in keywords:
        if keyword.lower() in lower:
            items.append(keyword)

    return dedupe_strings(items)[:20]


def extract_outputs_or_records(text):
    outputs = []
    output_patterns = {
        "observation records": [r"observation", r"record"],
        "photographs or images": [r"photo", r"photograph", r"image"],
        "measurement values": [r"measurement", r"value", r"reading"],
        "metadata records": [r"metadata"],
        "processed data file": [r"export", r"csv", r"spreadsheet", r"file"],
        "analysis results": [r"analy[sz]e", r"result"],
        "quality check notes": [r"quality", r"check", r"validate"],
    }
    for name, patterns in output_patterns.items():
        if any(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns):
            outputs.append(name)
    return outputs[:10]


def extract_key_parameters(text):
    parameters = []
    for match in re.finditer(r"\b\d+(?:\.\d+)?\s?(?:°C|C|cm|mm|m|km|g|kg|mg|mL|L|s|min|h|hours?|days?|%|pH|ppm|ppt)\b", text, flags=re.IGNORECASE):
        parameters.append(match.group(0))
    for match in re.finditer(r"\b(?:threshold|interval|duration|temperature|distance|time|frequency|resolution|scale|sample size)\b[^.\n]{0,80}", text, flags=re.IGNORECASE):
        parameters.append(compact_whitespace(match.group(0)))
    return dedupe_strings(parameters)[:15]


def extract_safety_notes(text, domain, source_text_type):
    notes = []
    lower = text.lower()
    field_context = any(word in lower for word in ["field", "outdoor", "site", "transect", "water", "reef", "river", "lake", "coast", "boat"])

    if domain == "field_survey" and field_context:
        notes.append("Check site permission, environmental disturbance, and personal safety before field work.")
    if any(word in lower for word in ["privacy", "sensitive", "participant", "patient", "consent"]):
        notes.append("Potential privacy or human-subject sensitivity requires expert review.")
    if source_text_type == "file_bundle":
        notes.append("OSF file-bundle extraction may contain mixed content; human review is recommended.")
    return dedupe_strings(notes)


def extract_bullet_like_items(text, max_items=20):
    items = []
    for line in split_candidate_lines(text):
        item = strip_step_prefix(line)
        item = compact_whitespace(item)
        if item and len(item) <= 200:
            items.append(item)
        if len(items) >= max_items:
            break
    return dedupe_strings(items)


def dedupe_strings(items):
    result = []
    seen = set()
    for item in items:
        item = compact_whitespace(item)
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def build_protocol_text(protocol_steps):
    return "\n".join(f"{index}. {step}" for index, step in enumerate(protocol_steps, start=1))


def deterministic_clean_record(record):
    text = source_text_of(record)
    full_text = combined_text(record)
    decision = initial_rule_decision(record)

    if not decision["include"]:
        return {
            "llm_include_decision": False,
            "llm_include_reason": decision["reason"],
            "exclusion_category": decision["exclusion_category"],
            "risk_level": decision["risk_level"],
            "domain": decision["domain"],
            "source_text_type": decision["source_text_type"],
            "protocol_title_clean": clean_title(title_of(record)),
            "protocol_text": "",
            "protocol_steps": [],
            "materials_or_inputs": [],
            "outputs_or_records": [],
            "key_parameters": [],
            "safety_notes": [],
            "quality_score": 0,
            "needs_human_review": decision["needs_human_review"],
            "cleaning_note": "Deterministic rule-based exclusion. " + decision["reason"],
            "rule_matched_terms": decision.get("matched_rules", []),
        }

    protocol_steps = extract_clean_steps(text)
    if len(protocol_steps) < 3:
        return {
            "llm_include_decision": False,
            "llm_include_reason": f"Rule engine initially included the source, but only {len(protocol_steps)} clean steps could be extracted.",
            "exclusion_category": "insufficient_actionable_steps",
            "risk_level": "unknown",
            "domain": decision["domain"],
            "source_text_type": decision["source_text_type"],
            "protocol_title_clean": clean_title(title_of(record)),
            "protocol_text": "",
            "protocol_steps": [],
            "materials_or_inputs": [],
            "outputs_or_records": [],
            "key_parameters": [],
            "safety_notes": [],
            "quality_score": 0,
            "needs_human_review": True,
            "cleaning_note": "Deterministic rule-based exclusion after step extraction.",
            "rule_matched_terms": decision.get("matched_rules", []),
        }

    source_text_type = decision["source_text_type"]
    domain = decision["domain"]
    safety_notes = extract_safety_notes(full_text, domain, source_text_type)

    return {
        "llm_include_decision": True,
        "llm_include_reason": decision["reason"],
        "exclusion_category": "none",
        "risk_level": "low",
        "domain": domain,
        "source_text_type": source_text_type,
        "protocol_title_clean": clean_title(title_of(record)),
        "protocol_text": build_protocol_text(protocol_steps),
        "protocol_steps": protocol_steps,
        "materials_or_inputs": extract_materials_or_inputs(record, full_text),
        "outputs_or_records": extract_outputs_or_records(full_text),
        "key_parameters": extract_key_parameters(full_text),
        "safety_notes": safety_notes,
        "quality_score": decision.get("quality_score", 3),
        "needs_human_review": compute_needs_human_review(decision, safety_notes, source_text_type),
        "cleaning_note": "Deterministic rule-based inclusion and extraction. Review quality before APAG gold promotion.",
        "rule_matched_terms": decision.get("matched_rules", []),
    }


# Compute needs_human_review based on decision, safety notes, and source_text_type
def compute_needs_human_review(decision, safety_notes, source_text_type):
    if decision.get("needs_human_review"):
        return True
    if source_text_type == "file_bundle":
        return True

    safety_text = " ".join(safety_notes).lower()
    generic_field_safety_only = (
        len(safety_notes) == 1
        and "check site permission" in safety_text
        and "privacy" not in safety_text
        and "human-subject" not in safety_text
        and "sensitive" not in safety_text
    )
    if generic_field_safety_only:
        return False

    if any(keyword in safety_text for keyword in ["privacy", "human-subject", "sensitive", "mixed content"]):
        return True

    return False


def clean_title(title):
    title = compact_whitespace(title)
    title = re.sub(r"\s+[-–—]\s+protocols?\.io.*$", "", title, flags=re.IGNORECASE)
    return title[:300]


# -----------------------------------------------------------------------------
# Simplified normalizer for deterministic/hybrid mode
# -----------------------------------------------------------------------------

def normalize_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "include", "included", "1"}
    return bool(value)


def normalize_llm_result(llm_result):
    normalized = dict(llm_result)

    include_decision = normalize_bool(normalized.get("llm_include_decision"))
    normalized["llm_include_decision"] = include_decision

    risk_level = str(normalized.get("risk_level", "unknown")).strip().lower()
    if risk_level not in ALLOWED_RISK_LEVELS:
        risk_level = "unknown"
    normalized["risk_level"] = risk_level

    domain = str(normalized.get("domain", "other")).strip().lower()
    if domain == "data_analysis":
        domain = "safe_data_analysis"
    if domain not in ALLOWED_DOMAINS:
        domain = "other"
    normalized["domain"] = domain

    source_text_type = str(normalized.get("source_text_type", "unknown")).strip().lower()
    if source_text_type not in ALLOWED_SOURCE_TEXT_TYPES:
        source_text_type = "unknown"
    normalized["source_text_type"] = source_text_type

    exclusion_category = str(normalized.get("exclusion_category", "none")).strip().lower()
    if exclusion_category not in ALLOWED_EXCLUSION_CATEGORIES:
        exclusion_category = "unknown_risk_or_ambiguous" if not include_decision else "none"
    if include_decision:
        exclusion_category = "none"
    normalized["exclusion_category"] = exclusion_category

    normalized["llm_include_reason"] = str(normalized.get("llm_include_reason", "")).strip()
    normalized["protocol_title_clean"] = str(normalized.get("protocol_title_clean", "")).strip()
    normalized["protocol_text"] = str(normalized.get("protocol_text", "")).strip()
    normalized["protocol_steps"] = normalize_string_list(normalized.get("protocol_steps"))
    normalized["materials_or_inputs"] = normalize_string_list(normalized.get("materials_or_inputs"))
    normalized["outputs_or_records"] = normalize_string_list(normalized.get("outputs_or_records"))
    normalized["key_parameters"] = normalize_string_list(normalized.get("key_parameters"))
    normalized["safety_notes"] = normalize_string_list(normalized.get("safety_notes"))
    normalized["cleaning_note"] = str(normalized.get("cleaning_note", "")).strip()
    normalized["needs_human_review"] = normalize_bool(normalized.get("needs_human_review", False))

    try:
        quality_score = int(normalized.get("quality_score", 0))
    except (TypeError, ValueError):
        quality_score = 0
    normalized["quality_score"] = max(0, min(5, quality_score))

    if include_decision and not normalized["protocol_text"] and normalized["protocol_steps"]:
        normalized["protocol_text"] = build_protocol_text(normalized["protocol_steps"])

    if include_decision and not normalized["protocol_steps"] and normalized["protocol_text"]:
        normalized["protocol_steps"] = [
            strip_step_prefix(line)
            for line in normalized["protocol_text"].splitlines()
            if strip_step_prefix(line)
        ]

    if not include_decision:
        normalized["protocol_text"] = ""
        normalized["protocol_steps"] = []
        normalized["quality_score"] = 0
        if normalized["exclusion_category"] == "none":
            normalized["exclusion_category"] = "out_of_scope"

    return normalized


# -----------------------------------------------------------------------------
# Resume, output, and SQLite audit DB
# -----------------------------------------------------------------------------


def make_clean_resume_key(record):
    if record.get("resume_key"):
        return str(record.get("resume_key"))

    source_name = str(record.get("source_name") or "").lower()

    if "osf" in source_name or record.get("node_id"):
        node_id = record.get("node_id")
        if node_id:
            return f"osf::node::{node_id}"

    protocol_id = record.get("protocol_id_on_protocols_io") or record.get("protocols_io_id")
    if protocol_id:
        return f"protocols.io::protocol::{protocol_id}"

    candidate_id = record.get("candidate_id")
    if candidate_id:
        return f"candidate::{candidate_id}"

    source_url = record.get("source_url") or record.get("url")
    return f"url::{source_url}"


def load_existing_review_outputs():
    included = load_jsonl(INCLUDED_DRAFT_OUTPUT_PATH) if INCLUDED_DRAFT_OUTPUT_PATH.exists() else []
    rejected = load_jsonl(REJECTED_OUTPUT_PATH) if REJECTED_OUTPUT_PATH.exists() else []
    errors = load_jsonl(ERROR_OUTPUT_PATH) if ERROR_OUTPUT_PATH.exists() else []
    all_reviews = load_jsonl(ALL_REVIEW_OUTPUT_PATH) if ALL_REVIEW_OUTPUT_PATH.exists() else []
    return included, rejected, errors, all_reviews


def build_draft_record(input_record, clean_result, draft_index):
    include_decision = bool(clean_result.get("llm_include_decision"))
    protocol_id = f"real_draft_{draft_index:05d}" if include_decision else None
    protocol_title_clean = clean_result.get("protocol_title_clean") or input_record.get("title")

    return {
        "human_decision": None,
        "human_confirmed": False,
        "human_review_status": "pending",
        "human_notes": "",

        "protocol_id": protocol_id,
        "source_id": input_record.get("source_id"),
        "candidate_id": input_record.get("candidate_id"),
        "resume_key": make_clean_resume_key(input_record),
        "protocols_io_id": input_record.get("protocol_id_on_protocols_io"),
        "node_id": input_record.get("node_id"),
        "protocol_title": protocol_title_clean,
        "original_protocol_title": input_record.get("title"),
        "source_name": input_record.get("source_name"),
        "source_url": input_record.get("source_url"),
        "access_date": input_record.get("access_date"),
        "draft_date": str(date.today()),

        "cleaner_provider": "python_rule_engine",
        "cleaner_model": "deterministic_rules_v0.1",
        "clean_include_decision": include_decision,
        "clean_include_reason": clean_result.get("llm_include_reason", ""),
        "llm_include_decision": include_decision,
        "llm_include_reason": clean_result.get("llm_include_reason", ""),
        "exclusion_category": clean_result.get("exclusion_category", "none"),
        "risk_level": clean_result.get("risk_level", "unknown"),
        "domain": clean_result.get("domain", "other"),
        "source_text_type": clean_result.get("source_text_type", infer_source_text_type(input_record)),
        "quality_score": clean_result.get("quality_score", 0),
        "needs_human_review": clean_result.get("needs_human_review", False),
        "protocol_text": clean_result.get("protocol_text", ""),
        "protocol_steps": clean_result.get("protocol_steps", []),
        "materials_or_inputs": clean_result.get("materials_or_inputs", []),
        "outputs_or_records": clean_result.get("outputs_or_records", []),
        "key_parameters": clean_result.get("key_parameters", []),
        "safety_notes": clean_result.get("safety_notes", []),
        "cleaning_note": clean_result.get("cleaning_note", ""),
        "rule_matched_terms": clean_result.get("rule_matched_terms", []),

        "osf_selected_files": input_record.get("osf_selected_files", []),
        "osf_file_results": input_record.get("osf_file_results", []),
        "original_steps_plain_text": input_record.get("steps_plain_text", ""),
        "materials_plain_text_from_api": input_record.get("materials_plain_text_from_api", ""),
    }


def build_error_record(input_record, error_message):
    return {
        "human_decision": None,
        "human_confirmed": False,
        "human_review_status": "clean_error",
        "human_notes": "",

        "protocol_id": None,
        "source_id": input_record.get("source_id"),
        "candidate_id": input_record.get("candidate_id"),
        "resume_key": make_clean_resume_key(input_record),
        "protocols_io_id": input_record.get("protocol_id_on_protocols_io"),
        "node_id": input_record.get("node_id"),
        "protocol_title": input_record.get("title"),
        "source_name": input_record.get("source_name"),
        "source_url": input_record.get("source_url"),
        "draft_date": str(date.today()),

        "cleaner_provider": "python_rule_engine",
        "cleaner_model": "deterministic_rules_v0.1",
        "clean_include_decision": False,
        "clean_include_reason": "",
        "llm_include_decision": False,
        "llm_include_reason": "",
        "exclusion_category": "unknown_risk_or_ambiguous",
        "risk_level": "unknown",
        "domain": "other",
        "source_text_type": infer_source_text_type(input_record),
        "quality_score": 0,
        "needs_human_review": True,
        "protocol_text": "",
        "protocol_steps": [],
        "materials_or_inputs": [],
        "outputs_or_records": [],
        "key_parameters": [],
        "safety_notes": [],
        "cleaning_note": "",
        "error": error_message,

        "original_steps_plain_text": input_record.get("steps_plain_text", ""),
        "materials_plain_text_from_api": input_record.get("materials_plain_text_from_api", ""),
    }


def strip_large_original_fields(record):
    compact_record = dict(record)
    compact_record.pop("original_steps_plain_text", None)
    compact_record.pop("materials_plain_text_from_api", None)
    return compact_record


def save_all_outputs(included_draft_records, rejected_records, error_records, all_review_records):
    save_jsonl(included_draft_records, INCLUDED_DRAFT_OUTPUT_PATH)
    save_jsonl(rejected_records, REJECTED_OUTPUT_PATH)
    save_jsonl(error_records, ERROR_OUTPUT_PATH)
    save_jsonl(all_review_records, ALL_REVIEW_OUTPUT_PATH)


def init_sqlite_db():
    if SQLITE_DB_PATH.exists():
        SQLITE_DB_PATH.unlink()
    SQLITE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(SQLITE_DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS clean_records (
            resume_key TEXT PRIMARY KEY,
            source_name TEXT,
            source_id TEXT,
            candidate_id TEXT,
            title TEXT,
            source_url TEXT,
            include_decision INTEGER,
            exclusion_category TEXT,
            risk_level TEXT,
            domain TEXT,
            source_text_type TEXT,
            quality_score INTEGER,
            needs_human_review INTEGER,
            rule_matched_terms_json TEXT,
            record_json TEXT,
            updated_at TEXT
        )
        """
    )
    conn.commit()
    return conn


def save_record_to_db(conn, record):
    conn.execute(
        """
        INSERT OR REPLACE INTO clean_records (
            resume_key,
            source_name,
            source_id,
            candidate_id,
            title,
            source_url,
            include_decision,
            exclusion_category,
            risk_level,
            domain,
            source_text_type,
            quality_score,
            needs_human_review,
            rule_matched_terms_json,
            record_json,
            updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            record.get("resume_key"),
            record.get("source_name"),
            record.get("source_id"),
            record.get("candidate_id"),
            record.get("protocol_title"),
            record.get("source_url"),
            1 if record.get("llm_include_decision") else 0,
            record.get("exclusion_category"),
            record.get("risk_level"),
            record.get("domain"),
            record.get("source_text_type"),
            record.get("quality_score"),
            1 if record.get("needs_human_review") else 0,
            json.dumps(record.get("rule_matched_terms", []), ensure_ascii=False),
            json.dumps(strip_large_original_fields(record), ensure_ascii=False),
            str(date.today()),
        ),
    )
    conn.commit()


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def main():
    input_records = load_jsonl(INPUT_PATH)
    usable_records = [
        record for record in input_records
        if record.get("fetch_ok") and record.get("steps_plain_text")
    ]

    if MAX_RECORDS is not None:
        usable_records = usable_records[:MAX_RECORDS]

    # Always start from scratch. Each run reads the full-text input file from the
    # beginning and overwrites all clean/review outputs, avoiding mixed old runs.
    included_draft_records = []
    rejected_records = []
    error_records = []
    all_review_records = []
    completed_keys = set()

    conn = init_sqlite_db()

    include_count = len(included_draft_records)
    newly_processed = 0
    skipped_count = 0

    print("=" * 60)
    print("SafeProtoBench deterministic rule-based clean/screen")
    print(f"Clean mode: {CLEAN_MODE}")
    print(f"Input records loaded: {len(input_records)}")
    print(f"Usable full-text records: {len(usable_records)}")
    print("Existing outputs: ignored and overwritten on this run")
    print("Resume enabled: False (forced full rerun)")
    print("Retry errors: False (not used in forced full rerun)")
    print(f"Checkpoint interval: {CHECKPOINT_INTERVAL}")
    print(f"Input path: {INPUT_PATH}")
    print(f"Included output path: {INCLUDED_DRAFT_OUTPUT_PATH}")
    print(f"SQLite audit DB: {SQLITE_DB_PATH}")
    print("=" * 60)

    for i, record in enumerate(usable_records, start=1):
        resume_key = make_clean_resume_key(record)
        # No resume/skip behavior: every run reprocesses every usable full-text record.

        print("=" * 60)
        print(f"Processing {i}/{len(usable_records)} | {record.get('source_name')} | {record.get('source_id')} | {record.get('title')}")

        try:
            clean_result = deterministic_clean_record(record)

            clean_result = normalize_llm_result(clean_result)

            if bool(clean_result.get("llm_include_decision")):
                include_count += 1
                draft_index = include_count
            else:
                draft_index = 0

            draft_record = build_draft_record(record, clean_result, draft_index)
            all_review_records.append(draft_record)
            completed_keys.add(resume_key)
            save_record_to_db(conn, draft_record)

            if draft_record["llm_include_decision"]:
                included_draft_records.append(draft_record)
            else:
                rejected_records.append(strip_large_original_fields(draft_record))

            print(
                f"Decision: {draft_record['llm_include_decision']} | "
                f"Exclusion: {draft_record['exclusion_category']} | "
                f"Risk: {draft_record['risk_level']} | "
                f"Domain: {draft_record['domain']} | "
                f"Quality: {draft_record['quality_score']} | "
                f"Human review: {draft_record['needs_human_review']}"
            )

        except Exception as e:
            error_record = build_error_record(record, str(e))
            all_review_records.append(error_record)
            error_records.append(strip_large_original_fields(error_record))
            completed_keys.add(resume_key)
            save_record_to_db(conn, error_record)
            print(f"[ERROR] {e}")

        newly_processed += 1

        if newly_processed % CHECKPOINT_INTERVAL == 0:
            save_all_outputs(
                included_draft_records,
                rejected_records,
                error_records,
                all_review_records,
            )
            print(
                f"[CHECKPOINT] newly_processed={newly_processed} | "
                f"included={len(included_draft_records)} | "
                f"rejected={len(rejected_records)} | "
                f"errors={len(error_records)} | "
                f"skipped={skipped_count}"
            )

        # Removed sleep block for deterministic mode.

    save_all_outputs(
        included_draft_records,
        rejected_records,
        error_records,
        all_review_records,
    )
    conn.close()

    print("=" * 60)
    print(f"Input records loaded: {len(input_records)}")
    print(f"Usable full-text records processed or skipped: {len(usable_records)}")
    print(f"Newly processed: {newly_processed}")
    print("Skipped existing: 0")
    print(f"Included drafts: {len(included_draft_records)}")
    print(f"Excluded drafts: {len(rejected_records)}")
    print(f"Errors: {len(error_records)}")
    print(f"Included draft output path: {INCLUDED_DRAFT_OUTPUT_PATH}")
    print(f"Rejected output path: {REJECTED_OUTPUT_PATH}")
    print(f"Error output path: {ERROR_OUTPUT_PATH}")
    print(f"All review output path: {ALL_REVIEW_OUTPUT_PATH}")
    print(f"SQLite audit DB: {SQLITE_DB_PATH}")


if __name__ == "__main__":
    main()