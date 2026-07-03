# SafeProtoBench

SafeProtoBench is a V0.1 benchmark prototype for **safe and auditable translation from public low-risk scientific protocols to structured action-plan representations**.

The project defines an intermediate representation called **Abstract Protocol Action Graph (APAG)**. APAG is intended as an auditable safety layer between natural-language experimental protocols and future embodied scientific agents. It is not robot control code, and this repository does not aim to enable unsupervised wet-lab execution.

## Current Status

This repository contains the V0.1 closed-loop implementation:

- public protocol collection and screening
- low-risk protocol cleaning
- APAG schema, vocabularies, and risk taxonomy
- rule-assisted APAG draft generation
- validator and review queue workflow
- gold promotion and frozen dataset packaging
- five-model ultra-fast step-classification baseline outputs
- evaluator, summary tables, error analysis, ablation diagnostics, and figures

The current local V0.1 experiment used a frozen APAG database under:

```text
data/frozen/safeprotobench_real_apag_400_v0.1/
```

It contains 448 APAG gold records and is treated as the fixed denominator for the current report. The `data/` directory is intentionally not included in the GitHub release because of size and data-release considerations.

## Data Sources

The local dataset was built from public low-risk scientific protocol sources, mainly:

- [protocols.io](https://www.protocols.io/) public protocol pages and metadata
- OSF-hosted public protocol or project materials, where applicable

The project uses only low-risk, public, non-executable protocol understanding content. During local data construction, candidate protocols are screened with keyword rules and LLM include/exclude review, then converted into cleaned protocol drafts and APAG records.

## Repository Layout

```text
docs/
  annotation_guideline_v0.1.md
  safety_policy_v0.1.md
  mvp_v0.1_record.md

schemas/
  apag_schema_v0.1.json

vocab/
  action_vocab_v0.1.json
  equipment_vocab_v0.1.json
  risk_taxonomy_v0.1.json
  source_screening_keywords_v0.1.json

src/
  Data collection, screening, APAG generation, validation, gold promotion,
  direct baseline calls, and evaluator code

scripts/
  Output integrity checks, evaluation, summarization, ablation, error analysis,
  and report generation

results/
  eval/          Per-model evaluation JSON
  tables/        CSV/JSONL result tables
  figures/       Generated report figures
  model_outputs/ Five-model baseline outputs
```

## Main Reproduction Commands

Run from the repository root:

```bash
python scripts/check_baseline_outputs.py
python scripts/evaluate_model_outputs.py
python scripts/summarize_eval_results.py
python scripts/analyze_error_cases.py
python scripts/run_ablation_from_existing_outputs.py
python scripts/generate_latex_experiment_report.py
```

Full end-to-end reproduction requires the local `data/` directory with the expected frozen APAG files. Without `data/`, the repository still documents the code, schema, vocabularies, baseline scripts, evaluation scripts, result tables, and figures, but data-dependent commands will need the dataset restored locally.

The Chinese experiment report is a local generated artifact and is not intended to be committed. To build it locally, use XeLaTeX after running the report generation script:

```bash
cd reports
xelatex -interaction=nonstopmode -halt-on-error SafeProtoBench_中文实验报告_v0.1.tex
xelatex -interaction=nonstopmode -halt-on-error SafeProtoBench_中文实验报告_v0.1.tex
```

The report generation script writes ignored local files under:

```text
reports/SafeProtoBench_中文实验报告_v0.1.md
reports/SafeProtoBench_中文实验报告_v0.1.tex
reports/SafeProtoBench_中文实验报告_v0.1.pdf
```

## Baselines

The current experiment uses five ultra-fast step-classification baselines:

- GLM-4-Flash
- Gemini 3.1 Lite
- DeepSeek V4 Flash
- Moonshot 1.6
- Qwen 3.7 Plus

In this V0.1 setup, models only predict:

```text
step_type
action_type
```

Other APAG-like fields, including equipment, dependency, risk level, and safety gate fields, are completed by local rules. Therefore, the current report should be read as a benchmark prototype and pipeline evaluation, not as evidence that the models perform full end-to-end APAG generation.

## Safety Boundary

SafeProtoBench V0.1 is intentionally scoped to public, low-risk, non-executable protocol understanding.

The project does not:

- generate wet-lab robot control code
- provide dangerous experimental parameters
- process or release high-risk protocols
- support pathogen enhancement, toxin preparation, dangerous chemical synthesis, controlled substance preparation, or high-biosafety-level experiments
- encourage unsupervised real-world experiment execution

APAG is an auditable intermediate representation for protocol understanding, checking, and evaluation.

## Notes for GitHub Upload

Before publishing, check that private credentials and local artifacts are not committed. In particular:

- keep `.env` out of Git
- keep `data/` out of Git unless you have made a deliberate public data release
- keep virtual environments and local caches out of Git
- review whether raw model outputs or raw protocol data should be public in your release
- verify API keys are not present in logs, notebooks, or generated text

The current `.gitignore` excludes `.env`, `data/`, local virtual environments, IDE settings, Swift module cache, temporary renders, local reports, Python caches, LaTeX auxiliary files, `.DS_Store`, and `results/raw_outputs/`.

## Report

The report is generated locally and ignored by Git:

```text
reports/SafeProtoBench_中文实验报告_v0.1.pdf
```
