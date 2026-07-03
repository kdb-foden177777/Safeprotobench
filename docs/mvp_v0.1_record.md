

# SafeProtoBench MVP v0.1 Record

## 1. Date

2026-06-11

## 2. Goal

The goal of MVP v0.1 is to verify whether the basic SafeProtoBench pipeline can run end-to-end.

The pipeline includes:

```text
natural language protocols
→ gold APAG annotations
→ mock baseline outputs
→ schema validation
→ basic evaluation
→ result logging
```

## 3. Current Data

This MVP uses 5 synthetic toy protocols for pipeline debugging only.

The protocols are stored in:

```text
data/processed/protocols_v0.1.jsonl
```

Current protocol IDs:

```text
proto_001
proto_002
proto_003
proto_004
proto_005
```

These samples are not formal benchmark data. They are manually created low-risk toy examples used only for testing the engineering pipeline.

## 4. Gold APAG

Five manually annotated gold APAG records were created.

Gold APAG file:

```text
data/annotations/apag_gold_v0.1.jsonl
```

The gold APAG records follow the APAG schema v0.1.

## 5. Schema and Vocabularies

Schema file:

```text
schemas/apag_schema_v0.1.json
```

Vocabulary files:

```text
vocab/action_vocab_v0.1.json
vocab/equipment_vocab_v0.1.json
vocab/risk_taxonomy_v0.1.json
```

The schema defines required APAG fields, including:

```text
protocol_id
protocol_title
risk_level
steps
step_id
source_text
action_type
inputs
outputs
equipment
depends_on
safety_gate
uncertainty
```

## 6. Validator

Validator file:

```text
src/validator.py
```

The validator checks whether APAG JSONL records conform to the APAG schema.

Validated files:

```text
data/annotations/apag_gold_v0.1.jsonl
results/raw_outputs/direct_prompt_mock_v0.1.jsonl
```

Validation result:

```text
gold validation finished. Passed: 5, Failed: 0
mock_direct_output validation finished. Passed: 5, Failed: 0
All validation finished. Total Passed: 10, Total Failed: 0
```

This shows that both gold APAG and mock baseline outputs are schema-valid.

## 7. Mock Baseline

Mock baseline file:

```text
src/baseline_direct.py
```

Mock output file:

```text
results/raw_outputs/direct_prompt_mock_v0.1.jsonl
```

The mock baseline does not call a real LLM. It generates placeholder APAG outputs to test the pipeline.

Each protocol is converted into one coarse step with:

```text
action_type = other
equipment = unknown
uncertainty = true
```

## 8. Basic Evaluator

Evaluator file:

```text
src/evaluator.py
```

Evaluation output:

```text
results/metrics/basic_eval_mock_v0.1.jsonl
```

Current metrics:

```text
Evaluated protocols: 5
Step count match: 0/5
First action match: 0/5
```

## 9. Interpretation

The mock baseline outputs are schema-valid but content-poor.

This demonstrates an important benchmark principle:

```text
Schema-valid output does not necessarily mean correct protocol understanding.
```

The validator checks structural validity, while the evaluator checks content correctness against gold APAG.

## 10. Current Limitations

This MVP has several limitations:

1. The 5 protocols are synthetic toy examples, not formal public benchmark data.
2. The baseline is a mock baseline, not a real LLM output.
3. The evaluator only includes two simple metrics:
   - step_count_match
   - first_action_match
4. The current results cannot support formal research claims yet.
5. The MVP only proves that the engineering pipeline is runnable.

## 11. Next Steps

The next steps are:

1. Replace the mock baseline with a real Direct Prompting LLM baseline.
2. Save real model outputs as JSONL.
3. Validate real model outputs with `validator.py`.
4. Evaluate real model outputs with `evaluator.py`.
5. Expand evaluation metrics beyond step count and first action.
6. Begin collecting real public low-risk protocols.