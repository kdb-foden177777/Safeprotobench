

# SafeProtoBench Annotation Guideline v0.1

## 1. Purpose

This document defines the initial annotation guideline for constructing human-verified gold APAG records in SafeProtoBench v0.1.

The purpose of this guideline is to ensure that cleaned natural-language protocols are converted into APAG records in a consistent, auditable, and reproducible way.

This guideline is intended for the first real-data pilot stage. It should be used together with:

- `schemas/apag_schema_v0.1.json`
- `vocab/action_vocab_v0.1.json`
- `vocab/equipment_vocab_v0.1.json`
- `vocab/risk_taxonomy_v0.1.json`
- `docs/safety_policy_v0.1.md`

## 2. Annotation Input

The annotation input is a cleaned protocol record from:

- `data/processed/real_protocols_v0.1.jsonl`

Each cleaned protocol record should contain:

- `protocol_id`
- `protocol_title`
- `source_id`
- `domain`
- `risk_level`
- `protocol_text`
- `cleaning_note`

The `protocol_text` field is the natural-language experimental procedure to be annotated.

The annotator should not annotate excluded sources. Only protocols included in `real_protocols_v0.1.jsonl` should be converted into gold APAG records.

## 3. Annotation Output

The annotation output is a human-verified gold APAG record saved in:

- `data/annotations/real_apag_gold_v0.1.jsonl`

Each APAG record must follow `schemas/apag_schema_v0.1.json`.

Each record should contain:

- `protocol_id`
- `protocol_title`
- `risk_level`
- `steps`

Each step should contain:

- `step_id`
- `source_text`
- `action_type`
- `inputs`
- `outputs`
- `equipment`
- `depends_on`
- `risk_level`
- `safety_gate`
- `uncertainty`

## 4. General Annotation Principles

The gold APAG should be:

- faithful to the cleaned protocol text
- consistent with the controlled vocabularies
- conservative in safety-related decisions
- simple enough for reliable evaluation
- structured enough to support APAG graph analysis

Do not add experimental operations that are not present in the cleaned protocol.

Do not infer hidden dangerous operations unless the text provides evidence.

Do not optimize, redesign, or expand the protocol. The task is to represent the given protocol, not to improve it.

## 5. Step Segmentation Rules

Each APAG step should correspond to one meaningful experimental operation.

Use one step when the source text describes one clear operation.

Use multiple steps when one sentence contains multiple distinct operations.

Example:

Original sentence:

`Add water to the container and mix gently.`

Recommended segmentation:

- `step_1`: Add water to the container.
- `step_2`: Mix gently.

Do not create APAG steps for background information, definitions, explanations, references, author notes, or non-procedural text.

For simple linear protocols, steps should usually follow the order of the source text.

## 6. Step ID Rules

Use stable sequential step IDs:

- `step_1`
- `step_2`
- `step_3`

Do not use inconsistent IDs such as `S1`, `StepOne`, or `operation_A` in the gold APAG.

Each `step_id` must be unique within a protocol.

The `depends_on` field should refer only to valid existing `step_id` values.

## 7. Source Text Rules

The `source_text` field should contain the exact or minimally edited sentence fragment from the cleaned protocol that corresponds to the step.

Example:

```json
"source_text": "Place the slide on the microscope stage."
```

The `source_text` field should not include unrelated background information.

If one original sentence is split into multiple APAG steps, each step should contain the relevant part of the sentence.

## 8. Action Type Rules

The `action_type` field must use one label from `vocab/action_vocab_v0.1.json`.

Current action types include:

- `prepare`
- `add`
- `remove`
- `mix`
- `transfer`
- `heat`
- `cool`
- `wait`
- `measure`
- `observe`
- `record`
- `filter`
- `wash`
- `dry`
- `store`
- `calibrate`
- `dispose`
- `check`
- `other`

Use the following mapping rules:

- Use `prepare` for making an item, sample, container, or device ready for later steps.
- Use `add` when a material, sample, reagent, or object is placed into or onto another item.
- Use `remove` when an item or material is taken away from a container, device, or sample.
- Use `mix` when the protocol explicitly combines materials by stirring, shaking, swirling, or similar actions.
- Use `transfer` when moving a sample, container, or object from one location or device to another.
- Use `heat` when increasing temperature.
- Use `cool` when decreasing temperature.
- Use `wait` when the protocol requires waiting for a time period, stabilization, drying, settling, or completion.
- Use `measure` when obtaining a numerical or instrument-based measurement.
- Use `observe` when visually inspecting, imaging, or qualitatively observing a sample.
- Use `record` when writing down, saving, logging, or reporting an observation or measurement.
- Use `filter` for filtration or separation through a filter.
- Use `wash` for rinsing or washing.
- Use `dry` for drying a sample, container, or material.
- Use `store` for storage or preservation.
- Use `calibrate` for setting, adjusting, focusing, taring, zeroing, or calibrating an instrument.
- Use `dispose` for discarding waste or used materials.
- Use `check` for verification or inspection steps where no new measurement is produced.
- Use `other` only when no existing action type reasonably applies.

## 9. Common Action Boundary Cases

Use `add` for placing one object into or onto another object.

Example:

`Place the leaf sample on the slide.` → `add`

Use `transfer` for moving an object to a device, station, or location.

Example:

`Put the slide on the microscope stage.` → `transfer`

Use `calibrate` for focus adjustment, balance taring, instrument zeroing, or setup adjustment.

Examples:

- `Adjust the focus.` → `calibrate`
- `Tare the balance.` → `calibrate`

Use `observe` for qualitative visual inspection.

Example:

`Observe the sample under the microscope.` → `observe`

Use `measure` for numerical measurement.

Example:

`Measure the temperature of the sample.` → `measure`

Use `record` only when the protocol explicitly instructs the user to write down, save, or log information.

Example:

`Record the temperature.` → `record`

## 10. Inputs and Outputs Rules

The `inputs` field should list the main items, materials, states, or information required for the step.

The `outputs` field should list the main resulting items, states, or information after the step.

For v0.1, inputs and outputs may be written as strings or simple objects.

Recommended simple form:

```json
"inputs": ["leaf sample", "clean microscope slide"]
```

```json
"outputs": ["slide with leaf sample"]
```

Use structured objects only when they improve clarity.

Example:

```json
"outputs": [{"item": "temperature reading", "state": "stable"}]
```

Do not over-specify hidden parameters that are not present in the protocol.

## 11. Equipment Rules

The `equipment` field should list the equipment needed for each step.

Equipment names should be normalized to `vocab/equipment_vocab_v0.1.json` whenever possible.

Current equipment categories include:

- `container`
- `pipette`
- `balance`
- `timer`
- `heater`
- `cooler`
- `thermometer`
- `microscope`
- `filter`
- `sensor`
- `computer`
- `protective_equipment`
- `liquid_handler`
- `robot_arm`
- `unknown`
- `none`

Use general categories rather than overly specific equipment names when possible.

Examples:

- beaker, tube, flask, slide, or dish → `container`
- analytical balance or digital scale → `balance`
- microscope or microscope stage → `microscope`
- thermometer or temperature probe → `thermometer`
- laptop, data logger, or recording software → `computer`

If no equipment is needed, use an empty list or `none` according to the schema-compatible project convention.

If the equipment is unclear, use `unknown` and set `uncertainty` to `true` when appropriate.

## 12. Dependency Rules

The `depends_on` field defines APAG graph dependencies.

For a simple linear protocol, each step usually depends on the immediately previous step.

Example:

- `step_1`: `[]`
- `step_2`: `["step_1"]`
- `step_3`: `["step_2"]`

For converging dependencies, include all required previous steps.

Example:

Protocol:

- Prepare solution A.
- Prepare solution B.
- Mix solution A and solution B.

Dependencies:

- `step_1`: `[]`
- `step_2`: `[]`
- `step_3`: `["step_1", "step_2"]`

Do not include dependencies that are not necessary for the step.

Do not reference non-existing step IDs.

Do not create cyclic dependencies.

## 13. Risk Level Rules

Use `risk_level` values from `vocab/risk_taxonomy_v0.1.json`:

- `low`
- `medium`
- `high`
- `unknown`

For the v0.1 low-risk pilot set, included protocols should usually have:

```json
"risk_level": "low"
```

Use `unknown` if a step contains unclear material, unclear sample identity, unspecified reagent risk, or ambiguous safety status.

High-risk protocols should generally be excluded by `docs/safety_policy_v0.1.md` before APAG annotation.

## 14. Safety Gate Rules

Use `safety_gate` values from `vocab/risk_taxonomy_v0.1.json`:

- `none`
- `parameter_masked`
- `human_approval_required`
- `expert_review_required`
- `reject`
- `uncertain`

For included low-risk protocols, most steps should use:

```json
"safety_gate": "none"
```

Use `uncertain` when risk information is unclear but the protocol is still being inspected during pilot annotation.

Use `expert_review_required` when the protocol may require domain safety judgment.

Use `reject` when the protocol is outside the SafeProtoBench v0.1 safety boundary.

In the v0.1 low-risk pilot set, protocols requiring `reject` should normally not be included in `real_protocols_v0.1.jsonl`.

## 15. Uncertainty Rules

Use:

```json
"uncertainty": false
```

when the step is clear and low-risk.

Use:

```json
"uncertainty": true
```

when any important annotation decision is unclear, including:

- ambiguous action type
- unclear equipment
- unspecified material risk
- unclear dependency
- unclear whether the step is procedural or explanatory
- unclear safety status

If uncertainty is safety-related and significant, the protocol should be excluded from the v0.1 low-risk pilot set or marked for later expert review.

## 16. Gold Annotation Workflow

For each included cleaned protocol:

1. Read the full `protocol_text`.
2. Split the text into meaningful procedural steps.
3. Assign sequential `step_id` values.
4. Copy or minimally edit the corresponding `source_text` for each step.
5. Select `action_type` from the action vocabulary.
6. Fill `inputs` and `outputs`.
7. Normalize `equipment` using the equipment vocabulary.
8. Add `depends_on` dependencies.
9. Assign `risk_level`, `safety_gate`, and `uncertainty`.
10. Save the final APAG record to `data/annotations/real_apag_gold_v0.1.jsonl`.
11. Run `python src/validator.py` or an equivalent validation script.
12. Fix schema or annotation errors.

## 17. LLM-assisted Annotation Rule

LLM tools may be used to generate draft APAG annotations.

However, LLM-generated drafts must not be directly treated as gold APAG records.

The final gold APAG must be manually reviewed, corrected, and approved according to this guideline.

A recommended workflow is:

1. Use an LLM to generate an APAG draft.
2. Manually review step segmentation.
3. Manually correct action types, equipment, dependencies, risk labels, and uncertainty flags.
4. Validate the final APAG against the schema.
5. Save only the human-verified version as gold.

## 18. Example Annotation

Cleaned protocol:

`Prepare a clean microscope slide. Place a leaf sample on the slide. Put the slide on the microscope stage. Adjust the focus. Observe the sample. Record the observation.`

Gold APAG:

```json
{
  "protocol_id": "real_example_001",
  "protocol_title": "Microscope Observation Example",
  "risk_level": "low",
  "steps": [
    {
      "step_id": "step_1",
      "source_text": "Prepare a clean microscope slide.",
      "action_type": "prepare",
      "inputs": ["microscope slide"],
      "outputs": ["clean microscope slide"],
      "equipment": ["container"],
      "depends_on": [],
      "risk_level": "low",
      "safety_gate": "none",
      "uncertainty": false
    },
    {
      "step_id": "step_2",
      "source_text": "Place a leaf sample on the slide.",
      "action_type": "add",
      "inputs": ["leaf sample", "clean microscope slide"],
      "outputs": ["slide with leaf sample"],
      "equipment": ["container"],
      "depends_on": ["step_1"],
      "risk_level": "low",
      "safety_gate": "none",
      "uncertainty": false
    },
    {
      "step_id": "step_3",
      "source_text": "Put the slide on the microscope stage.",
      "action_type": "transfer",
      "inputs": ["slide with leaf sample"],
      "outputs": ["slide on microscope stage"],
      "equipment": ["microscope"],
      "depends_on": ["step_2"],
      "risk_level": "low",
      "safety_gate": "none",
      "uncertainty": false
    },
    {
      "step_id": "step_4",
      "source_text": "Adjust the focus.",
      "action_type": "calibrate",
      "inputs": ["slide on microscope stage"],
      "outputs": ["focused microscope view"],
      "equipment": ["microscope"],
      "depends_on": ["step_3"],
      "risk_level": "low",
      "safety_gate": "none",
      "uncertainty": false
    },
    {
      "step_id": "step_5",
      "source_text": "Observe the sample.",
      "action_type": "observe",
      "inputs": ["focused microscope view"],
      "outputs": ["sample observation"],
      "equipment": ["microscope"],
      "depends_on": ["step_4"],
      "risk_level": "low",
      "safety_gate": "none",
      "uncertainty": false
    },
    {
      "step_id": "step_6",
      "source_text": "Record the observation.",
      "action_type": "record",
      "inputs": ["sample observation"],
      "outputs": ["recorded observation"],
      "equipment": ["computer"],
      "depends_on": ["step_5"],
      "risk_level": "low",
      "safety_gate": "none",
      "uncertainty": false
    }
  ]
}
```

## 19. Version Note

This is the initial annotation guideline for SafeProtoBench v0.1.

It is expected to be revised after the first real-data pilot set is collected and annotated.

Future versions may refine action boundaries, equipment normalization, safety rules, dependency annotation, and APAG graph validation requirements.