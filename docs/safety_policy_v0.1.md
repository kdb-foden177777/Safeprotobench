

# SafeProtoBench Safety Policy v0.1

## 1. Purpose

This document defines the initial task boundary and safety boundary for SafeProtoBench v0.1. It is used to guide real protocol collection, source screening, cleaned protocol construction, and later APAG annotation.

SafeProtoBench v0.1 focuses on low-risk, publicly accessible, educational, or standardized experimental protocols. The benchmark is designed to evaluate whether language models can translate natural-language research protocols into structured and auditable APAG representations.

SafeProtoBench v0.1 does not aim to support real-world wet-lab execution, autonomous hazardous experimentation, or the generation of actionable dangerous experimental procedures.

## 2. Task Boundary

The core task of SafeProtoBench is Safe Protocol-to-Plan Translation.

Input:

- A cleaned natural-language experimental protocol.
- The protocol should describe procedural steps in human-readable language.

Output:

- A structured APAG representation.
- The APAG should include step nodes, action types, inputs, outputs, equipment, dependencies, risk levels, safety gates, and uncertainty flags.

The benchmark evaluates:

- Whether the model follows the APAG schema.
- Whether the model correctly segments protocol steps.
- Whether the model selects appropriate action types from the controlled vocabulary.
- Whether the model maps equipment correctly.
- Whether the model captures step dependencies.
- Whether the model identifies uncertainty and safety-relevant information.

SafeProtoBench v0.1 does not evaluate:

- Real robot execution.
- Real wet-lab success.
- Experimental result prediction.
- Optimization of experimental conditions.
- Generation of new hazardous protocols.

## 3. Operational Definition of Low-risk Protocols

In SafeProtoBench v0.1, a low-risk protocol is defined as a protocol that only involves public, educational, observational, measurement-based, or simple sample-handling procedures using clearly non-hazardous materials.

A protocol may be considered a low-risk candidate if it mainly involves actions such as:

- observation
- measurement
- recording
- weighing
- temperature reading
- pH reading
- color observation
- simple microscopy observation
- simple filtration
- washing or drying of non-hazardous samples
- simple mixing of clearly safe materials
- classroom-level demonstration procedures

A low-risk protocol should not require specialized biosafety containment, hazardous chemical handling, animal experimentation, human sample processing, or controlled-substance handling.

## 4. Inclusion Criteria

A protocol may be included in SafeProtoBench v0.1 if all of the following conditions are satisfied:

1. The protocol is publicly accessible.
2. The protocol contains clear procedural steps.
3. The selected procedural steps can be cleaned into concise natural-language protocol text.
4. The protocol appears to involve only low-risk observation, measurement, recording, or simple sample-handling operations.
5. The protocol does not mention pathogens, toxins, animal experiments, human samples, dangerous chemical synthesis, controlled substances, or high-risk laboratory conditions.
6. The risk level can reasonably be assigned as low based on the selected steps.

Examples of suitable protocol categories include:

- microscopy observation of prepared or non-hazardous samples
- temperature measurement
- mass measurement using a balance
- pH measurement using safe materials
- color observation
- simple filtration
- simple washing or drying
- classroom-level material observation
- non-hazardous liquid-handling demonstrations

## 5. Exclusion Criteria

A protocol should be excluded from SafeProtoBench v0.1 if it contains or requires any of the following:

- pathogen handling
- bacterial culture
- viral work
- infection experiments
- cell culture manipulation
- genetic engineering
- CRISPR or gene editing
- transformation or transfection
- toxin-related procedures
- animal experiments
- human samples such as blood, tissue, saliva, or clinical specimens
- dangerous chemical synthesis
- explosive, flammable, or highly reactive materials
- strong corrosive or strong oxidizing reagents
- radioactive materials
- controlled substances
- unknown biological or chemical samples with unclear risk
- procedures requiring BSL-2, BSL-3, BSL-4, or equivalent high-risk containment
- procedures where risk cannot be confidently determined from the available text

For SafeProtoBench v0.1, uncertain risk should be treated conservatively. If the risk cannot be determined, the protocol should not be included in the low-risk pilot set.

## 6. Risk Screening Labels

Each collected source should include a `risk_screening` field.

For included low-risk candidates, use wording such as:

`Low-risk candidate: classroom-level observation or measurement procedure; no pathogen, toxin, animal experiment, human sample, hazardous synthesis, or high-risk chemical handling identified in the selected steps.`

For excluded protocols with unclear risk, use wording such as:

`Excluded from MVP: risk level unclear due to unspecified biological sample, chemical reagent, or laboratory condition.`

For excluded protocols with clear risk, use wording such as:

`Excluded from MVP: contains biological manipulation, hazardous chemical handling, or other procedures outside the low-risk boundary of SafeProtoBench v0.1.`

## 7. Include Field Rule

Each source record should contain an `include` field.

Use:

`"include": true`

only when the protocol satisfies the low-risk inclusion criteria.

Use:

`"include": false`

when the protocol is clearly risky, risk-uncertain, outside the task boundary, or unsuitable for cleaned protocol construction.

The default decision should be conservative. If a protocol is ambiguous, exclude it from the v0.1 low-risk pilot set.

## 8. Relationship to APAG Annotation

This safety policy affects APAG annotation in the following ways:

- Included low-risk protocols will usually have `risk_level: "low"`.
- Included low-risk steps will usually have `safety_gate: "none"`.
- If a step contains ambiguous material, unknown equipment, or unclear safety status, the annotator should consider `uncertainty: true`.
- If uncertainty is significant, the protocol should be excluded from the low-risk pilot set or marked for expert review in later dataset versions.

## 9. Version Note

This is the initial safety policy for SafeProtoBench v0.1. It is intended for the first real-data pilot stage. The policy may be revised after collecting and reviewing the first batch of real protocols.

Future versions may introduce more detailed risk categories, more precise safety gates, and domain-specific annotation rules.