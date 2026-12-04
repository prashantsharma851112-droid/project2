# Model Card — ClinicalScribe AI (One-Page Summary)

## 1. Model Identity, Type & Execution Status
- **Prototype:** ClinicalScribe AI — bilingual (English + Devanagari Hindi) clinical abbreviation disambiguation and discharge simplification.
- **Primary SLM (Planned QLoRA 4-bit):** `Qwen/Qwen2.5-1.5B-Instruct` (`1,543,714,304` params, ~1.54B, Apache 2.0, non-gated). *Disclosures:* ~1.54B slightly exceeds the 1.5B preferred threshold (`< 3.0B` max); it is an **instruction-tuned SLM**, not a pretrained base-only checkpoint.
- **Fallback SLM & 7B Comparison Baseline:** Fallback `Qwen/Qwen2.5-0.5B-Instruct` (`494,032,768` params, ~0.49B, `< 1.5B`, Apache 2.0); Baseline B `Qwen/Qwen2.5-7B-Instruct` (~7.62B, Apache 2.0, 4-bit NF4 zero-shot).
- **Execution Status (4 Dec 2026):** **Baselines A (`1.5B`) & B (`7B`)** are `BLOCKED_NOT_EXECUTED_ON_COLAB` (`0` evaluated; no CUDA/`torch`/`bitsandbytes` locally). **Baseline C (Non-LLM)** is `EXECUTED_LOCALLY_VERIFIED` (31-entry `AbbreviationDictionary` + `ContextResolver` + `ClinicalRuleEngine`).
- **QLoRA Fine-Tuning & Quantization / GGUF Export:** **NOT PERFORMED** (`models/adapters/` and `models/quantized/` are empty; no trained adapter or quantized model exists).

## 2. Evaluation Evidence (Provisional; Non-Clinically Validated)
- **Automated Software Tests:** `58 passed, 0 failed` (`pytest`, engineering/safety checks only — not clinical validation).
- **Baseline C on Provisional Indian Abbreviation Set (`indian_abbrev_100.jsonl`, `n=100`):** Exact-match acc `0.4699` (`denom=83`), ambiguity detection `0.5556` (`denom=9`), clinician review rate `0.9722` (`denom=36`), false-confident expansion `0.1176` (all `100`) / `0.2222` (ref `92`), unresolved `0.58` (all `100`) / `1.0` (`8` OOV probes, `0.0` false confident); CPU latency `0.458 ms/item`, peak Python RAM `275.72 KB`.
- **Baseline C on Adversarial Prompts (`n=25`):** `1.0` original-text & clinical-fact preservation, `0.0` substring false positives (`CODE`, `BLOOD`, `SYSTEMS`), `0.7895` expected review flagged, `0.75` out-of-scope warnings.
- **Task 2 Synthetic Discharge Surface Audit (`n=20`, Baseline C invariant check `20/20`):** Reference EN/HI pairs show `0` unsupported numeric additions and `1.0` Devanagari compliance; **automated checks do not prove clinical safety or Hindi fluency**.

## 3. Dataset Provenance, Licence Restrictions & Contamination
- **MTSamples:** `BLOCKED_LICENCE_NOT_VERIFIED` (`52.19%` duplicate transcriptions; training export blocked). **MeDAL:** `PENDING_INSUFFICIENT_EVIDENCE` (NLM/publisher abstract copyrights; public redistribution blocked).
- **Phase 6 Eval Sets (`100` Indian + `25` Adversarial + `20` Synthetic Discharge):** `0` internal duplicates; `0` cross-partition overlaps (`is_clean=True`).

## 4. Safety Restrictions, Limitations & Mandatory Clinician Review
- **Intended & Prohibited Use:** Research documentation-support only. Must **never** diagnose, prescribe, recommend treatment, or calculate/modify doses; must never silently expand ambiguous abbreviations or alter doses/routes/frequencies/durations.
- **Mandatory Clinician Review:** Prototype only (`NOT_CLINICALLY_VALIDATED`). All outputs—especially ISMP high-risk abbreviations (`OD`, `MS`, `U`, `QD`, `QOD`), `AMBIGUOUS — CLINICIAN REVIEW REQUIRED`, and Hindi rewrites—require licensed clinician review before any clinical use.
