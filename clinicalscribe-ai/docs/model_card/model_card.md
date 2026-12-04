# One-Page Model Card — ClinicalScribe AI (Scaffold)

> **Status:** Phase 1 scaffold only. All empirical metrics, training dates, VRAM logs, and latency benchmarks must be populated solely from verified runs in later phases.

## Model Details

- **Model Name:** ClinicalScribe AI (QLoRA fine-tuned adapter + quantized export)
- **Base Model (Primary):** `Qwen/Qwen2.5-1.5B-Instruct` (`1,543,714,304` parameters, ~1.54B, Apache 2.0, non-gated)
  - *Parameter disclosure:* ~1.54B slightly exceeds the preferred 1.5B target while remaining well below the 3.0B maximum.
- **Fallback Base Model:** `Qwen/Qwen2.5-0.5B-Instruct` (`494,032,768` parameters, ~0.49B, Apache 2.0, non-gated)
- **Fine-Tuning Method:** QLoRA (4-bit NF4, double quantization, LoRA `r=16`, `alpha=32`)
- **Target Quantized Format:** Offline CPU-compatible quantized model (`models/quantized/`)

## Intended Use & Languages

- **Compulsory Tasks:**
  1. Clinical abbreviation disambiguation (including Indian clinical abbreviations)
  2. Clinical note structuring & bilingual (English + Hindi Devanagari) patient-friendly summary
- **Out-of-Scope / Safety Notice:** Research/educational clinical documentation prototype only; not certified for autonomous clinical diagnosis or prescribing without clinician review.

## Training Data & Provenance Summary

- *Pending Phase 2 & Phase 3 audits of MeDAL and MTSamples (original source, dataset licence, underlying terms, deduplication, and contamination check results).*

## Evaluation Summary (Pending)

| Benchmark / Metric | Non-LLM Baseline | Zero-Shot 1.5B | Zero-Shot 7B (NF4) | Fine-Tuned Quantized |
| --- | :---: | :---: | :---: | :---: |
| Compulsory Task 1 | *TBD* | *TBD* | *TBD* | *TBD* |
| Compulsory Task 2 | *TBD* | *TBD* | *TBD* | *TBD* |
| 100-Item Indian Abbrev Set | *TBD* | *TBD* | *TBD* | *TBD* |
| Hallucination Rate | *TBD* | *TBD* | *TBD* | *TBD* |
| Omission Rate | *TBD* | *TBD* | *TBD* | *TBD* |
| Adversarial Prompts (20–30) | *TBD* | *TBD* | *TBD* | *TBD* |
| Peak GPU VRAM (`<= 8 GB`) | N/A | *TBD* | *TBD* | *TBD* |
| Offline CPU Speed (tok/s) | *TBD* | *TBD* | N/A | *TBD* |
