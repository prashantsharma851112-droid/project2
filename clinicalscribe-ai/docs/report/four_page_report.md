# ClinicalScribe AI — Four-Page Technical Report (Scaffold)

> **Status:** Phase 1 scaffold only. No datasets have been audited, no baselines run, and no models trained yet.

## Page 1: Problem Statement, Constraints & Model Selection
- Compulsory tasks overview (English + Hindi Devanagari clinical workflows)
- Hardware & deployment constraints (`<= 8 GB` GPU training VRAM, quantized offline CPU inference)
- Model selection rationale (`Qwen/Qwen2.5-1.5B-Instruct` at ~1.54B vs preferred 1.5B threshold and 3B cap; `Qwen/Qwen2.5-0.5B-Instruct` fallback; `Qwen/Qwen2.5-7B-Instruct` 4-bit NF4 Baseline B)

## Page 2: Dataset Provenance, Auditing, Cleaning & Contamination Control
- MeDAL & MTSamples original source, dataset licence, and underlying content usage terms (*Phase 2*)
- Schema normalization, exact/near-duplicate removal, and train/eval contamination verification (*Phase 3*)
- Design of the independent 100-item Indian clinical abbreviation test set & 20–30 adversarial prompts

## Page 3: Baselines, QLoRA Training & Quantization
- Non-LLM abbreviation baseline design (*Phase 4*)
- Zero-shot 1.5B and zero-shot 7B (4-bit NF4) baselines
- QLoRA 4-bit training setup, peak VRAM observations, and quantized export

## Page 4: Quantitative Results, Safety Analysis & Offline CPU Benchmarks
- Task 1 & Task 2 comparison across all 3 baselines and fine-tuned model
- 100-item Indian clinical abbreviation test results
- Hallucination, omission, and adversarial prompt failure analysis
- Offline CPU latency/throughput measurements and limitations
