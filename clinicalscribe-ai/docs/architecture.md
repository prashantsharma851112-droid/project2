# ClinicalScribe AI Architecture

## 1. Design Principles

- **Strict VRAM Budget (`<= 8 GB`):** Training uses 4-bit NF4 QLoRA (`bitsandbytes`) with double quantization, gradient checkpointing, and `paged_adamw_8bit`.
- **Model Governance:** `Qwen/Qwen2.5-1.5B-Instruct` (`1,543,714,304` parameters, ~1.54B) is selected as Primary; this slightly exceeds the preferred 1.5B threshold while remaining well below the 3.0B maximum. `Qwen/Qwen2.5-0.5B-Instruct` (`494,032,768` parameters, ~0.49B) serves as the strictly `< 1.5B` fallback.
- **Provenance First:** Hugging Face mirror metadata is never assumed to govern original underlying clinical text. MeDAL and MTSamples undergo explicit source, licence, schema, and duplication audits before any cleaning or training.
- **Safety & Faithfulness:** Evaluation explicitly tracks hallucination rate, omission rate, and 20–30 adversarial clinical prompts alongside an independent 100-item Indian clinical abbreviation test set.
- **Offline Deployment:** Final LoRA weights are merged and quantized (e.g., GGUF `Q4_K_M`) for offline CPU execution with measured tokens/sec and end-to-end latency.

## 2. Package Layout

- `clinicalscribe.config` — Validated TOML configuration loaders (`project.toml`, `qlora.toml`).
- `clinicalscribe.data` — Dataset provenance auditing, schema normalization, exact/near deduplication, and train/eval contamination checks.
- `clinicalscribe.baselines` — Non-LLM dictionary/context-scoring abbreviation disambiguation baseline and zero-shot LLM baseline wrappers.
- `clinicalscribe.training` — QLoRA training setup and OOM fallback orchestration.
- `clinicalscribe.evaluation` — Accuracy, macro-F1, Indian abbreviation suite, hallucination/omission scoring, and adversarial robustness tests.
- `clinicalscribe.inference` — Offline quantized CPU runner and latency profiler.
