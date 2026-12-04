# Phase 7 Execution & Measurement Report

## 1. Environment & Execution Scope

- **Host CPU:** `Intel64 Family 6 Model 142 Stepping 12, GenuineIntel` (`4` logical cores)
- **System RAM:** `7.84 GB` total / `1.16 GB` available
- **CUDA / GPU:** `cuda_available=False` (`nvidia-smi` absent)
- **Restricted Datasets:** `mtsamples=BLOCKED_LICENCE_NOT_VERIFIED`, `medal=PENDING_INSUFFICIENT_EVIDENCE` (untouched)
- **Partition Isolation (`EvaluationSuiteRegistry`):** `is_clean=True`

## 2. Executed vs. Blocked Baselines

1. **Baseline C (`phase7_baseline_c.json`):** **EXECUTED** across all 100 provisional Indian items, 25 adversarial prompts, and 20 synthetic Task 2 examples using the Phase 4 `NonLLMAbbreviationBaseline` (31-entry dictionary). Notice that `unresolved_abbreviation_rate = 0.58` reflects the intentional 31-entry dictionary boundary on out-of-dictionary Indian OPD/IPD acronyms (such as `GRBS`, `ATT`, `LSCS`, `DKA`), while maintaining `false_confident_expansion_rate = 0.1176` and `correct_clinician_review_rate = 0.9722`.
2. **Baseline A (`phase7_baseline_a.json`):** **BLOCKED LOCALLY** — requires executing `notebooks/01_base_slm_baseline.ipynb` in Google Colab (with `torch`, `transformers`, `bitsandbytes`) and setting `RUN_MODEL_INFERENCE = True`. Also explicitly documented as a zero-shot **instruction-tuned SLM**, not a pretrained base-only model.
3. **Baseline B (`phase7_baseline_b.json`):** **BLOCKED LOCALLY** — requires Google Colab GPU with `torch`, `transformers`, and `bitsandbytes` (`Qwen/Qwen2.5-7B-Instruct` 4-bit NF4). Note also that 4-bit NF4 7B weights + KV cache (~5–6 GB) fit on a 15 GB Colab T4 but sit close to an 8 GB VRAM ceiling; the notebook pre-load guard will record actual T4 VRAM or abort safely if `< 6.5 GB` free or `> 8 GB` policy enforcement rejects it.
