# Phase 5 Audit — Google Colab Baseline Notebooks Preparation

> **Execution Status:** Prepared and locally validated on synthetic fixtures only. **None of the LLM notebooks have been executed on Google Colab yet**, and **no model weights or restricted datasets were downloaded**.

## 1. Prepared Notebooks

| Notebook | Baseline | Candidate Model(s) | Colab Runtime Target | Requires Colab GPU Execution? |
| --- | --- | --- | --- | --- |
| [`notebooks/01_base_slm_baseline.ipynb`](../../notebooks/01_base_slm_baseline.ipynb) | Baseline A (Zero-Shot Base SLM) | `Qwen/Qwen2.5-1.5B-Instruct` (~1.54B), fallback `Qwen/Qwen2.5-0.5B-Instruct` (~0.49B) | `<= 8 GB` GPU (or CPU fallback) | Yes — weight download & `RUN_MODEL_INFERENCE=True` cell |
| [`notebooks/02_open_7b_quantized_baseline.ipynb`](../../notebooks/02_open_7b_quantized_baseline.ipynb) | Baseline B (Zero-Shot Open 7B NF4) | `Qwen/Qwen2.5-7B-Instruct` (~7.62B, 4-bit NF4) | Google Colab T4 GPU (`>= 6.5 GB` free VRAM) | Yes — weight download & `RUN_7B_INFERENCE=True` cell |
| [`notebooks/03_non_llm_baseline.ipynb`](../../notebooks/03_non_llm_baseline.ipynb) | Baseline C (Non-LLM) | Phase 4 `NonLLMAbbreviationBaseline` (`AbbreviationDictionary` + `ContextResolver` + `ClinicalRuleEngine`) | CPU (Colab or local Python) | Optional — executes 100% locally on CPU |

## 2. Mandatory Safeguards Embedded in All Three Notebooks

1. **10-Section Reproducible Structure:** Purpose/scope, environment/dependency checks, model/source provenance, dataset licence gate, synthetic non-PII smoke fixture, reproducible inference/evaluation functions, clinical safety checks, runtime/memory profiling, unpopulated results table template (`*TBD*`), and Colab execution instructions.
2. **Licence & Provenance Enforcement:** Every notebook executes `LicenseGuard` to confirm `mtsamples` (`BLOCKED_LICENCE_NOT_VERIFIED`) and `medal` (`PENDING_INSUFFICIENT_EVIDENCE`) cannot be exported or used for training without upstream clearance.
3. **Evaluation Isolation:** Uses `EvaluationSuiteRegistry` to isolate `development`, `validation`, `indian_abbrev_100` (not finalized), and `adversarial_prompts`, without fabricating the 100-item Indian clinical abbreviation set.
4. **Clinical Safety:** Preserves original text verbatim, verifies numeric dosages/regimens/routes/frequencies remain untouched (`extract_clinical_facts`), flags ambiguity (`AMBIGUOUS — CLINICIAN REVIEW REQUIRED`), and enforces non-diagnostic/non-prescriptive instructions.

## 3. Colab Cells Requiring Remote GPU Execution

- In `01_base_slm_baseline.ipynb`: **Code Cell 6** (last code cell with `RUN_MODEL_INFERENCE = True`) requires `torch`, `transformers`, and `bitsandbytes`/`accelerate` on Colab GPU (or local CPU after caching weights) to run `load_base_slm()` and `run_zero_shot_inference()`.
- In `02_open_7b_quantized_baseline.ipynb`: **Code Cell 5** (last code cell with `RUN_7B_INFERENCE = True`) requires a Colab T4 GPU (`free_vram_gb >= 6.5`) plus `torch`, `transformers`, and `bitsandbytes` to run `load_7b_nf4_safely()` and `evaluate_7b_sample()`.
- In `03_non_llm_baseline.ipynb`: All code cells run locally on CPU with zero GPU or model weight downloads.
