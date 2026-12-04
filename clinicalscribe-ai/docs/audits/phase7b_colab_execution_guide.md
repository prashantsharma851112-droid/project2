# Phase 7B — Google Colab Execution Guide (Baselines A & B)

> **Scope & Safety Notice:** This guide covers **zero-shot inference and evaluation only** for Baseline A (`Qwen/Qwen2.5-1.5B-Instruct`) and Baseline B (`Qwen/Qwen2.5-7B-Instruct` 4-bit NF4). **No fine-tuning, QLoRA, MTSamples, MeDAL, external AI APIs, or real patient data are permitted.**

---

## 1. Prerequisites & Colab Runtime Setup

1. **Upload / Sync Project to Colab:**
   - Upload `clinicalscribe-ai` (or mount Google Drive containing it) so `/content/clinicalscribe-ai` holds `src/`, `configs/`, `data/eval/`, `notebooks/`, and `requirements-colab.txt`.
2. **Select GPU Runtime:**
   - In Google Colab: `Runtime -> Change runtime type -> Hardware accelerator: T4 GPU` (15 GB VRAM).
3. **Install Dependencies inside Colab Cell 1:**
   ```python
   !pip install -q -r /content/clinicalscribe-ai/requirements-colab.txt
   ```
   - Verify `torch`, `transformers`, `accelerate`, and `bitsandbytes` report `installed` and `CUDA available: True`.

---

## 2. Recommended Notebook Execution Order

1. **`notebooks/03_non_llm_baseline.ipynb` (Baseline C — Optional Colab Sanity Check):** Already executed locally; runs on CPU in milliseconds.
2. **`notebooks/01_base_slm_baseline.ipynb` (Baseline A — Zero-Shot Instruction-Tuned SLM):**
   - Primary: `Qwen/Qwen2.5-1.5B-Instruct` (`1,543,714,304` params, ~1.54B, Apache 2.0).
   - Fallback: Set `USE_FALLBACK = True` (`Qwen/Qwen2.5-0.5B-Instruct`, ~0.49B) **only** if Primary exceeds memory limits.
   - Clearly labelled as a **zero-shot instruction-tuned SLM**, NOT a pretrained base-only model.
   - **Step-by-step execution:**
     1. Run Sections 2–5 to confirm `CUDA`, `LicenseGuard` (`mtsamples` and `medal` blocked), and partition isolation (`is_clean=True`).
     2. In Section 6–8 code cell, set `RUN_MODEL_INFERENCE = True` (`OFFLINE_ONLY = False` on first run) to cache weights, record `model_revision`, `load_time_s`, precision, and device.
     3. Verify the synthetic smoke test prints cleanly before full evaluation runs across `indian_abbrev_100.jsonl` (provisional pending expert audit), `adversarial_prompts.jsonl` (25 items), and `synthetic_discharge_instructions.jsonl` (20 items).
     4. Confirm export of `/content/clinicalscribe-ai/reports/baselines/phase7_baseline_a.json`.
     5. *(Optional Offline Verification)*: Set `OFFLINE_ONLY = True` and re-run to confirm `local_files_only=True` succeeds without network calls.
3. **`notebooks/02_open_7b_quantized_baseline.ipynb` (Baseline B — Open 7B 4-bit NF4):**
   - Model: `Qwen/Qwen2.5-7B-Instruct` (~7.62B, Apache 2.0, 4-bit NF4 via `bitsandbytes`).
   - **Strict Hardware & Ceiling Guards:**
     - Pre-load check requires `torch.cuda.is_available() == True` and `free_vram_gb >= 6.5`.
     - Model loading enforces `device_map={"": 0}` and `max_memory={0: "8GiB"}` (**never** silently falls back to CPU or another model).
     - Post-load and post-inference checks enforce `peak_vram_gb <= 8.0`; if exceeded, the notebook aborts loudly (`RuntimeError`).
   - **Step-by-step execution:**
     1. Run Section 2 to inspect `gpu_status` (`gpu`, `total_vram_gb`, `free_vram_gb`).
     2. Run Sections 3–5 to verify provenance and `LicenseGuard`.
     3. Set `RUN_7B_INFERENCE = True` to run smoke tests + full Phase 6 suites and export `/content/clinicalscribe-ai/reports/baselines/phase7_baseline_b.json`.

---

## 3. Expected Output Files & Exporting Back Locally

After running both notebooks on Colab, download or copy from Google Drive into `C:\Users\Lenovo\Desktop\pr\clinicalscribe-ai\reports\baselines\`:
- `reports/baselines/phase7_baseline_a.json`
- `reports/baselines/phase7_baseline_b.json`

In Colab, download directly via:
```python
from google.colab import files
files.download("/content/clinicalscribe-ai/reports/baselines/phase7_baseline_a.json")
files.download("/content/clinicalscribe-ai/reports/baselines/phase7_baseline_b.json")
```

---

## 4. Distinguishing a Blocked Run vs. a Successful Run

| Field in JSON | Blocked / Aborted Run | Successful Colab Run |
| --- | --- | --- |
| `execution_status` | `"BLOCKED_NOT_EXECUTED_ON_COLAB"` (or raised `RuntimeError` before export) | `"EXECUTED_ON_COLAB"` |
| `model_revision` | `null` | Exact Hugging Face commit SHA string |
| `measurements.evaluated_examples` | `0` (`skipped_examples=145`) | `145` (`100` Indian + `25` Adversarial + `20` Task 2) |
| `measurements.peak_vram_gb` | `null` | Measured float `<= 8.0` |

---

## 5. Troubleshooting

- **`bitsandbytes` CUDA error or version mismatch:** Restart Colab runtime (`Runtime -> Restart session`) after `pip install -r requirements-colab.txt` so CUDA shared libraries reload cleanly.
- **`OutOfMemoryError` or `peak_vram_gb > 8.0` on Baseline B:** Do **not** switch `device_map` to `"auto"` or CPU. Record the actual OOM/ceiling error honestly in `phase7_baseline_b.json` (or free residual GPU allocations by restarting the runtime before running Notebook B).
- **Baseline A memory pressure on constrained GPU:** Switch `USE_FALLBACK = True` (`Qwen/Qwen2.5-0.5B-Instruct`) and document the fallback trigger in the JSON report.
- **Hugging Face rate limit / offline test failure:** Ensure `OFFLINE_ONLY = False` on the first download in a fresh Colab runtime, then switch to `OFFLINE_ONLY = True` once cached in `~/.cache/huggingface/`.
