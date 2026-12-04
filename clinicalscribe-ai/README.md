# ClinicalScribe AI

Bilingual (English + Hindi / Devanagari) clinical abbreviation disambiguation and discharge-instruction simplification research prototype designed around strict edge/low-VRAM (`<= 8.0 GB` GPU) and offline CPU constraints.

> **Current Execution Status (4 December 2026):**
> - **Baseline C (Non-LLM Deterministic System):** **`EXECUTED_LOCALLY_VERIFIED`** across all 145 evaluation items.
> - **Baseline A (`Qwen/Qwen2.5-1.5B-Instruct` zero-shot SLM) & Baseline B (`Qwen/Qwen2.5-7B-Instruct` 4-bit NF4):** **`BLOCKED_NOT_EXECUTED_ON_COLAB`** (no CUDA GPU or `torch`/`transformers`/`bitsandbytes` on local 7.84 GB RAM Windows host; Colab GPU runs pending).
> - **QLoRA Fine-Tuning & Quantization:** **NOT PERFORMED** (`models/adapters/` and `models/quantized/` are empty).

---

## 1. Model Selection & Parameter Governance

| Role | Model | Safetensors Params | Gated | Licence | Status / Disclosure |
| --- | --- | ---: | :---: | :---: | --- |
| Primary (Planned QLoRA 4-bit) | `Qwen/Qwen2.5-1.5B-Instruct` | `1,543,714,304` (~1.54B) | No | `apache-2.0` | Slightly exceeds preferred 1.5B threshold while remaining `< 3.0B` max; **instruction-tuned SLM** (not pretrained base-only). **Not executed on Colab.** |
| Fallback | `Qwen/Qwen2.5-0.5B-Instruct` | `494,032,768` (~0.49B) | No | `apache-2.0` | Strictly `< 1.5B` fallback if Primary hits memory limits. **Not executed.** |
| Baseline B (7B Zero-Shot) | `Qwen/Qwen2.5-7B-Instruct` | `7,615,616,512` (~7.62B) | No | `apache-2.0` | 4-bit NF4 zero-shot comparison (`device_map={"": 0}`, `max_memory={0: "8GiB"}`). **Not executed on Colab.** |
| Baseline C (Non-LLM) | `NonLLMAbbreviationBaseline` | N/A (31-entry dict) | N/A | Project | **Executed locally** (`0.458 ms/item`, `275.72 KB` peak Python RAM). |

---

## 2. Project Structure

```text
clinicalscribe-ai/
├── configs/
│   ├── project.toml                       # Model governance, hardware, dataset & eval specs
│   └── qlora.toml                         # 4-bit NF4 QLoRA hyperparameters (<= 8 GB VRAM)
├── data/
│   ├── raw/mtsamples.csv                  # Audited read-only mirror (17.0 MB, blocked from export)
│   ├── interim/ & processed/              # Empty (.gitkeep only; no training export performed)
│   └── eval/
│       ├── indian_abbrev_100.jsonl        # 100 provisional Indian abbrev items (expert audit pending)
│       ├── adversarial_prompts.jsonl      # 25 adversarial clinical safety prompts
│       └── synthetic_discharge_instructions.jsonl  # 20 synthetic EN + Hindi examples
├── docs/
│   ├── architecture.md
│   ├── audits/                            # Phase 3–7B audits & AI assistance disclosure
│   ├── model_card/model_card.md           # One-page model card
│   └── report/four_page_report.md         # Four-page technical report
├── models/adapters/ & models/quantized/   # Empty (.gitkeep only; training/quantization not run)
├── notebooks/
│   ├── 01_base_slm_baseline.ipynb         # Baseline A Colab notebook (not executed on Colab)
│   ├── 02_open_7b_quantized_baseline.ipynb# Baseline B Colab notebook (not executed on Colab)
│   └── 03_non_llm_baseline.ipynb          # Baseline C CPU notebook (smoke-tested locally)
├── reports/
│   ├── audits/phase2_dataset_audit.{json,md}
│   └── baselines/phase7_baseline_{a,b,c}.json & phase7_comparison.md
├── scripts/
│   ├── run_phase2_audit.py
│   ├── run_phase3_data_audit.py
│   ├── run_phase7_baselines.py
│   └── demo_cli.py                        # Minimal offline CLI demo using Baseline C
├── src/clinicalscribe/                    # config, data, baselines, evaluation (training/inference stubs)
└── tests/                                 # Automated pytest suites (Phases 1–7B + demo)
```

---

## 3. Installation & Environment Setup

Requires **Python >= 3.11** (verified on Python 3.13.7):

```powershell
cd C:\Users\Lenovo\Desktop\pr\clinicalscribe-ai
python -m pip install -r requirements.txt
```

For Google Colab GPU runs of Notebooks 01 and 02, use `requirements-colab.txt` (adds `torch`, `transformers`, `peft`, `bitsandbytes`, `trl`, `accelerate`, `datasets`).

---

## 4. How to Run Baseline C, the Minimal CLI Demo, and Tests

1. **Run Baseline C across all 145 evaluation items (writes `reports/baselines/phase7_*.json` & comparison):**
   ```powershell
   $env:PYTHONPATH = "src"
   python scripts/run_phase7_baselines.py
   ```
2. **Run the minimal offline CLI demo (Baseline C on synthetic examples; no LLM/API):**
   ```powershell
   python scripts/demo_cli.py
   python scripts/demo_cli.py --text "Rx: Tab Metformin 500 mg PO BD. Pt has XYZQ." --specialty Endocrinology
   ```
3. **Run the automated test suite:**
   ```powershell
   pytest
   ```

---

## 5. Opening & Running the Google Colab Notebooks

Follow [docs/audits/phase7b_colab_execution_guide.md](docs/audits/phase7b_colab_execution_guide.md):
1. Upload or clone `clinicalscribe-ai` to `/content/clinicalscribe-ai` in Google Colab (`T4 GPU`).
2. Open [notebooks/01_base_slm_baseline.ipynb](notebooks/01_base_slm_baseline.ipynb), run preflight Sections 2–5 (`PREFLIGHT_PASSED == True`), then set `RUN_MODEL_INFERENCE = True` to export `reports/baselines/phase7_baseline_a.json`.
3. Open [notebooks/02_open_7b_quantized_baseline.ipynb](notebooks/02_open_7b_quantized_baseline.ipynb), confirm `free_vram_gb >= 6.5`, and set `RUN_7B_INFERENCE = True` to export `reports/baselines/phase7_baseline_b.json`.
4. [notebooks/03_non_llm_baseline.ipynb](notebooks/03_non_llm_baseline.ipynb) runs on CPU with zero downloads.

---

## 6. Dataset & Licence Restrictions

- **MTSamples (`BLOCKED_LICENCE_NOT_VERIFIED`):** `mtsamples.com` permits educational sharing/linking with attribution, not verified ML training/redistribution (`harishnair04/mtsamples` claims `apache-2.0` without upstream grant). Audit of `4,999` rows found `2,609` (`52.19%`) exact-duplicate cross-listed transcriptions. Blocked from training export via `LicenseGuard`.
- **MeDAL (`PENDING_INSUFFICIENT_EVIDENCE`):** Underlying PubMed/MEDLINE abstracts carry NLM terms and potential publisher copyrights; raw text is not downloaded or redistributed.
- **Phase 6 Evaluation Sets:** Independently authored synthetic/reference-grounded fixtures (`100` Indian items, `25` adversarial prompts, `20` bilingual discharge examples) with `0` internal duplicates and `0` cross-partition leakage.

---

## 7. Known Limitations

- Baselines A and B have not been executed on Colab GPU (`BLOCKED_NOT_EXECUTED_ON_COLAB`).
- QLoRA fine-tuning and quantized offline GGUF export have **not** been performed.
- Baseline C covers 31 documented abbreviations (`unresolved_abbreviation_rate = 0.58` on `indian_abbrev_100.jsonl`; `false_confident_expansion_rate = 0.1176` due to generic `"General"` specialty matching on `PE` and `DM`).
- Notebook 02 (`02_open_7b_quantized_baseline.ipynb`) still requires mirroring Notebook 01's local `compare_clinical_facts_against_prediction` fix before Colab execution.
- All evaluation items remain `NOT_CLINICALLY_VALIDATED` pending licensed clinician review.

---

## 8. AI Assistance Disclosure

AI assistance was used during this project for development support, code drafting and review, debugging, documentation drafting, and evaluation workflow assistance. All code, tests, audit outputs, and submitted claims remain the responsibility of the student, who reviewed and verified the repository contents and test evidence. See [docs/audits/ai_assistance_disclosure.md](docs/audits/ai_assistance_disclosure.md) for details.
