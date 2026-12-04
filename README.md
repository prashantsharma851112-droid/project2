# ClinicalScribe AI

Repository root for **ClinicalScribe AI**, a bilingual (English + Devanagari Hindi) clinical abbreviation disambiguation and discharge-instruction simplification research prototype.

> **Research & Safety Notice:** ClinicalScribe AI is a **documentation-support research prototype**, not a clinical decision-making, diagnostic, or prescribing system (`NOT_CLINICALLY_VALIDATED`). No trained model weights, LoRA adapters, or quantized model exports exist in this repository.

---

## Project Directory & Documentation

All project code, configuration, evaluation datasets, notebooks, tests, and audit reports live inside **`clinicalscribe-ai/`**:

- **Full Project README:** [clinicalscribe-ai/README.md](clinicalscribe-ai/README.md)
- **Technical Report (3 A4 pages, max 4):** [clinicalscribe-ai/docs/report/four_page_report.md](clinicalscribe-ai/docs/report/four_page_report.md)
- **Model Card (1 A4 page):** [clinicalscribe-ai/docs/model_card/model_card.md](clinicalscribe-ai/docs/model_card/model_card.md)
- **Baseline Comparison:** [clinicalscribe-ai/reports/baselines/phase7_comparison.md](clinicalscribe-ai/reports/baselines/phase7_comparison.md)
- **Colab Execution Guide:** [clinicalscribe-ai/docs/audits/phase7b_colab_execution_guide.md](clinicalscribe-ai/docs/audits/phase7b_colab_execution_guide.md)
- **AI Assistance Disclosure:** [clinicalscribe-ai/docs/audits/ai_assistance_disclosure.md](clinicalscribe-ai/docs/audits/ai_assistance_disclosure.md)

---

## Current Execution Status (4 December 2026)

- **Baseline C (Non-LLM Deterministic System):** **Executed locally** (`EXECUTED_LOCALLY_VERIFIED` across 100 provisional Indian abbreviation items, 25 adversarial prompts, and 20 synthetic discharge instructions).
- **Baseline A (`Qwen/Qwen2.5-1.5B-Instruct` zero-shot SLM) & Baseline B (`Qwen/Qwen2.5-7B-Instruct` 4-bit NF4):** **Not executed** (`BLOCKED_NOT_EXECUTED_ON_COLAB`; no CUDA GPU or `torch`/`transformers`/`bitsandbytes` in the local environment).
- **QLoRA Training & Quantization:** **Not performed** (no fine-tuned adapter or quantized GGUF model exists; `mtsamples` training rights are `BLOCKED_LICENCE_NOT_VERIFIED` and `medal` is `PENDING_INSUFFICIENT_EVIDENCE`).

---

## Quickstart (Non-LLM Baseline C Demo & Tests)

Run commands from inside **`clinicalscribe-ai/`**:

```powershell
cd clinicalscribe-ai
python -m pip install -r requirements.txt

# Run the minimal offline CLI demo (Baseline C on synthetic examples)
python scripts/demo_cli.py

# Run the full automated test suite (58 tests covering engineering & safety checks)
pytest
```
