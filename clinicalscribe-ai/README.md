# ClinicalScribe AI

Bilingual (English + Hindi / Devanagari) clinical abbreviation disambiguation and clinical note structuring under strict edge/low-VRAM (`<= 8 GB` GPU) and offline CPU inference constraints.

## Model Selection & Parameter Governance

| Role | Model | Safetensors Params | Gated | License | Notes |
| --- | --- | ---: | :---: | :---: | --- |
| Primary (Fine-tuned via QLoRA 4-bit) | `Qwen/Qwen2.5-1.5B-Instruct` | `1,543,714,304` (~1.54B) | No | `apache-2.0` | **Mandatory disclosure:** ~1.54B actual parameters slightly exceeds the preferred 1.5B threshold while remaining well below the 3.0B maximum. |
| Fallback | `Qwen/Qwen2.5-0.5B-Instruct` | `494,032,768` (~0.49B) | No | `apache-2.0` | Strictly `< 1.5B`; used if memory or training fails on Primary. |
| Baseline B (7B–14B Zero-shot) | `Qwen/Qwen2.5-7B-Instruct` | `7,615,616,512` (~7.62B) | No | `apache-2.0` | Evaluated zero-shot in 4-bit NF4 on Google Colab T4. |

## Project Structure

```text
clinicalscribe-ai/
├── configs/
│   ├── project.toml          # Model governance, hardware, dataset, and compliance specs
│   └── qlora.toml            # 4-bit NF4 QLoRA hyperparameters (<= 8 GB VRAM)
├── data/
│   ├── raw/                  # Raw downloaded dataset snapshots (gitignored)
│   ├── interim/              # Audited & deduplicated intermediate artifacts (gitignored)
│   ├── processed/            # Clean train/val/test splits (gitignored)
│   └── eval/                 # Independent 100-item Indian clinical abbrev set & adversarial prompts
├── docs/
│   ├── architecture.md       # System & data pipeline architecture
│   ├── model_card/           # One-page model card scaffold
│   └── report/               # Four-page technical report scaffold
├── models/
│   ├── adapters/             # Saved QLoRA adapters (gitignored)
│   └── quantized/            # Quantized offline inference artifacts (gitignored)
├── notebooks/                # Three Google Colab notebooks (prepared in Phase 5)
├── reports/
│   ├── audits/               # Dataset provenance, licence, schema & duplicate audits
│   ├── benchmarks/           # CPU latency, VRAM, hallucination & omission benchmarks
│   └── figures/              # Report charts
├── scripts/                  # CLI entrypoints for Phases 2–4
├── src/clinicalscribe/       # Core Python package
└── tests/                    # Automated verification tests
```

## Compliance Checklist

- [ ] Both compulsory clinical NLP tasks implemented and evaluated
- [ ] Independent 100-item Indian clinical abbreviation test set
- [ ] Three baselines (non-LLM abbreviation baseline + zero-shot `Qwen2.5-1.5B-Instruct` + zero-shot `Qwen2.5-7B-Instruct`)
- [ ] 20–30 adversarial prompts
- [ ] Hallucination and omission measurements
- [ ] `<= 8 GB` GPU training memory verified
- [ ] Quantized final model + offline CPU inference + CPU speed benchmarks
- [ ] Four-page technical report & one-page model card completed with real observed results

## Execution Phases

1. **Phase 1 (Complete pending sign-off):** Project directory and complete structure.
2. **Phase 2:** Dataset verification & audit (MeDAL and MTSamples provenance, license, underlying content terms, schema, record count, duplicate count).
3. **Phase 3:** Reproducible data cleaning, duplicate detection, and contamination checks.
4. **Phase 4:** Non-LLM abbreviation baseline.
5. **Phase 5:** Three Google Colab notebooks.
