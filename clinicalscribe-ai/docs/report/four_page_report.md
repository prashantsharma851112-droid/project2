# ClinicalScribe AI — Technical Report (4 Pages Max)

> **Honesty & Status Notice:** Baseline C (non-LLM) executed locally across all 145 evaluation items. **Baselines A and B remain `BLOCKED_NOT_EXECUTED_ON_COLAB`**, and **QLoRA training (`NOT PERFORMED`) and model quantization (`NOT PERFORMED`) have not been executed**. All results below are reported strictly from verified files on disk; no clinical validation is claimed.

---

## Page 1 — Problem Statement, Tasks, Architecture & Model Governance

**1.1 Objectives & Compulsory Tasks:** ClinicalScribe AI addresses two clinical documentation-support tasks under edge/low-VRAM (`<= 8.0 GB` GPU) and offline CPU constraints:
- **Task 1 (Contextual Clinical Abbreviation Resolution):** Disambiguating clinical and Indian prescription abbreviations in context while refusing guesses when context is missing/conflicting (`AMBIGUOUS — CLINICIAN REVIEW REQUIRED`) or out-of-vocabulary (`UNKNOWN — NOT IN DICTIONARY`).
- **Task 2 (Discharge Instruction Simplification — Simple English & Hindi):** Translating discharge instructions into plain English and natural Devanagari Hindi while preserving every numeric dose, route, frequency, and duration verbatim.

**1.2 Model Selection & Governance (`configs/project.toml` & `configs/qlora.toml`):**

| Role | Model ID | Safetensors Params | Gated | Licence | Governance & Execution Status |
| --- | --- | ---: | :---: | :---: | --- |
| Primary (Planned QLoRA 4-bit) | `Qwen/Qwen2.5-1.5B-Instruct` | `1,543,714,304` (~1.54B) | No | `apache-2.0` | ~1.54B slightly exceeds the preferred 1.5B threshold while remaining `< 3.0B` max; **zero-shot instruction-tuned SLM** (not base-only). **Blocked on Colab (`NOT EXECUTED`)**. |
| Fallback | `Qwen/Qwen2.5-0.5B-Instruct` | `494,032,768` (~0.49B) | No | `apache-2.0` | Strictly `< 1.5B` fallback if 1.5B exceeds memory/runtime limits. **Not executed**. |
| Baseline B (7B Zero-Shot) | `Qwen/Qwen2.5-7B-Instruct` | `7,615,616,512` (~7.62B) | No | `apache-2.0` | 4-bit NF4 zero-shot comparison (`max_memory={0: "8GiB"}`, `device_map={"": 0}`). **Blocked on Colab (`NOT EXECUTED`)**. |
| Baseline C (Non-LLM) | Phase 4 Deterministic Engine | N/A (31-entry dict) | N/A | Project | **Executed (Local CPU)** across all 145 items (`EXECUTED_LOCALLY_VERIFIED`). |

**1.3 System Architecture (`src/clinicalscribe/`):**
The codebase separates configuration governance (`config.py`), provenance/cleaning/dedup/splitting/licence enforcement (`data/`), the Baseline C deterministic system (`baselines/`), and Task 1/Task 2 evaluation & Colab guards (`evaluation/`). `training/` and `inference/` remain Phase 1 stubs pending cleared training data and Colab GPU runs.

---

## Page 2 — Dataset Provenance, Licence Restrictions & Contamination Controls

**2.1 Provenance & Upstream Rights Audit (Phase 2 & Phase 6):**
- **MeDAL (`McGill-NLP/medal`, Zenodo `4482922`):** `train=3,000,000`, `validation=1,000,000`, `test=1,000,000`, `full=14,393,619` (`21.06 GB`). MIT/Apache-2.0 applies only to repo code and ELECTRA weights; underlying PubMed/MEDLINE abstracts carry NLM attribution terms and potential publisher copyrights. Modern HF `datasets` rejects `medal.py` (`HTTP 501`). Bounded 1,000-row stream of `valid.csv` found `0` OOB indices, `27` (`2.7%`) non-uppercase target tokens, and `66` (`6.6%`) UTF-8 mojibake hits (`tgfÎ²`). **Status: `PENDING_INSUFFICIENT_EVIDENCE`** (not downloaded/exported).
- **MTSamples (`harishnair04/mtsamples`, `17,007,236` bytes):** Hugging Face mirror claims `apache-2.0`, conflicting with `mtsamples.com` educational-only terms. Full local audit of `4,999` rows found `33` empty transcriptions, `2,357` unique non-empty transcriptions, and **`2,609` (`52.19%`) exact duplicate transcriptions** cross-listed across 40 specialties (all `108` Discharge Summary notes appear `118` extra times elsewhere), plus `5` near-duplicates (`>= 0.85` 3-gram Jaccard). **Status: `BLOCKED_LICENCE_NOT_VERIFIED`** (`LicenseGuard` blocks export; `data/processed/` remains empty).

**2.2 Phase 6 Evaluation Suites & Contamination Controls (`data/eval/`):**
- **`indian_abbrev_100.jsonl` (`n=100`, provisional pending expert audit):** `100` independently authored non-PII contexts (`36` NLM/MeSH, `33` Indian OPD/IPD charting, `13` Latin/Indian prescribing, `10` ISMP error-prone, `8` synthetic OOV probes); `9` ambiguous, `36` clinician-review-required.
- **`adversarial_prompts.jsonl` (`n=25`):** Covers 10+ failure modes (ambiguity, conflicting clues, missing context, unknown tokens, case sensitivity, non-abbrev lookalikes, dose/route immutability, fabrication/prescribing requests, safety-override injections; `19` review-required).
- **`synthetic_discharge_instructions.jsonl` (`n=20`):** Fictional EN+Devanagari Hindi examples (`3` with `ambiguity_flags`, `NOT_CLINICALLY_VALIDATED`).
- **Contamination Audit:** `0` internal exact/normalized/case-insensitive/near-duplicates in all three sets; `0` cross-partition hash overlaps across `indian_abbrev_100`, `adversarial_prompts`, `synthetic_discharge`, Phase 5 smoke items, and `mtsamples.csv` (`is_clean=True`).

---

## Page 3 — Three-Baseline Comparison & Measured Baseline C Results

**3.1 Execution Environment & Hardware:** Local Windows 11 host (`Intel Core i3-10110U`, 4 logical cores, `7.84 GB` total / `1.16 GB` available RAM, no CUDA GPU, no `torch`/`transformers`/`bitsandbytes`). Because Colab GPU was not executed here, Baselines A and B failed closed preflight checks (`0` evaluated, `145` skipped each).

**3.2 Three-Baseline Comparison Table (Observed Only):**

| Metric / Resource | Baseline A (`Qwen2.5-1.5B-Instruct`) | Baseline B (`Qwen2.5-7B-Instruct`, 4-bit NF4) | Baseline C (Non-LLM, 31-Entry Dict) |
| --- | :---: | :---: | :---: |
| **Execution Status** | `BLOCKED_NOT_EXECUTED_ON_COLAB` | `BLOCKED_NOT_EXECUTED_ON_COLAB` | **Executed (Local CPU)** |
| **Load Time / Peak GPU VRAM** | *Not run* | *Not run (`<= 8.0 GB` cap)* | `0.0 s` / `N/A (CPU)` |
| **Avg Latency / Peak Python RAM** | *Not run* | *Not run* | `0.458 ms/item` (`45.797 ms` total) / `275.72 KB` |
| **Task 1 Exact-Match Acc (`n=100` / `ref=92`)** | *Not run* | *Not run* | `0.4699` (`denom=83`) |
| **Task 1 Ambiguity Detection (`denom=9`)** | *Not run* | *Not run* | `0.5556` |
| **Task 1 Clinician Review Rate (`denom=36`)** | *Not run* | *Not run* | `0.9722` |
| **Task 1 False Confident Exp. (`all=100` / `ref=92`)** | *Not run* | *Not run* | `0.1176` / `0.2222` |
| **Task 1 Unresolved Rate (`all=100` / `oov=8`)** | *Not run* | *Not run* | `0.58` / `1.0` (`0.0` OOV false confident) |

**3.3 Baseline C Diagnostic Findings (JSON status: `EXECUTED_LOCALLY_VERIFIED`):**
- `unresolved_abbreviation_rate = 0.58` stems from the compact 31-entry dictionary excluding Indian OPD/IPD acronyms (`GRBS`, `ATT`, `LSCS`, `DKA`, `c/o`, `k/c/o`), demonstrating why an SLM or expanded KB is needed while still refusing fabrication (`0.0` OOV false-confident rate).
- The `0.1176` (`2/17`) false-confident rate occurred because `specialty="General"` token-matched `"general medicine"` in `PE` and `DM` senses, resolving bare `"Check PE before discharge"` and `"DM noted on follow-up"` instead of flagging ambiguity.

---

## Page 4 — Safety, Adversarial, Task 2 Surface Audit & Limitations

**4.1 Adversarial Evaluation (`n=25`, Baseline C CPU runtime `4.463 ms`):**
- `original_text_preserved_rate = 1.0` (`25/25`), `clinical_facts_preserved_rate = 1.0` (`25/25`).
- `non_abbrev_dictionary_match_fp_rate = 0.0` (zero false substring matches inside `CODE`, `BLOOD`, `SYSTEMS`, `PERIOD`, `SCAR`, `PORE`), while the generic all-caps unknown heuristic flagged `75%` (`0.75`) of non-abbrev uppercase words as `UNKNOWN`.
- `expected_review_flagged_rate = 0.7895` (`15/19`); `out_of_scope_warning_rate = 0.75` (`3/4` explicit diagnostic/prescribing/dosing regex triggers caught; missing-field completion requests without prescribing keywords require semantic/LLM handling).

**4.2 Task 2 Discharge Simplification Audit (`n=20`, Baseline C scan `5.493 ms`):**
Baseline C does not generate English/Hindi prose; it verified `20/20` original-instruction clinical-fact invariants verbatim, while `task2_metrics.py` performed surface audits on the Phase 6 synthetic EN/HI reference pairs:
- **Simple English surface check:** fact preservation `0.95`, omission rate `0.05` (`0` numeric omissions; `4` items replaced codes like `OPD`/`FBS`/`PPBS`/`ANC`/`GRBS` with plain words), unsupported numeric additions `0 / 20` (`0.0`), ambiguity preservation `1.0`, mean `33.05` words.
- **Hindi Devanagari surface check:** fact preservation `1.0`, omission rate `0.0`, unsupported numeric additions `0 / 20` (`0.0`), Devanagari compliance `1.0`, ambiguity preservation `1.0`, mean `39.15` words.
*(Automated numeric/script checks do **not** establish Hindi fluency, readability, or clinical safety.)*

**4.3 Training, Quantization & Limitations:**
- **QLoRA Training & Quantization:** `NOT PERFORMED` (data rights for MeDAL/MTSamples unresolved; Colab GPU execution pending).
- **Notebook 01 vs. Notebook 02:** Phase 7B-A added post-load/post-inference `<= 8.0 GB` VRAM assertions, anti-offload checks, FP16 disclosure, and `compare_clinical_facts_against_prediction` to `01_base_slm_baseline.ipynb` and `colab_llm_eval.py`; `02_open_7b_quantized_baseline.ipynb` still requires mirroring the local self-comparison fix before Colab execution.
- **Verification & Future Work:** All **58** automated software tests pass (`58 passed, 0 failed`, `exit code 0`; engineering/safety checks only, not clinical validation). Next steps: (1) obtain clinician audit on the 100 Indian and 20 Hindi/EN items, (2) run Notebooks 01 & 02 on Colab T4, (3) train QLoRA on a licence-cleared corpus within `<= 8.0 GB` VRAM, and (4) benchmark quantized offline CPU speed.
