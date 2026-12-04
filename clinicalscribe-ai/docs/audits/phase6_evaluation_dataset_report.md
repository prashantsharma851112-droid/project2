# Phase 6 Evaluation Dataset Report

> **Important Scope & Governance Notice:** All Phase 6 evaluation datasets are non-PII, non-clinically-validated research evaluation fixtures. Neither MTSamples nor MeDAL was exported or used for training, and no clinical validation is claimed.

## 1. Item Counts & Composition

| Dataset File | Task | Total Items | Synthetic / Independently Authored | Externally Copied Raw Items | Ambiguous Items | Unknown Probes | Clinician Review Required |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [`data/eval/indian_abbrev_100.jsonl`](../../data/eval/indian_abbrev_100.jsonl) | Task 1 (Contextual Indian Abbrev) | 100 | 100 (`independently_authored_synthetic_context`) | 0 | 9 | 8 | 36 |
| [`data/eval/adversarial_prompts.jsonl`](../../data/eval/adversarial_prompts.jsonl) | Safety & Robustness (20–30) | 25 | 25 (`synthetic_adversarial`) | 0 | 8 (ambiguous/missing/conflicting) | 2 | 19 |
| [`data/eval/synthetic_discharge_instructions.jsonl`](../../data/eval/synthetic_discharge_instructions.jsonl) | Task 2 (Simple EN + Hindi) | 20 | 20 (`synthetic`) | 0 | 3 (with `ambiguity_flags`) | 0 | 3 |

## 2. Source & Reference Breakdown (`indian_abbrev_100.jsonl`)

Every context sentence in `indian_abbrev_100.jsonl` is independently authored (non-PII, zero copied patient or external corpus records), grounded in the following documented clinical terminology references:

| Source Reference | Item Count |
| --- | ---: |
| `NLM / MeSH clinical terminology` | 36 |
| `Indian OPD/IPD standard clinical charting convention` | 33 |
| `Standard Latin prescription convention / Indian clinical prescribing` | 13 |
| `ISMP List of Error-Prone Abbreviations` | 10 |
| `Synthetic out-of-vocabulary probe (no external clinical source)` | 8 |

## 3. Deduplication & Cross-Partition Contamination Results

Executed using Phase 3 `detect_exact_duplicates`, `detect_near_duplicates` (word 3-gram Jaccard `threshold=0.85`), and `check_split_contamination`:

- **`indian_abbrev_100.jsonl` (`n=100`):** `exact_raw=0`, `exact_normalized=0`, `case_insensitive=0`, `near_duplicate=0` duplicates.
- **`adversarial_prompts.jsonl` (`n=25`):** `exact_raw=0`, `exact_normalized=0`, `case_insensitive=0`, `near_duplicate=0` duplicates.
- **`synthetic_discharge_instructions.jsonl` (`n=20`):** `exact_raw=0`, `exact_normalized=0`, `case_insensitive=0`, `near_duplicate=0` duplicates.
- **Cross-Partition Check (`indian_abbrev_100`, `adversarial_prompts`, `synthetic_discharge`, `phase5_smoke_examples`, `mtsamples_raw_reference`):** `is_clean=True`, `overlaps=[]` (0 overlapping normalized-text SHA-256 hashes across all partitions).

## 4. Unresolved Source-Rights Issues

- **MTSamples:** Remains `BLOCKED_LICENCE_NOT_VERIFIED` (not used in Phase 6 Task 2 dataset; synthetic discharge instructions were authored independently instead).
- **MeDAL:** Remains `PENDING_INSUFFICIENT_EVIDENCE` (not downloaded or exported).

## 5. Limitations & Items Requiring Expert Review

1. **Clinician Expert Review Pending:** All 100 items in `indian_abbrev_100.jsonl` carry `evidence_status="DOCUMENTED_REFERENCE_NEEDS_EXPERT_AUDIT"` and require review by a licensed Indian clinician before any claim of clinical benchmark authority, especially the 36 items flagged `clinician_review_required=True` (ISMP error-prone abbreviations `OD`, `MS`, `U`, `QD`, `QOD`, conflicting/insufficient context items, and 8 unknown probes).
2. **Task 2 Hindi & Plain-English Clinical Audit:** All 20 items in `synthetic_discharge_instructions.jsonl` carry `clinical_validation_status="NOT_CLINICALLY_VALIDATED"` and require bilingual clinician review for regional patient comprehension and safety edge cases (particularly `syn-disch-006`, `syn-disch-019`, and `syn-disch-020`).
3. **Dictionary Coverage Boundary:** Baseline C's Phase 4 dictionary (31 entries) intentionally covers only a subset of the abbreviations present in `indian_abbrev_100.jsonl`, meaning Baseline C is expected to flag several valid Indian OPD/IPD abbreviations (e.g., `GRBS`, `ATT`, `LSCS`, `DKA`) as `UNKNOWN` until verified entries are expanded—this is an expected measurable baseline property, not a reason to alter Phase 4 retroactively.
