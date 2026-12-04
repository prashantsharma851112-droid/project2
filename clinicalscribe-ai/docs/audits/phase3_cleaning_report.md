# Phase 3 Cleaning & Deduplication Report

> **Important Licence Notice:** Neither MeDAL nor MTSamples has established unrestricted training or derivative redistribution rights. No training-ready MTSamples dataset was exported, and raw MeDAL abstracts were not downloaded or redistributed.

## 1. Raw File Provenance & Immutability

- **Source:** `mtsamples (harishnair04/mtsamples CSV mirror)`
- **Path:** `C:\Users\Lenovo\Desktop\pr\clinicalscribe-ai\data\raw\mtsamples.csv`
- **File Size:** `17,007,236` bytes
- **Retrieval Date:** `2026-12-03`
- **SHA-256 (Pre-Audit):** `a92cb78569f460606661ee7da50c92305b60d0fac2be4b06c8d2de0f234612d4`
- **SHA-256 (Post-Audit):** `a92cb78569f460606661ee7da50c92305b60d0fac2be4b06c8d2de0f234612d4`
- **Raw File Unchanged:** `True`
- **Cleaning Config:** `{"unicode_normalization":"NFC","normalize_line_endings":true,"collapse_inline_whitespace":true,"strip_line_edges":true,"preserve_paragraph_breaks":true,"remove_zero_width_chars":true,"lowercase":false}`

## 2. Deterministic Cleaning Summary (In-Memory Audit on MTSamples)

- **Records Inspected:** `4,999`
- **Records with Whitespace/Unicode Normalization Applied:** `4,638`
- **Transformations Applied:** `{'normalize_whitespace': 4638}`
- **Records with Probable Mojibake Detected (Reported, Not Silently Discarded):** `0`
- **Clinical Preservation Rules Enforced:** `lowercase=False`, abbreviations never auto-expanded, dose/route/frequency/duration untouched, strict UTF-8 decoding.

## 3. MTSamples Four-Method Duplicate Detection (Across All 40 Specialties)

| Method | Threshold | Total Rows | Empty Records | Unique Records | Duplicate Rows | Duplicate Groups | Near-Dup Candidates |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `exact_raw` | `1.0` | 4999 | 33 | 2357 | 2609 | 2150 | 0 |
| `exact_normalized` | `1.0` | 4999 | 33 | 2357 | 2609 | 2150 | 0 |
| `case_insensitive` | `1.0` | 4999 | 33 | 2357 | 2609 | 2150 | 0 |
| `near_duplicate` (word 3-gram Jaccard) | `0.85` | 4999 | 33 | 2352 | 2614 | 2155 | 5 |

## 4. MeDAL Separate `ABSTRACT_ID` vs `TEXT` Audit (Synthetic Fixture Verification)

- **Total Rows:** `4`
- **Unique `ABSTRACT_ID`s:** `3` (duplicate `ABSTRACT_ID` rows: `1`, groups: `1`)
- **Unique `TEXT`s (`exact_raw`):** `3` (duplicate `TEXT` rows: `1`)
