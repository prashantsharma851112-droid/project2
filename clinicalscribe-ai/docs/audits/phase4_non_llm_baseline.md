# Phase 4 Audit — Baseline C (Non-LLM Clinical Abbreviation Resolution)

> **Scope & Status Note:** This document describes the verified implementation and synthetic unit-test behavior of Baseline C (`NonLLMAbbreviationBaseline`). The independent 100-item Indian clinical abbreviation test set has **not** yet been curated or finalized, so no end-to-end benchmark scores are claimed.

## 1. Architecture Summary

Baseline C consists of three deterministic, non-LLM components inside `src/clinicalscribe/baselines/`:

1. **`abbreviation_dictionary.py` (`AbbreviationDictionary`)**
   - Curated, provenance-tracked entries (31 documented abbreviations including multi-sense ISMP high-risk items `OD`, `MS`, `U`, `QD` and common clinical/Indian prescription notations `BD`, `TDS`, `HS`, `SOS`, `PO`, `IV`, `IM`, `SC`, `HTN`, `T2DM`, `CAD`, `CP`, `PE`, `MI`, `PT`, etc.).
   - Every sense records `expansion`, `contextual_clues`, `clinical_domain`, `source_reference` (ISMP Error-Prone Abbreviations, NLM/MeSH, Standard Latin/Indian prescription convention), `default_confidence`, and `clinician_review_required`.
2. **`context_resolver.py` (`ContextResolver`)**
   - Word-boundary-aware scanner (`(?<![A-Za-z0-9])...(?![A-Za-z0-9])`) preventing substring false positives (`OD` inside `CODE`/`BLOOD`, `MS` inside `SYSTEMS`).
   - Case-insensitive matching by default with `case_sensitive=True` enforced for risky short forms (`U`, `IV`, `IM`, `SC`).
   - Scores each sense using contextual clue matches within a 15-token window plus specialty domain alignment (`specialty`).
   - Returns `AMBIGUOUS — CLINICIAN REVIEW REQUIRED` whenever context is insufficient, a single-sense ISMP high-risk entry lacks supporting context clues, or top-2 senses remain within `min_margin = 0.15`.
   - Returns `UNKNOWN — NOT IN DICTIONARY` for out-of-vocabulary abbreviations without fabricating expansions.
3. **`rule_engine.py` (`ClinicalRuleEngine`) & `non_llm_baseline.py` (`NonLLMAbbreviationBaseline`)**
   - Keeps `original_text` verbatim and outputs structured interpretations separately.
   - Verifies immutability of extracted numbers, dosages, regimen patterns (`1-0-1`), routes, frequencies, and durations (`clinical_facts_preserved=True`).
   - Flags out-of-scope diagnostic, prescribing, or dose-calculation prompts with a research-only safety notice.
   - Enforces partition isolation across `development`, `validation`, `indian_abbrev_100` (requires `len == 100` when `finalized=True`), and `adversarial_prompts`, and provides metric functions (`exact_match_accuracy`, `ambiguity_detection_rate`, `correct_clinician_review_rate`, `false_confident_expansion_rate`, `unresolved_abbreviation_rate`).

## 2. Coverage & Limitations (Unverified Clinical Coverage)

- **Tested Functionality:** Dictionary provenance schema, multi-sense ambiguity gating, word-boundary isolation, unknown-token refusal, clinical number/dosage preservation, partition leak checks, and metric math are verified via synthetic pytest fixtures.
- **Unverified Clinical Coverage:** The 31-entry starter dictionary covers core ISMP/prescription/general abbreviations for architecture verification only; full recall across real MeDAL abstracts and the finalized 100-item Indian clinical abbreviation benchmark remains unmeasured until Phase 5 evaluation runs.
