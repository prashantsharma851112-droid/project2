# Phase 3 Contamination & Licence-Guard Audit Report

## 1. Licence-Guard Enforcement Status

- **mtsamples** (`BLOCKED_LICENCE_NOT_VERIFIED`): training_export=BLOCKED (Training export refused for 'mtsamples' (status=BLOCKED_LICENCE_NOT_VERIFIED): Educational sharing permission on mtsamples.com is not verified as training or derivative dataset redistribution clearance; HF mirror apache-2.0 tag is unverified.); public_redistribution=BLOCKED (Public redistribution refused for 'mtsamples' (status=BLOCKED_LICENCE_NOT_VERIFIED): Educational sharing permission on mtsamples.com is not verified as training or derivative dataset redistribution clearance; HF mirror apache-2.0 tag is unverified.)
- **medal** (`PENDING_INSUFFICIENT_EVIDENCE`): training_export=BLOCKED (Training export refused for 'medal' (status=PENDING_INSUFFICIENT_EVIDENCE): Underlying PubMed/MEDLINE abstracts may contain third-party copyrighted material; public redistribution is prohibited and unrestricted training rights are not established.); public_redistribution=BLOCKED (Public redistribution refused for 'medal' (status=PENDING_INSUFFICIENT_EVIDENCE): Underlying PubMed/MEDLINE abstracts may contain third-party copyrighted material; public redistribution is prohibited and unrestricted training rights are not established.)

## 2. MTSamples Group-Aware Split Dry-Run (In-Memory Verification Only — Not Exported)

- **Seed:** `42`
- **Total Input Rows:** `4,999`
- **Excluded Empty Records:** `33`
- **Split Row Counts:** `{'train': 3971, 'validation': 490, 'test': 505}`
- **Unique Content-Hash Group Counts:** `{'train': 1886, 'validation': 236, 'test': 235}`
- **Cross-Split Normalized-Text Overlaps:** `0` (`is_clean=True`)

## 3. Official MeDAL Split Preservation & Independent Eval Isolation (Synthetic Fixture)

- **Preserved Official Splits & Independent Eval Sizes:** `{'train': 1, 'validation': 1, 'test': 1, 'indian_abbrev_100': 1, 'adversarial_prompts': 1}`
- **Cross-Split / Eval Overlaps:** `0` (`is_clean=True`)
- **Remaining Data-Rights Blockers:**
  1. MTSamples remains `BLOCKED_LICENCE_NOT_VERIFIED` for training export until explicit rights are established.
  2. MeDAL remains `PENDING_INSUFFICIENT_EVIDENCE` for unrestricted training and is strictly blocked from public redistribution due to NLM/publisher abstract copyrights.
