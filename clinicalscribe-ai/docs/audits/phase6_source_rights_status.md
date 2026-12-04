# Phase 6 Source Rights & Licence Status Tracker

> **Governance Rule:** Statuses reflect documented legal/provenance evidence only and are NEVER upgraded merely to unblock model training.

| Source ID | Current Status | Original Source | Mirror Licence Claimed | Training Export Allowed? | Public Redistribution Allowed? |
| --- | --- | --- | --- | :---: | :---: |
| `mtsamples` | `BLOCKED_LICENCE_NOT_VERIFIED` | `https://www.mtsamples.com/` | `apache-2.0` (`harishnair04/mtsamples`) / empty (`galileo-ai`) | **No** | **No** |
| `medal` | `PENDING_INSUFFICIENT_EVIDENCE` | `https://github.com/McGill-NLP/medal` & NLM PubMed/MEDLINE | `unknown` (HF) / `other-at` (Zenodo) | **No** | **No** |
| `indian_abbrev_100` (Phase 6) | `DOCUMENTED_REFERENCE_NEEDS_EXPERT_AUDIT` | Independently authored synthetic contexts + ISMP/NLM/Indian prescribing references | In-repo project artifact | Evaluation only (never train) | Research evaluation artifact (pending expert review) |
| `adversarial_prompts` (Phase 6) | `SYNTHETIC_IN_REPO` | Independently authored synthetic adversarial prompts | In-repo project artifact | Evaluation only (never train) | Research evaluation artifact |
| `synthetic_discharge_instructions` (Phase 6) | `SYNTHETIC_IN_REPO` | Independently authored fictional Task 2 examples | In-repo project artifact | Dev/eval only (`NOT_CLINICALLY_VALIDATED`) | Research artifact (with non-clinical disclaimer) |

## Evidence Still Missing & Required Clearances

### 1. MTSamples (`BLOCKED_LICENCE_NOT_VERIFIED`)
- **Why Blocked:** `mtsamples.com` permits printing, sharing, or linking sample reports for educational reference with attribution (`www.mtsamples.com`), provided *"as is"*. It does not grant an Apache-2.0 licence or explicit permission for ML model training or derivative corpus redistribution.
- **What Evidence/Permission Would Be Needed:** Written permission or an explicit open-source/ML-training licence statement from `mtsamples.com` (MTHelpLine) covering derivative NLP training and redistribution.

### 2. MeDAL (`PENDING_INSUFFICIENT_EVIDENCE`)
- **Why Pending/Restricted:** Only the `McGill-NLP/medal` code and pretrained ELECTRA weights carry MIT/Apache-2.0. The underlying PubMed/MEDLINE abstracts come from NLM, which requires attribution (*"Courtesy of the U.S. National Library of Medicine"*) and explicitly notes that individual journal publishers—not NLM—may hold copyright on abstracts. Furthermore, modern `datasets` rejects `medal.py` (`HTTP 501`).
- **What Evidence/Permission Would Be Needed:** Institutional legal/TDM review confirming lawful research training under applicable copyright/fair-use exceptions, or filtering strictly to verified open-license subsets (e.g., PMC Open Access CC-BY abstracts), while maintaining zero public redistribution of raw third-party abstracts.
