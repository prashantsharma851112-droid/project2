# Phase 2 Dataset Provenance, Licence & Quality Audit

## 1. Executive Summary

- **MeDAL** (`McGill-NLP/medal`, Zenodo `4482922`) is derived from NLM PubMed/MEDLINE abstracts. Only the repository code/ELECTRA weights carry MIT/Apache-2.0; the dataset itself is governed by **NLM Terms & Conditions** and potential publisher copyright on abstracts. Furthermore, modern Hugging Face `datasets` rejects `medal.py` loading scripts (`HTTP 501` on Datasets Server), requiring direct CSV/ZIP loading.
- **MTSamples** (`mtsamples.com`) permits educational sharing/linking with attribution to `www.mtsamples.com` ("as is"). The Hugging Face mirror `harishnair04/mtsamples` sets `license: apache-2.0` in its card metadata, which **does not** override upstream `mtsamples.com` educational-use terms.
- **Critical Leakage Finding in MTSamples:** Out of **4,999** rows, **2,609** rows (**52.19%**) are exact duplicate transcriptions cross-listed across multiple medical specialties, plus **33** empty transcriptions. All **108** Discharge Summary notes appear **118** additional times in other specialties.

---

## 2. MeDAL Provenance & Sample Audit

- **Paper & Authors:** Wen, Lu, & Reddy (ClinicalNLP 2020 / `arXiv:2012.13978`)
- **Original Repository:** `https://github.com/McGill-NLP/medal`
- **Zenodo Archive:** `other-at` (`https://zenodo.org/records/4482922`)
- **Hugging Face Mirror:** `McGill-NLP/medal` (`license: unknown`, download size `21,060,929,078` bytes)
- **Reported Split Record Counts:** `train=3,000,000`, `validation=1,000,000`, `test=1,000,000`, `full=14,393,619`
- **Schema (`train`/`valid`/`test` CSV):** `['ABSTRACT_ID', 'TEXT', 'LOCATION', 'LABEL']` (`full_data.csv` omits `ABSTRACT_ID` and uses `|`-delimited `LOCATION`/`LABEL`).
- **Streamed Sample Audit (`valid.csv`, `n=1000`):**
  - Unique `ABSTRACT_ID`s: `1000` (sample duplicates: `0`)
  - Unique `TEXT`s: `1000` (sample duplicates: `0`)
  - Out-of-bounds `LOCATION` indices: `0`
  - Non-uppercase target tokens at `LOCATION`: `27`
  - UTF-8 mojibake pattern hits (`Ã`, `Î`, `â€`): `66`

---

## 3. MTSamples Provenance & Full-File Audit

- **Original Source:** `https://www.mtsamples.com/` (educational medical transcription examples with attribution)
- **Audited Mirror File:** `C:\Users\Lenovo\Desktop\pr\clinicalscribe-ai\data\raw\mtsamples.csv` (`17,007,236` bytes)
- **Schema Columns:** `['', 'description', 'medical_specialty', 'sample_name', 'transcription', 'keywords']`
- **Total Records:** `4,999`
- **Null / Empty Counts:** `{'': 0, 'description': 6, 'medical_specialty': 0, 'sample_name': 0, 'transcription': 33, 'keywords': 1149}`
- **Unique Medical Specialties:** `40`
- **Unique Non-Empty Transcriptions (Exact):** `2,357`
- **Duplicate Transcription Rows (Exact):** `2,609` (`52.19%`)
- **Duplicate Transcription Rows (Case-Insensitive):** `2,609`
- **Duplicate `(specialty, sample_name, transcription)` Rows:** `0`
- **Discharge Summary Cross-Listing:** `108` rows in `Discharge Summary`, duplicated `118` times in other specialties.
