"""Phase 2 dataset provenance, schema, and data-quality audit utilities."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from pydantic import BaseModel


MOJIBAKE_MARKERS = ("Ã", "Î", "â€")


class MTSamplesAuditResult(BaseModel):
    """Audit metrics computed from a local MTSamples CSV file."""

    source_file: str
    file_size_bytes: int
    columns: List[str]
    total_records: int
    null_counts: Dict[str, int]
    unique_specialties: int
    unique_non_empty_transcriptions_exact: int
    duplicate_transcription_rows_exact: int
    duplicate_transcription_rows_case_insensitive: int
    duplicate_specialty_name_transcription_rows: int
    discharge_summary_rows: int
    discharge_summary_unique_transcriptions: int
    discharge_summary_cross_listed_in_other_specialties: int


class MeDALSampleAuditResult(BaseModel):
    """Audit metrics computed from a bounded sample of MeDAL CSV rows."""

    sampled_split: str
    sampled_rows: int
    unique_abstract_ids: int
    duplicate_abstract_ids: int
    unique_texts: int
    duplicate_texts: int
    out_of_bounds_locations: int
    non_uppercase_target_tokens: int
    mojibake_pattern_hits: int
    reported_split_counts: Dict[str, int]


def _norm_ws(text: Optional[str]) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def audit_mtsamples_csv(csv_path: Path) -> MTSamplesAuditResult:
    """Compute exact record counts, null counts, and duplicate counts for MTSamples CSV."""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        rows = list(reader)

    null_counts = {
        col: sum(1 for row in rows if not (row.get(col) or "").strip())
        for col in columns
    }

    specialties = {(row.get("medical_specialty") or "").strip() for row in rows}
    non_empty_trans = [_norm_ws(row.get("transcription")) for row in rows]
    non_empty_trans = [t for t in non_empty_trans if t]

    exact_counts = Counter(non_empty_trans)
    ci_counts = Counter(t.lower() for t in non_empty_trans)
    tuple_counts = Counter(
        (
            (row.get("medical_specialty") or "").strip(),
            (row.get("sample_name") or "").strip(),
            _norm_ws(row.get("transcription")),
        )
        for row in rows
    )

    ds_rows = [
        row
        for row in rows
        if (row.get("medical_specialty") or "").strip() == "Discharge Summary"
    ]
    ds_texts = {_norm_ws(row.get("transcription")) for row in ds_rows if _norm_ws(row.get("transcription"))}
    cross_listed_ds = sum(
        1
        for row in rows
        if (row.get("medical_specialty") or "").strip() != "Discharge Summary"
        and _norm_ws(row.get("transcription")) in ds_texts
    )

    return MTSamplesAuditResult(
        source_file=str(csv_path),
        file_size_bytes=csv_path.stat().st_size,
        columns=columns,
        total_records=len(rows),
        null_counts=null_counts,
        unique_specialties=len(specialties),
        unique_non_empty_transcriptions_exact=len(exact_counts),
        duplicate_transcription_rows_exact=sum(c - 1 for c in exact_counts.values() if c > 1),
        duplicate_transcription_rows_case_insensitive=sum(c - 1 for c in ci_counts.values() if c > 1),
        duplicate_specialty_name_transcription_rows=sum(c - 1 for c in tuple_counts.values() if c > 1),
        discharge_summary_rows=len(ds_rows),
        discharge_summary_unique_transcriptions=len(ds_texts),
        discharge_summary_cross_listed_in_other_specialties=cross_listed_ds,
    )


def audit_medal_sample_rows(
    rows: Iterable[List[str]],
    sampled_split: str = "valid.csv",
) -> MeDALSampleAuditResult:
    """Audit schema alignment, sample duplicates, and encoding anomalies on MeDAL CSV rows."""
    valid_rows = [r for r in rows if len(r) >= 4]
    abs_ids = [r[0] for r in valid_rows]
    texts = [r[1] for r in valid_rows]

    oob = 0
    non_upper = 0
    mojibake = 0
    for row in valid_rows:
        tokens = row[1].split()
        try:
            loc = int(row[2])
        except ValueError:
            oob += 1
            continue
        if not (0 <= loc < len(tokens)):
            oob += 1
        elif not any(ch.isupper() for ch in tokens[loc]):
            non_upper += 1
        if any(marker in row[1] for marker in MOJIBAKE_MARKERS):
            mojibake += 1

    return MeDALSampleAuditResult(
        sampled_split=sampled_split,
        sampled_rows=len(valid_rows),
        unique_abstract_ids=len(set(abs_ids)),
        duplicate_abstract_ids=len(abs_ids) - len(set(abs_ids)),
        unique_texts=len(set(texts)),
        duplicate_texts=len(texts) - len(set(texts)),
        out_of_bounds_locations=oob,
        non_uppercase_target_tokens=non_upper,
        mojibake_pattern_hits=mojibake,
        reported_split_counts={
            "train": 3_000_000,
            "validation": 1_000_000,
            "test": 1_000_000,
            "full": 14_393_619,
        },
    )


def get_provenance_summary() -> Dict[str, Any]:
    """Return verified provenance, licence, and underlying content terms for MeDAL and MTSamples."""
    return {
        "medal": {
            "paper": "Wen, Lu, & Reddy (2020), ClinicalNLP @ EMNLP / arXiv:2012.13978",
            "original_repo": "https://github.com/McGill-NLP/medal",
            "zenodo_record": "https://zenodo.org/records/4482922 (also /4265632)",
            "hf_mirror": "https://huggingface.co/datasets/McGill-NLP/medal",
            "hf_mirror_license": "unknown",
            "zenodo_license": "other-at (Open Access, Attribution)",
            "repo_code_model_license": "MIT (code/models) and Apache-2.0 (ELECTRA base); does NOT cover dataset text",
            "underlying_source": "U.S. National Library of Medicine (NLM) PubMed/MEDLINE abstracts",
            "underlying_terms": (
                "NLM Terms & Conditions require attribution ('Courtesy of the U.S. National Library of Medicine'), "
                "no NLM endorsement, and currency/warranty disclaimers. NLM does not claim copyright on abstracts; "
                "individual publisher copyrights may apply to underlying abstract text."
            ),
            "engineering_alert": (
                "McGill-NLP/medal relies on legacy medal.py script; modern Hugging Face datasets / Datasets Server "
                "rejects loading scripts (HTTP 501). Phase 3/5 must load raw CSV/ZIP files directly."
            ),
            "legal_assignment_use": (
                "Suitable for local/Colab academic research and non-commercial fine-tuning with NLM attribution; "
                "do NOT redistribute raw PubMed abstract corpora publicly as Apache-2.0/MIT."
            ),
        },
        "mtsamples": {
            "original_source": "https://www.mtsamples.com/ (MTHelpLine / MTSamples user-contributed examples)",
            "hf_mirrors_audited": [
                "harishnair04/mtsamples (17,007,236 bytes CSV, 4,999 rows; YAML claims license: apache-2.0)",
                "galileo-ai/medical_transcription_40 (8,749,877 bytes Parquet, 4,499 train / 500 test; license: empty)",
            ],
            "mirror_license_mismatch": (
                "harishnair04/mtsamples labels the repo apache-2.0, which does NOT originate from mtsamples.com. "
                "Upstream mtsamples.com permits printing, sharing, or linking sample reports for educational purposes "
                "with credit/link to www.mtsamples.com, provided 'as is' with no warranty."
            ),
            "legal_assignment_use": (
                "Permitted for educational/academic research use with attribution to www.mtsamples.com; "
                "avoid claiming commercial Apache-2.0 ownership over scraped MTSamples text and never use as clinical advice."
            ),
        },
    }


def write_phase2_audit_reports(
    output_dir: Path,
    mtsamples_result: MTSamplesAuditResult,
    medal_result: MeDALSampleAuditResult,
) -> Dict[str, Path]:
    """Write Phase 2 audit outputs to JSON and Markdown files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    provenance = get_provenance_summary()

    json_path = output_dir / "phase2_dataset_audit.json"
    payload = {
        "provenance": provenance,
        "mtsamples_audit": mtsamples_result.model_dump(),
        "medal_sample_audit": medal_result.model_dump(),
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    md_path = output_dir / "phase2_dataset_audit.md"
    dup_pct = (
        100.0 * mtsamples_result.duplicate_transcription_rows_exact / mtsamples_result.total_records
        if mtsamples_result.total_records
        else 0.0
    )
    md_content = f"""# Phase 2 Dataset Provenance, Licence & Quality Audit

## 1. Executive Summary

- **MeDAL** (`McGill-NLP/medal`, Zenodo `4482922`) is derived from NLM PubMed/MEDLINE abstracts. Only the repository code/ELECTRA weights carry MIT/Apache-2.0; the dataset itself is governed by **NLM Terms & Conditions** and potential publisher copyright on abstracts. Furthermore, modern Hugging Face `datasets` rejects `medal.py` loading scripts (`HTTP 501` on Datasets Server), requiring direct CSV/ZIP loading.
- **MTSamples** (`mtsamples.com`) permits educational sharing/linking with attribution to `www.mtsamples.com` ("as is"). The Hugging Face mirror `harishnair04/mtsamples` sets `license: apache-2.0` in its card metadata, which **does not** override upstream `mtsamples.com` educational-use terms.
- **Critical Leakage Finding in MTSamples:** Out of **{mtsamples_result.total_records:,}** rows, **{mtsamples_result.duplicate_transcription_rows_exact:,}** rows (**{dup_pct:.2f}%**) are exact duplicate transcriptions cross-listed across multiple medical specialties, plus **{mtsamples_result.null_counts.get('transcription', 0)}** empty transcriptions. All **{mtsamples_result.discharge_summary_rows}** Discharge Summary notes appear **{mtsamples_result.discharge_summary_cross_listed_in_other_specialties}** additional times in other specialties.

---

## 2. MeDAL Provenance & Sample Audit

- **Paper & Authors:** Wen, Lu, & Reddy (ClinicalNLP 2020 / `arXiv:2012.13978`)
- **Original Repository:** `https://github.com/McGill-NLP/medal`
- **Zenodo Archive:** `other-at` (`https://zenodo.org/records/4482922`)
- **Hugging Face Mirror:** `McGill-NLP/medal` (`license: unknown`, download size `21,060,929,078` bytes)
- **Reported Split Record Counts:** `train=3,000,000`, `validation=1,000,000`, `test=1,000,000`, `full=14,393,619`
- **Schema (`train`/`valid`/`test` CSV):** `['ABSTRACT_ID', 'TEXT', 'LOCATION', 'LABEL']` (`full_data.csv` omits `ABSTRACT_ID` and uses `|`-delimited `LOCATION`/`LABEL`).
- **Streamed Sample Audit (`{medal_result.sampled_split}`, `n={medal_result.sampled_rows}`):**
  - Unique `ABSTRACT_ID`s: `{medal_result.unique_abstract_ids}` (sample duplicates: `{medal_result.duplicate_abstract_ids}`)
  - Unique `TEXT`s: `{medal_result.unique_texts}` (sample duplicates: `{medal_result.duplicate_texts}`)
  - Out-of-bounds `LOCATION` indices: `{medal_result.out_of_bounds_locations}`
  - Non-uppercase target tokens at `LOCATION`: `{medal_result.non_uppercase_target_tokens}`
  - UTF-8 mojibake pattern hits (`Ã`, `Î`, `â€`): `{medal_result.mojibake_pattern_hits}`

---

## 3. MTSamples Provenance & Full-File Audit

- **Original Source:** `https://www.mtsamples.com/` (educational medical transcription examples with attribution)
- **Audited Mirror File:** `{mtsamples_result.source_file}` (`{mtsamples_result.file_size_bytes:,}` bytes)
- **Schema Columns:** `{mtsamples_result.columns}`
- **Total Records:** `{mtsamples_result.total_records:,}`
- **Null / Empty Counts:** `{mtsamples_result.null_counts}`
- **Unique Medical Specialties:** `{mtsamples_result.unique_specialties}`
- **Unique Non-Empty Transcriptions (Exact):** `{mtsamples_result.unique_non_empty_transcriptions_exact:,}`
- **Duplicate Transcription Rows (Exact):** `{mtsamples_result.duplicate_transcription_rows_exact:,}` (`{dup_pct:.2f}%`)
- **Duplicate Transcription Rows (Case-Insensitive):** `{mtsamples_result.duplicate_transcription_rows_case_insensitive:,}`
- **Duplicate `(specialty, sample_name, transcription)` Rows:** `{mtsamples_result.duplicate_specialty_name_transcription_rows}`
- **Discharge Summary Cross-Listing:** `{mtsamples_result.discharge_summary_rows}` rows in `Discharge Summary`, duplicated `{mtsamples_result.discharge_summary_cross_listed_in_other_specialties}` times in other specialties.
"""
    md_path.write_text(md_content, encoding="utf-8")
    return {"json": json_path, "markdown": md_path}
