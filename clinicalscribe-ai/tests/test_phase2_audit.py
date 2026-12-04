"""Phase 2 tests for dataset provenance, schema validation, and duplicate detection."""

import csv
from pathlib import Path

from clinicalscribe.config import get_project_root
from clinicalscribe.data.audit import (
    audit_medal_sample_rows,
    audit_mtsamples_csv,
    get_provenance_summary,
)


def test_audit_mtsamples_synthetic(tmp_path: Path) -> None:
    sample_csv = tmp_path / "mtsamples_test.csv"
    with sample_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["", "description", "medical_specialty", "sample_name", "transcription", "keywords"])
        writer.writerow(["0", "Desc A", "Discharge Summary", "DS 1", "Patient discharged stable.", "discharge"])
        writer.writerow(["1", "Desc A copy", "General Medicine", "GM 1", "Patient discharged stable.", "general"])
        writer.writerow(["2", "Desc B", "Cardiology", "Card 1", "", "cardio"])

    res = audit_mtsamples_csv(sample_csv)
    assert res.total_records == 3
    assert res.null_counts["transcription"] == 1
    assert res.unique_non_empty_transcriptions_exact == 1
    assert res.duplicate_transcription_rows_exact == 1
    assert res.discharge_summary_rows == 1
    assert res.discharge_summary_cross_listed_in_other_specialties == 1


def test_audit_medal_sample_synthetic() -> None:
    rows = [
        ["101", "patient has HTN and DM", "2", "hypertension"],
        ["102", "patient has tgfÎ² and bp elevation", "4", "blood pressure"],
        ["103", "short text", "99", "out_of_bounds"],
    ]
    res = audit_medal_sample_rows(rows, sampled_split="synthetic")
    assert res.sampled_rows == 3
    assert res.unique_abstract_ids == 3
    assert res.out_of_bounds_locations == 1
    assert res.non_uppercase_target_tokens == 1
    assert res.mojibake_pattern_hits == 1


def test_provenance_warns_about_mirror_license_mismatch() -> None:
    prov = get_provenance_summary()
    assert "NLM" in prov["medal"]["underlying_terms"]
    assert "apache-2.0" in prov["mtsamples"]["mirror_license_mismatch"].lower()
    assert "www.mtsamples.com" in prov["mtsamples"]["original_source"]


def test_real_mtsamples_audit_matches_expected_counts() -> None:
    mt_path = get_project_root() / "data" / "raw" / "mtsamples.csv"
    assert mt_path.is_file(), "Expected data/raw/mtsamples.csv from Phase 2 audit"
    res = audit_mtsamples_csv(mt_path)
    assert res.total_records == 4999
    assert res.null_counts["transcription"] == 33
    assert res.unique_non_empty_transcriptions_exact == 2357
    assert res.duplicate_transcription_rows_exact == 2609
    assert res.discharge_summary_rows == 108
    assert res.discharge_summary_cross_listed_in_other_specialties == 118
