"""Phase 3 tests for 4-method duplicate detection across specialties and MeDAL columns."""

from clinicalscribe.data.deduplication import (
    DeduplicationMethod,
    audit_medal_duplicates,
    detect_exact_duplicates,
    detect_mtsamples_duplicates,
    detect_near_duplicates,
)


def test_four_duplicate_detection_methods() -> None:
    texts = [
        "Patient has HTN and takes Amlodipine 5 mg OD daily for blood pressure control.",
        "Patient has HTN and takes Amlodipine 5 mg OD daily for blood pressure control.",  # exact raw dup
        "  Patient has HTN  and takes Amlodipine 5 mg OD daily for blood pressure control.\r\n",  # normalized dup
        "patient has htn and takes amlodipine 5 mg od daily for blood pressure control.",  # case-insensitive dup
        "Patient has HTN and takes Amlodipine 5 mg OD daily for blood pressure management.",  # near dup
        "Unrelated orthopedic discharge summary describing right tibial fracture ORIF.",
        "   ",  # empty
    ]

    r_raw = detect_exact_duplicates(texts, method=DeduplicationMethod.EXACT_RAW)
    r_norm = detect_exact_duplicates(texts, method=DeduplicationMethod.EXACT_NORMALIZED)
    r_ci = detect_exact_duplicates(texts, method=DeduplicationMethod.CASE_INSENSITIVE)
    r_near = detect_near_duplicates(texts, similarity_threshold=0.75)

    assert r_raw.total_rows == 7
    assert r_raw.empty_records == 1
    assert r_raw.duplicate_rows == 1
    assert r_norm.duplicate_rows == 2
    assert r_ci.duplicate_rows == 3
    assert r_near.near_duplicate_candidates >= 1
    assert r_near.unique_records == 2


def test_mtsamples_groups_cross_specialty_identical_transcriptions() -> None:
    rows = [
        {"medical_specialty": "Discharge Summary", "sample_name": "Note A", "transcription": "Pt discharged stable on 5 mg OD."},
        {"medical_specialty": "General Medicine", "sample_name": "Note A Copy", "transcription": "Pt discharged stable on 5 mg OD."},
        {"medical_specialty": "Cardiology", "sample_name": "Note B", "transcription": "Echocardiogram showed EF 60%."},
    ]
    reports = detect_mtsamples_duplicates(rows)
    assert reports["exact_normalized"].total_rows == 3
    assert reports["exact_normalized"].unique_records == 2
    assert reports["exact_normalized"].duplicate_rows == 1
    assert reports["exact_normalized"].duplicate_groups == 1
    # Row 0 and Row 1 must share the same content group ID despite different specialties
    assert reports["exact_normalized"].group_id_by_row[0] == reports["exact_normalized"].group_id_by_row[1]


def test_medal_separates_abstract_id_and_text_duplicates() -> None:
    rows = [
        ["5001", "patient has CAD and HTN", "2", "coronary artery disease"],
        ["5001", "patient has CAD and HTN", "4", "hypertension"],
        ["5002", "patient has CAD and HTN", "2", "coronary artery disease"],
        ["5003", "unique abstract on renal failure", "3", "renal"],
    ]
    res = audit_medal_duplicates(rows)
    assert res.total_rows == 4
    assert res.unique_abstract_ids == 3
    assert res.duplicate_abstract_id_rows == 1
    assert res.text_exact_raw.unique_records == 2
    assert res.text_exact_raw.duplicate_rows == 2
