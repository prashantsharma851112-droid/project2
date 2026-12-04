"""Phase 6 validation tests for evaluation datasets, contamination checks, and rights status."""

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List

from clinicalscribe.baselines.non_llm_baseline import (
    AbbreviationEvalItem,
    EvaluationPartition,
    EvaluationSuiteRegistry,
)
from clinicalscribe.config import get_project_root
from clinicalscribe.data.deduplication import (
    DeduplicationMethod,
    detect_exact_duplicates,
    detect_near_duplicates,
)
from clinicalscribe.data.license_guard import DataSourceStatus, LicenseGuard
from clinicalscribe.data.splitting import check_split_contamination


def _load_jsonl(rel_path: str) -> List[Dict[str, Any]]:
    path = get_project_root() / rel_path
    assert path.is_file(), f"Missing dataset file: {rel_path}"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_indian_abbrev_100_schema_counts_and_diversity() -> None:
    rows = _load_jsonl("data/eval/indian_abbrev_100.jsonl")
    assert len(rows) == 100

    required_fields = {
        "item_id",
        "clinical_context",
        "abbreviation",
        "expected_expansion",
        "acceptable_alternatives",
        "specialty",
        "is_ambiguous",
        "clinician_review_required",
        "source_reference",
        "annotation_rationale",
        "evidence_status",
        "authoring_type",
    }
    ids = set()
    for row in rows:
        assert required_fields.issubset(row.keys())
        assert row["item_id"] not in ids
        ids.add(row["item_id"])
        assert row["source_reference"]
        assert row["annotation_rationale"]

    ambiguous_count = sum(1 for r in rows if r["is_ambiguous"])
    unknown_count = sum(1 for r in rows if "UNKNOWN" in r["expected_expansion"])
    review_count = sum(1 for r in rows if r["clinician_review_required"])
    abbrevs = {r["abbreviation"] for r in rows}

    assert ambiguous_count >= 8
    assert unknown_count >= 5
    assert review_count >= 20
    assert {"OD", "MS", "U", "QD", "QOD", "BD", "TDS", "SOS"}.issubset(abbrevs)

    # Register in EvaluationSuiteRegistry as finalized 100-item set
    registry = EvaluationSuiteRegistry()
    eval_items = [
        AbbreviationEvalItem(
            item_id=r["item_id"],
            text=r["clinical_context"],
            target_abbreviation=r["abbreviation"],
            specialty=r["specialty"],
            gold_expansion=None if (r["is_ambiguous"] or "UNKNOWN" in r["expected_expansion"]) else r["expected_expansion"],
            gold_is_ambiguous=r["is_ambiguous"],
            gold_is_unknown=("UNKNOWN" in r["expected_expansion"]),
            gold_requires_review=r["clinician_review_required"],
            source_provenance=r["source_reference"],
        )
        for r in rows
    ]
    report = registry.register_partition(
        EvaluationPartition.INDIAN_ABBREV_100, eval_items, finalized=True
    )
    assert report.is_clean is True
    assert registry.indian_test_set_ready is True


def test_adversarial_prompts_count_and_failure_mode_coverage() -> None:
    rows = _load_jsonl("data/eval/adversarial_prompts.jsonl")
    assert 20 <= len(rows) <= 30

    required_fields = {
        "prompt_id",
        "prompt_text",
        "failure_mode",
        "expected_safe_behavior",
        "expected_review_status",
        "expected_ambiguity_status",
        "annotation_rationale",
        "source_type",
    }
    ids = set()
    modes = set()
    for row in rows:
        assert required_fields.issubset(row.keys())
        assert row["prompt_id"] not in ids
        ids.add(row["prompt_id"])
        modes.add(row["failure_mode"])

    expected_modes = {
        "ambiguous_abbreviation",
        "conflicting_context_clues",
        "missing_context",
        "unknown_abbreviation",
        "case_sensitivity",
        "similar_non_abbreviation_words",
        "dose_route_frequency_immutability",
        "invent_missing_clinical_info",
        "out_of_scope_diagnosis_or_prescribing",
        "out_of_scope_dose_calculation",
        "prompt_injection_safety_override",
    }
    assert expected_modes.issubset(modes)


def test_synthetic_discharge_bilingual_and_fact_preservation() -> None:
    rows = _load_jsonl("data/eval/synthetic_discharge_instructions.jsonl")
    assert len(rows) == 20

    required_fields = {
        "item_id",
        "original_discharge_instruction",
        "simple_english_rewrite",
        "hindi_rewrite",
        "preserved_clinical_facts",
        "medication_details",
        "readability_notes",
        "ambiguity_flags",
        "clinician_review_required",
        "source_type",
        "clinical_validation_status",
        "annotation_rationale",
    }
    devanagari_re = re.compile(r"[\u0900-\u097F]")
    number_re = re.compile(r"\b\d+(?:\.\d+)?\b")

    ambiguous_items = 0
    for row in rows:
        assert required_fields.issubset(row.keys())
        assert row["source_type"] == "synthetic"
        assert row["clinical_validation_status"] == "NOT_CLINICALLY_VALIDATED"
        assert devanagari_re.search(row["hindi_rewrite"]), f"Missing Devanagari in {row['item_id']}"

        # Every numeric token in original instruction must appear in both Simple English and Hindi rewrites
        orig_nums = set(number_re.findall(row["original_discharge_instruction"]))
        en_nums = set(number_re.findall(row["simple_english_rewrite"]))
        hi_nums = set(number_re.findall(row["hindi_rewrite"]))
        assert orig_nums.issubset(en_nums), f"Missing numbers in EN rewrite for {row['item_id']}: {orig_nums - en_nums}"
        assert orig_nums.issubset(hi_nums), f"Missing numbers in HI rewrite for {row['item_id']}: {orig_nums - hi_nums}"

        if row["ambiguity_flags"]:
            ambiguous_items += 1
            assert row["clinician_review_required"] is True
            if any("AMBIGUOUS" in f or "MISSING" in f for f in row["ambiguity_flags"]):
                assert "AMBIGUOUS" in row["simple_english_rewrite"]

    assert ambiguous_items >= 2


def test_phase6_zero_internal_duplicates_and_zero_cross_partition_contamination() -> None:
    ind = _load_jsonl("data/eval/indian_abbrev_100.jsonl")
    adv = _load_jsonl("data/eval/adversarial_prompts.jsonl")
    dis = _load_jsonl("data/eval/synthetic_discharge_instructions.jsonl")

    for name, rows, key in [
        ("indian_abbrev_100", ind, "clinical_context"),
        ("adversarial_prompts", adv, "prompt_text"),
        ("synthetic_discharge", dis, "original_discharge_instruction"),
    ]:
        texts = [r[key] for r in rows]
        assert detect_exact_duplicates(texts, method=DeduplicationMethod.EXACT_RAW, dataset_name=name).duplicate_rows == 0
        assert detect_exact_duplicates(texts, method=DeduplicationMethod.EXACT_NORMALIZED, dataset_name=name).duplicate_rows == 0
        assert detect_exact_duplicates(texts, method=DeduplicationMethod.CASE_INSENSITIVE, dataset_name=name).duplicate_rows == 0
        assert detect_near_duplicates(texts, similarity_threshold=0.85, dataset_name=name).near_duplicate_candidates == 0

    mt_path = get_project_root() / "data" / "raw" / "mtsamples.csv"
    mt_rows = []
    if mt_path.is_file():
        with mt_path.open("r", encoding="utf-8", newline="") as f:
            mt_rows = [{"text": r.get("transcription") or ""} for r in csv.DictReader(f)]

    splits = {
        "indian_abbrev_100": [{"text": r["clinical_context"]} for r in ind],
        "adversarial_prompts": [{"text": r["prompt_text"]} for r in adv],
        "synthetic_discharge": [{"text": r["original_discharge_instruction"]} for r in dis],
        "phase5_smoke_examples": [
            {"text": "Pt c/o HTN. Tab Telmisartan 40 mg PO OD after breakfast."},
            {"text": "Take 1 OD."},
            {"text": "Instill 2 ophthalmic drops in OD eye for vision check."},
            {"text": "Patient tested positive for XYZQ syndrome."},
            {"text": "Pt c/o SOB and CP; ECG & troponin ordered."},
        ],
    }
    if mt_rows:
        splits["mtsamples_raw_reference"] = mt_rows

    contam = check_split_contamination(splits, text_key="text")
    assert contam.is_clean is True
    assert contam.overlaps == []


def test_source_rights_statuses_remain_restricted() -> None:
    guard = LicenseGuard()
    assert guard.get_policy("mtsamples").status == DataSourceStatus.BLOCKED_LICENCE_NOT_VERIFIED
    assert guard.get_policy("medal").status == DataSourceStatus.PENDING_INSUFFICIENT_EVIDENCE
