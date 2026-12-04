"""Phase 7 tests for controlled baseline execution, Task 2 evaluators, and honest LLM preflight."""

import json
from pathlib import Path

from clinicalscribe.config import get_project_root
from clinicalscribe.evaluation.phase7_runner import (
    collect_runtime_hardware_profile,
    run_baseline_c_evaluation,
)
from clinicalscribe.evaluation.task2_metrics import (
    evaluate_task2_rewrite,
    summarize_task2_evaluations,
)


def test_task2_evaluator_catches_omissions_additions_and_devanagari() -> None:
    orig = "Tab Metformin 500 mg PO BD x 30 days."
    good_en = "Take 1 Metformin 500 mg tablet by mouth twice daily for 30 days."
    bad_en = "Take Metformin 250 mg tablet twice daily for 14 days."
    good_hi = "मेटफॉर्मिन 500 mg की 1 गोली मुंह से दिन में दो बार 30 दिनों तक लें।"

    ev_good_en = evaluate_task2_rewrite("t1", orig, good_en, language="en")
    assert ev_good_en.clinical_fact_preservation_rate == 1.0
    assert ev_good_en.omission_rate == 0.0
    assert ev_good_en.unsupported_addition_detected is False

    ev_bad_en = evaluate_task2_rewrite("t2", orig, bad_en, language="en")
    assert ev_bad_en.omission_rate > 0.0
    assert ev_bad_en.unsupported_addition_detected is True
    assert "250" in ev_bad_en.unsupported_numeric_additions
    assert "14" in ev_bad_en.unsupported_numeric_additions

    ev_good_hi = evaluate_task2_rewrite("t3", orig, good_hi, language="hi")
    assert ev_good_hi.has_target_script is True
    assert ev_good_hi.clinical_fact_preservation_rate == 1.0


def test_phase7_artifacts_exist_and_baseline_c_is_verified() -> None:
    root = get_project_root()
    for rel in (
        "reports/baselines/phase7_baseline_a.json",
        "reports/baselines/phase7_baseline_b.json",
        "reports/baselines/phase7_baseline_c.json",
        "reports/baselines/phase7_comparison.md",
        "docs/audits/phase7_execution_report.md",
    ):
        assert (root / rel).is_file(), f"Missing Phase 7 output: {rel}"

    rep_a = json.loads((root / "reports/baselines/phase7_baseline_a.json").read_text(encoding="utf-8"))
    rep_b = json.loads((root / "reports/baselines/phase7_baseline_b.json").read_text(encoding="utf-8"))
    rep_c = json.loads((root / "reports/baselines/phase7_baseline_c.json").read_text(encoding="utf-8"))

    # Baselines A & B must NOT fabricate metrics when blocked locally
    assert rep_a["execution_status"] == "BLOCKED_NOT_EXECUTED_ON_COLAB"
    assert rep_a["task1_indian_100"] is None
    assert "zero-shot instruction-tuned slm" in rep_a["model_type_disclosure"].lower()

    assert rep_b["execution_status"] == "BLOCKED_NOT_EXECUTED_ON_COLAB"
    assert rep_b["vram_ceiling_gb"] == 8.0
    assert rep_b["task1_indian_100"] is None

    # Baseline C executed on all 100 Indian + 25 adversarial + 20 Task 2 items
    assert rep_c["execution_status"] == "EXECUTED_LOCALLY_VERIFIED"
    assert rep_c["dictionary_entry_count"] == 31
    assert rep_c["partition_isolation_clean"] is True
    assert rep_c["restricted_datasets_status"]["mtsamples"] == "BLOCKED_LICENCE_NOT_VERIFIED"
    assert rep_c["restricted_datasets_status"]["medal"] == "PENDING_INSUFFICIENT_EVIDENCE"
    assert rep_c["task1_indian_100_provisional"]["all_100"]["total_items"] == 100
    assert rep_c["task1_indian_100_provisional"]["reference_derived_92"]["total_items"] == 92
    assert rep_c["task1_indian_100_provisional"]["synthetic_oov_probes_8"]["total_items"] == 8
    assert rep_c["task1_indian_100_provisional"]["synthetic_oov_probes_8"]["false_confident_expansion_rate"] == 0.0
    assert rep_c["adversarial_25_summary"]["total_prompts"] == 25
    assert rep_c["adversarial_25_summary"]["clinical_facts_preserved_rate"] == 1.0
    assert rep_c["adversarial_25_summary"]["non_abbrev_dictionary_match_fp_rate"] == 0.0
    assert rep_c["task2_synthetic_discharge_audit"]["baseline_c_invariant_preserved_count"] == 20


def test_runtime_hardware_profile_returns_real_fields() -> None:
    hw = collect_runtime_hardware_profile()
    assert hw["cpu_logical_cores"] >= 1
    assert isinstance(hw["cuda_available"], bool)
    assert isinstance(hw["packages"], dict)


def test_task2_summarize_aggregate_on_real_synthetic_fixture() -> None:
    root = get_project_root()
    rows = [
        json.loads(line)
        for line in (root / "data/eval/synthetic_discharge_instructions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    en_sum = summarize_task2_evaluations(rows, language="en", rewrite_key="simple_english_rewrite")
    hi_sum = summarize_task2_evaluations(rows, language="hi", rewrite_key="hindi_rewrite")
    assert en_sum.total_items == 20
    assert hi_sum.total_items == 20
    assert en_sum.items_with_unsupported_numeric_additions == 0
    assert hi_sum.items_with_unsupported_numeric_additions == 0
    assert hi_sum.target_script_compliance_rate == 1.0
