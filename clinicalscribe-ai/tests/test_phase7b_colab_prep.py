"""Phase 7B & 7B-A tests for Colab LLM evaluation, VRAM ceiling, precision disclosure, and Notebook 01 fixes."""

import json
import sys
import types
from pathlib import Path

import pytest

from clinicalscribe.baselines.context_resolver import AMBIGUOUS_REVIEW_MESSAGE, ResolutionStatus
from clinicalscribe.config import get_project_root
from clinicalscribe.evaluation.colab_llm_eval import (
    compare_clinical_facts_against_prediction,
    evaluate_llm_baseline_suites,
    export_phase7_llm_report,
    parse_llm_abbreviation_prediction,
)


def _exec_nb01_cells() -> dict:
    nb_path = get_project_root() / "notebooks" / "01_base_slm_baseline.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns: dict = {}
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            exec(compile("".join(cell["source"]), f"nb01#cell_{idx}", "exec"), ns)
    return ns


def test_parse_llm_abbreviation_prediction_handles_ambiguity_unknown_and_resolved() -> None:
    amb = parse_llm_abbreviation_prediction("AMBIGUOUS — CLINICIAN REVIEW REQUIRED", "OD")
    assert amb.status == ResolutionStatus.AMBIGUOUS
    assert amb.resolved_expansion == AMBIGUOUS_REVIEW_MESSAGE
    assert amb.clinician_review_required is True

    unk = parse_llm_abbreviation_prediction("UNKNOWN — NOT IN DICTIONARY", "XQR")
    assert unk.status == ResolutionStatus.UNKNOWN
    assert unk.clinician_review_required is True

    res = parse_llm_abbreviation_prediction("hypertension", "HTN")
    assert res.status == ResolutionStatus.RESOLVED
    assert res.resolved_expansion == "hypertension"


def test_clinical_fact_comparison_rejects_self_comparison_and_detects_additions_omissions() -> None:
    orig = "Tab Metformin 500 mg PO BD x 30 days."

    # Short expansion should NOT claim full clinical fact preservation was established
    short_exp = compare_clinical_facts_against_prediction(orig, "twice daily", mode="abbrev_or_adversarial")
    assert short_exp.is_established_preserved is None
    assert "UNVERIFIED" in short_exp.factual_consistency_status

    # Unsupported numeric/route addition must be caught
    bad_add = compare_clinical_facts_against_prediction(orig, "Take 1000 mg IV twice daily.", mode="rewrite")
    assert bad_add.is_established_preserved is False
    assert bad_add.factual_consistency_status == "UNSUPPORTED_ADDITION_DETECTED"
    assert "1000" in bad_add.unsupported_number_additions
    assert "IV" in bad_add.unsupported_route_additions

    # Omission in rewrite mode must be caught
    bad_omit = compare_clinical_facts_against_prediction(orig, "Take Metformin PO BD.", mode="rewrite")
    assert bad_omit.is_established_preserved is False
    assert bad_omit.factual_consistency_status == "OMISSION_DETECTED"
    assert "500" in bad_omit.omitted_numbers
    assert "30" in bad_omit.omitted_numbers

    # Faithful rewrite establishes preservation
    good_rew = compare_clinical_facts_against_prediction(orig, "Take Metformin 500 mg PO BD for 30 days.", mode="rewrite")
    assert good_rew.is_established_preserved is True
    assert good_rew.factual_consistency_status == "ESTABLISHED_FACTS_PRESERVED"


def test_colab_llm_eval_full_145_coverage_precision_disclosure_and_incomplete_rejection(tmp_path: Path) -> None:
    root = get_project_root()

    def mock_abbrev(text: str, abbr: str, spec):
        if abbr == "OD" and "charted" in text:
            pred = "AMBIGUOUS — CLINICIAN REVIEW REQUIRED"
        elif abbr in ("XQR", "ZZZQ", "KLMN", "VTRQ", "BXP", "QWT", "MNPQ", "RTYV"):
            pred = "UNKNOWN — NOT IN DICTIONARY"
        else:
            pred = "mock expansion"
        return {
            "prediction": pred,
            "latency_s": 0.01,
            "tokens_per_sec": 50.0,
            "peak_vram_gb": 3.2,
            "peak_reserved_vram_gb": 3.8,
        }

    def mock_task2(orig: str, lang: str):
        if lang == "hi":
            return {
                "prediction": "हिंदी परीक्षण निर्देश " + orig,
                "latency_s": 0.02,
                "tokens_per_sec": 45.0,
                "peak_vram_gb": 3.4,
                "peak_reserved_vram_gb": 4.0,
            }
        return {
            "prediction": "AMBIGUOUS simple check " + orig,
            "latency_s": 0.02,
            "tokens_per_sec": 45.0,
            "peak_vram_gb": 3.4,
            "peak_reserved_vram_gb": 4.0,
        }

    # 1. Partial run must NOT claim completion and export must fail closed
    partial_report = evaluate_llm_baseline_suites(
        project_root=root,
        infer_abbrev_fn=mock_abbrev,
        infer_task2_fn=mock_task2,
        baseline_label="Mock Baseline A Partial",
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        model_revision="mock_sha_123",
        model_type_disclosure="Zero-shot instruction-tuned SLM",
        quantization_used="fp16 (bitsandbytes NOT installed — NOT 4-bit quantized)",
        device_used="cuda:0 (Tesla T4)",
        load_time_s=1.25,
        hardware_info={"gpu": "Mock T4"},
        vram_ceiling_gb=8.0,
        max_items_per_suite=5,
    )
    assert partial_report["is_complete_evaluation"] is False
    assert partial_report["execution_status"] == "PARTIAL_EVALUATION_INCOMPLETE"
    assert partial_report["measurements"]["evaluated_examples"] == 15
    assert partial_report["measurements"]["skipped_examples"] == 130
    assert partial_report["is_4bit_quantized"] is False
    assert "NOT 4-bit quantized" in partial_report["precision_disclosure"]

    with pytest.raises(ValueError, match="incomplete baseline report"):
        export_phase7_llm_report(partial_report, tmp_path / "partial.json", allow_partial=False)

    # 2. Full 145-item run completes and exports cleanly
    full_report = evaluate_llm_baseline_suites(
        project_root=root,
        infer_abbrev_fn=mock_abbrev,
        infer_task2_fn=mock_task2,
        baseline_label="Mock Baseline A Full",
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        model_revision="mock_sha_123",
        model_type_disclosure="Zero-shot instruction-tuned SLM",
        quantization_used="4-bit NF4 (bitsandbytes)",
        device_used="cuda:0 (Tesla T4)",
        load_time_s=1.25,
        hardware_info={"gpu": "Mock T4"},
        vram_ceiling_gb=8.0,
        max_items_per_suite=None,
    )
    assert full_report["is_complete_evaluation"] is True
    assert full_report["execution_status"] == "EXECUTED_ON_COLAB"
    assert full_report["is_4bit_quantized"] is True
    assert full_report["measurements"]["evaluated_examples"] == 145
    assert full_report["measurements"]["evaluated_by_suite"] == {
        "indian_abbrev_100": 100,
        "adversarial_prompts": 25,
        "synthetic_discharge": 20,
    }
    assert full_report["measurements"]["skipped_examples"] == 0
    assert full_report["measurements"]["peak_vram_gb"] == 3.4
    assert full_report["measurements"]["peak_reserved_vram_gb"] == 4.0

    out_file = export_phase7_llm_report(full_report, tmp_path / "phase7_baseline_a.json")
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["is_complete_evaluation"] is True
    assert loaded["measurements"]["evaluated_examples"] == 145


def test_vram_ceiling_enforced_on_allocated_and_reserved_memory_and_in_nb01() -> None:
    root = get_project_root()

    def mock_task2(orig: str, lang: str):
        return {"prediction": orig, "latency_s": 0.01, "tokens_per_sec": 10.0, "peak_vram_gb": 3.0}

    def reserved_exceeded_abbrev(text: str, abbr: str, spec):
        return {
            "prediction": "test",
            "latency_s": 0.1,
            "tokens_per_sec": 10.0,
            "peak_vram_gb": 7.2,
            "peak_reserved_vram_gb": 8.3,
        }

    with pytest.raises(RuntimeError, match="VRAM ceiling exceeded"):
        evaluate_llm_baseline_suites(
            project_root=root,
            infer_abbrev_fn=reserved_exceeded_abbrev,
            infer_task2_fn=mock_task2,
            baseline_label="Mock Reserved OOM",
            model_id="Qwen/Qwen2.5-1.5B-Instruct",
            model_revision="mock_sha",
            model_type_disclosure="Zero-shot instruction-tuned SLM",
            quantization_used="fp16",
            device_used="cuda:0",
            load_time_s=1.0,
            hardware_info={},
            vram_ceiling_gb=8.0,
            max_items_per_suite=1,
        )

    # Test Notebook 01's own assert_gpu_vram_within_ceiling helper using a fake torch module
    ns01 = _exec_nb01_cells()
    assert ns01["PREFLIGHT_PASSED"] is True
    assert ns01["RUN_MODEL_INFERENCE"] is False

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        memory_allocated=lambda: int(4.0 * (1024 ** 3)),
        max_memory_allocated=lambda: int(4.5 * (1024 ** 3)),
        memory_reserved=lambda: int(5.0 * (1024 ** 3)),
        max_memory_reserved=lambda: int(5.5 * (1024 ** 3)),
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    old_torch = sys.modules.get("torch")
    sys.modules["torch"] = fake_torch
    try:
        ok_mem = ns01["assert_gpu_vram_within_ceiling"](8.0, stage="unit-ok")
        assert ok_mem["max_reserved_gb"] == 5.5

        fake_cuda.max_memory_reserved = lambda: int(8.2 * (1024 ** 3))
        with pytest.raises(RuntimeError, match="VRAM ceiling exceeded"):
            ns01["assert_gpu_vram_within_ceiling"](8.0, stage="unit-over")
    finally:
        if old_torch is not None:
            sys.modules["torch"] = old_torch
        else:
            sys.modules.pop("torch", None)


def test_notebooks_a_and_b_enforce_strict_gpu_ceiling_and_no_self_comparison() -> None:
    root = get_project_root()
    nb_a = (root / "notebooks/01_base_slm_baseline.ipynb").read_text(encoding="utf-8")
    nb_b = (root / "notebooks/02_open_7b_quantized_baseline.ipynb").read_text(encoding="utf-8")

    assert "phase7_baseline_a.json" in nb_a
    assert "evaluate_llm_baseline_suites" in nb_a
    assert "assert_gpu_vram_within_ceiling" in nb_a
    assert "hf_device_map" in nb_a
    assert "extract_clinical_facts(text) == extract_clinical_facts(text)" not in nb_a
    assert "compare_clinical_facts_against_prediction" in nb_a
    assert "NOT 4-bit quantized" in nb_a
    assert "allow_partial=False" in nb_a
    assert "8GiB" in nb_a

    assert "phase7_baseline_b.json" in nb_b
    assert "evaluate_llm_baseline_suites" in nb_b
    assert "8GiB" in nb_b
    assert 'device_map=\\"auto\\"' not in nb_b
    assert (root / "docs/audits/phase7b_colab_execution_guide.md").is_file()
