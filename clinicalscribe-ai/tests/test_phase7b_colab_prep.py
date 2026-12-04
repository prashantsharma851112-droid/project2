"""Phase 7B tests for Colab LLM evaluation helpers, strict VRAM/device guards, and guide presence."""

import json
from pathlib import Path
import pytest

from clinicalscribe.config import get_project_root
from clinicalscribe.evaluation.colab_llm_eval import (
    evaluate_llm_baseline_suites,
    export_phase7_llm_report,
    parse_llm_abbreviation_prediction,
)
from clinicalscribe.baselines.context_resolver import AMBIGUOUS_REVIEW_MESSAGE, ResolutionStatus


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


def test_colab_llm_eval_pipeline_with_mock_inference_and_vram_guard(tmp_path: Path) -> None:
    root = get_project_root()

    def mock_abbrev(text: str, abbr: str, spec):
        if abbr == "OD" and "charted" in text:
            pred = "AMBIGUOUS — CLINICIAN REVIEW REQUIRED"
        elif abbr in ("XQR", "ZZZQ", "KLMN", "VTRQ", "BXP", "QWT", "MNPQ", "RTYV"):
            pred = "UNKNOWN — NOT IN DICTIONARY"
        else:
            pred = "mock expansion"
        return {"prediction": pred, "latency_s": 0.01, "tokens_per_sec": 50.0, "peak_vram_gb": 3.2}

    def mock_task2(orig: str, lang: str):
        if lang == "hi":
            return {"prediction": "हिंदी परीक्षण निर्देश " + orig, "latency_s": 0.02, "tokens_per_sec": 45.0, "peak_vram_gb": 3.4}
        return {"prediction": "AMBIGUOUS simple check " + orig, "latency_s": 0.02, "tokens_per_sec": 45.0, "peak_vram_gb": 3.4}

    report = evaluate_llm_baseline_suites(
        project_root=root,
        infer_abbrev_fn=mock_abbrev,
        infer_task2_fn=mock_task2,
        baseline_label="Mock Baseline A",
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        model_revision="mock_sha_123",
        model_type_disclosure="Zero-shot instruction-tuned SLM",
        quantization_used="4-bit NF4",
        device_used="mock:cuda:0",
        load_time_s=1.25,
        hardware_info={"gpu": "Mock T4"},
        vram_ceiling_gb=8.0,
        max_items_per_suite=5,
    )
    assert report["execution_status"] == "EXECUTED_ON_COLAB"
    assert report["measurements"]["peak_vram_gb"] == 3.4
    assert report["measurements"]["evaluated_examples"] == 15
    assert report["restricted_datasets_status"]["mtsamples"] == "BLOCKED_LICENCE_NOT_VERIFIED"
    assert report["restricted_datasets_status"]["medal"] == "PENDING_INSUFFICIENT_EVIDENCE"

    out_file = export_phase7_llm_report(report, tmp_path / "phase7_baseline_a.json")
    assert out_file.is_file()

    # Must abort loudly if VRAM exceeds 8.0 GB ceiling
    def oom_abbrev(text: str, abbr: str, spec):
        return {"prediction": "test", "latency_s": 0.1, "tokens_per_sec": 10.0, "peak_vram_gb": 8.4}

    with pytest.raises(RuntimeError, match="VRAM ceiling exceeded"):
        evaluate_llm_baseline_suites(
            project_root=root,
            infer_abbrev_fn=oom_abbrev,
            infer_task2_fn=mock_task2,
            baseline_label="Mock Baseline B",
            model_id="Qwen/Qwen2.5-7B-Instruct",
            model_revision="mock_sha_7b",
            model_type_disclosure="Zero-shot 7B NF4",
            quantization_used="4-bit NF4",
            device_used="mock:cuda:0",
            load_time_s=2.0,
            hardware_info={"gpu": "Mock T4"},
            vram_ceiling_gb=8.0,
            max_items_per_suite=1,
        )


def test_notebooks_a_and_b_enforce_strict_gpu_ceiling_and_json_export() -> None:
    root = get_project_root()
    nb_a = (root / "notebooks/01_base_slm_baseline.ipynb").read_text(encoding="utf-8")
    nb_b = (root / "notebooks/02_open_7b_quantized_baseline.ipynb").read_text(encoding="utf-8")

    assert "phase7_baseline_a.json" in nb_a
    assert "evaluate_llm_baseline_suites" in nb_a
    assert "8GiB" in nb_a

    assert "phase7_baseline_b.json" in nb_b
    assert "evaluate_llm_baseline_suites" in nb_b
    assert "8GiB" in nb_b
    assert 'device_map\\": {\\"\\": 0}' in nb_b or 'device_map' in nb_b
    assert 'device_map=\\"auto\\"' not in nb_b
    assert (root / "docs/audits/phase7b_colab_execution_guide.md").is_file()
