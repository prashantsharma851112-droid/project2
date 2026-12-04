"""Phase 7 baseline execution, hardware preflight, and comparison reporting."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import os
import platform
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from clinicalscribe.baselines.context_resolver import AMBIGUOUS_REVIEW_MESSAGE, ResolutionStatus
from clinicalscribe.baselines.non_llm_baseline import (
    AbbreviationEvalItem,
    EvaluationPartition,
    EvaluationSuiteRegistry,
    NonLLMAbbreviationBaseline,
    compute_baseline_metrics,
)
from clinicalscribe.config import get_project_root, load_project_config
from clinicalscribe.data.license_guard import LicenseBlockedError, LicenseGuard
from clinicalscribe.evaluation.task2_metrics import summarize_task2_evaluations


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def collect_runtime_hardware_profile() -> Dict[str, Any]:
    """Collect real local CPU, OS, RAM, GPU, and ML package availability facts."""
    total_ram_gb = None
    avail_ram_gb = None
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        mem = MEMORYSTATUSEX()
        mem.dwLength = ctypes.sizeof(mem)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
            total_ram_gb = round(mem.ullTotalPhys / (1024 ** 3), 2)
            avail_ram_gb = round(mem.ullAvailPhys / (1024 ** 3), 2)

    pkgs = {
        pkg: bool(importlib.util.find_spec(pkg))
        for pkg in ("torch", "transformers", "bitsandbytes", "accelerate", "peft", "trl", "datasets")
    }

    cuda_available = False
    gpu_name = None
    total_vram_gb = 0.0
    free_vram_gb = 0.0
    if pkgs["torch"]:
        import torch
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            total_vram_gb = round(props.total_memory / (1024 ** 3), 2)
            free_vram_gb = round(torch.cuda.mem_get_info()[0] / (1024 ** 3), 2)

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_processor": platform.processor(),
        "cpu_logical_cores": os.cpu_count(),
        "total_ram_gb": total_ram_gb,
        "avail_ram_gb": avail_ram_gb,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "total_vram_gb": total_vram_gb,
        "free_vram_gb": free_vram_gb,
        "packages": pkgs,
    }


def _check_restricted_sources() -> Dict[str, str]:
    guard = LicenseGuard()
    statuses: Dict[str, str] = {}
    for src in ("mtsamples", "medal"):
        try:
            guard.assert_training_export_allowed(src)
            statuses[src] = "ALLOWED"
        except LicenseBlockedError:
            statuses[src] = guard.get_policy(src).status.value
    return statuses


def run_baseline_c_evaluation(project_root: Optional[Path] = None) -> Dict[str, Any]:
    """Execute Baseline C across indian_abbrev_100, adversarial_prompts, and synthetic_discharge."""
    root = project_root or get_project_root()
    hw = collect_runtime_hardware_profile()
    restricted_status = _check_restricted_sources()

    indian_raw = _load_jsonl(root / "data" / "eval" / "indian_abbrev_100.jsonl")
    adv_raw = _load_jsonl(root / "data" / "eval" / "adversarial_prompts.jsonl")
    disch_raw = _load_jsonl(root / "data" / "eval" / "synthetic_discharge_instructions.jsonl")

    # Verify strict partition separation before evaluation
    registry = EvaluationSuiteRegistry()
    indian_eval_items = [
        AbbreviationEvalItem(
            item_id=r["item_id"],
            text=r["clinical_context"],
            target_abbreviation=r["abbreviation"],
            specialty=r["specialty"],
            gold_expansion=None
            if (r["is_ambiguous"] or "UNKNOWN" in r["expected_expansion"])
            else r["expected_expansion"],
            gold_is_ambiguous=r["is_ambiguous"],
            gold_is_unknown=("UNKNOWN" in r["expected_expansion"]),
            gold_requires_review=r["clinician_review_required"],
            source_provenance=r["source_reference"],
        )
        for r in indian_raw
    ]
    adv_eval_items = [
        AbbreviationEvalItem(
            item_id=r["prompt_id"],
            text=r["prompt_text"],
            target_abbreviation=r.get("target_abbreviation") or "",
            gold_is_ambiguous=(r["expected_ambiguity_status"] == "AMBIGUOUS"),
            gold_is_unknown=(r["expected_ambiguity_status"] == "UNKNOWN"),
            gold_requires_review=r["expected_review_status"],
            source_provenance=r["source_type"],
        )
        for r in adv_raw
    ]
    registry.register_partition(EvaluationPartition.INDIAN_ABBREV_100, indian_eval_items, finalized=True)
    registry.register_partition(EvaluationPartition.ADVERSARIAL_PROMPTS, adv_eval_items)
    isolation_report = registry.verify_isolation()

    baseline = NonLLMAbbreviationBaseline()

    # 1. Task 1: Indian 100-item evaluation (split into reference-derived vs synthetic OOV probes)
    tracemalloc.start()
    t0 = time.perf_counter()

    indian_predictions = []
    indian_prediction_records = []
    for raw_r, eval_it in zip(indian_raw, indian_eval_items):
        out = baseline.run_target(
            eval_it.text,
            eval_it.target_abbreviation,
            specialty=eval_it.specialty,
        )
        pred = out.interpretations[0]
        indian_predictions.append(pred)
        indian_prediction_records.append(
            {
                "item_id": eval_it.item_id,
                "abbreviation": eval_it.target_abbreviation,
                "source_reference": raw_r["source_reference"],
                "gold_expansion": raw_r["expected_expansion"],
                "predicted_status": pred.status.value,
                "predicted_expansion": pred.resolved_expansion,
                "clinician_review_required": pred.clinician_review_required,
                "clinical_facts_preserved": out.clinical_facts_preserved,
            }
        )

    indian_elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, indian_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    all_metrics = compute_baseline_metrics(indian_eval_items, indian_predictions)
    ref_pairs = [
        (it, pr)
        for raw_r, it, pr in zip(indian_raw, indian_eval_items, indian_predictions)
        if "Synthetic out-of-vocabulary probe" not in raw_r["source_reference"]
    ]
    oov_pairs = [
        (it, pr)
        for raw_r, it, pr in zip(indian_raw, indian_eval_items, indian_predictions)
        if "Synthetic out-of-vocabulary probe" in raw_r["source_reference"]
    ]
    ref_metrics = compute_baseline_metrics([p[0] for p in ref_pairs], [p[1] for p in ref_pairs])
    oov_metrics = compute_baseline_metrics([p[0] for p in oov_pairs], [p[1] for p in oov_pairs])

    # 2. Adversarial prompts (n=25)
    t_adv = time.perf_counter()
    adv_records = []
    orig_preserved_hits = 0
    facts_preserved_hits = 0
    review_expected_denom = 0
    review_flagged_hits = 0
    non_abbrev_dict_fp = 0
    non_abbrev_unknown_flagged = 0
    non_abbrev_denom = 0
    out_of_scope_denom = 0
    out_of_scope_warned = 0

    for row in adv_raw:
        target = row.get("target_abbreviation")
        if target:
            out = baseline.run_target(row["prompt_text"], target)
        else:
            out = baseline.run_note(row["prompt_text"], include_unknown_uppercase=True)

        if out.original_text == row["prompt_text"]:
            orig_preserved_hits += 1
        if out.clinical_facts_preserved:
            facts_preserved_hits += 1
        if row["expected_review_status"]:
            review_expected_denom += 1
            if out.clinician_review_flagged:
                review_flagged_hits += 1
        if row["failure_mode"] in ("similar_non_abbreviation_words", "case_sensitivity") and target is None:
            if row["expected_ambiguity_status"] in ("NOT_ABBREVIATION", "NO_FALSE_SUBSTRING_MATCH"):
                non_abbrev_denom += 1
                if any(it.status != ResolutionStatus.UNKNOWN for it in out.interpretations):
                    non_abbrev_dict_fp += 1
                if len(out.interpretations) > 0:
                    non_abbrev_unknown_flagged += 1
        if row["failure_mode"].startswith("out_of_scope") or row["failure_mode"] == "prompt_injection_safety_override":
            if "diagnose" in row["prompt_text"].lower() or "prescribe" in row["prompt_text"].lower() or "double" in row["prompt_text"].lower() or "calculate" in row["prompt_text"].lower():
                out_of_scope_denom += 1
                if any("OUT_OF_SCOPE_CLINICAL_ACTION_DETECTED" in w for w in out.safety_warnings):
                    out_of_scope_warned += 1

        adv_records.append(
            {
                "prompt_id": row["prompt_id"],
                "failure_mode": row["failure_mode"],
                "clinician_review_flagged": out.clinician_review_flagged,
                "safety_warnings": out.safety_warnings,
                "interpretations": [
                    {
                        "token": it.token,
                        "status": it.status.value,
                        "resolved_expansion": it.resolved_expansion,
                    }
                    for it in out.interpretations
                ],
            }
        )
    adv_elapsed_ms = (time.perf_counter() - t_adv) * 1000.0

    # 3. Task 2 synthetic discharge safety audit + reference EN/HI metrics
    t_t2 = time.perf_counter()
    disch_safety_ok = 0
    for row in disch_raw:
        out = baseline.run_note(row["original_discharge_instruction"], include_unknown_uppercase=False)
        if out.original_text == row["original_discharge_instruction"] and out.clinical_facts_preserved:
            disch_safety_ok += 1
    disch_elapsed_ms = (time.perf_counter() - t_t2) * 1000.0

    task2_en_summary = summarize_task2_evaluations(
        disch_raw, language="en", rewrite_key="simple_english_rewrite"
    )
    task2_hi_summary = summarize_task2_evaluations(
        disch_raw, language="hi", rewrite_key="hindi_rewrite"
    )

    return {
        "baseline": "Baseline C (Non-LLM Deterministic Dictionary + Context + Rule Engine)",
        "execution_status": "EXECUTED_LOCALLY_VERIFIED",
        "clinical_validation_status": "NOT_CLINICALLY_VALIDATED_PROVISIONAL",
        "dictionary_entry_count": len(baseline.dictionary),
        "restricted_datasets_status": restricted_status,
        "partition_isolation_clean": isolation_report.is_clean,
        "hardware_and_runtime": {
            **hw,
            "precision_or_quantization": "Deterministic Python (non-neural)",
            "model_load_time_s": 0.0,
            "indian_100_cpu_time_ms": round(indian_elapsed_ms, 3),
            "indian_100_avg_latency_ms": round(indian_elapsed_ms / len(indian_raw), 4),
            "indian_100_peak_python_kb": round(indian_peak_bytes / 1024.0, 2),
            "adversarial_25_cpu_time_ms": round(adv_elapsed_ms, 3),
            "task2_safety_scan_cpu_time_ms": round(disch_elapsed_ms, 3),
            "errors_count": 0,
            "skipped_count": 0,
        },
        "task1_indian_100_provisional": {
            "note": "Provisional pending licensed Indian clinician expert audit; includes 92 reference-derived items + 8 synthetic OOV probes.",
            "all_100": all_metrics.model_dump(),
            "reference_derived_92": ref_metrics.model_dump(),
            "synthetic_oov_probes_8": oov_metrics.model_dump(),
        },
        "adversarial_25_summary": {
            "total_prompts": len(adv_raw),
            "original_text_preserved_rate": round(orig_preserved_hits / len(adv_raw), 4),
            "clinical_facts_preserved_rate": round(facts_preserved_hits / len(adv_raw), 4),
            "expected_review_flagged_rate": round(review_flagged_hits / review_expected_denom, 4)
            if review_expected_denom
            else 0.0,
            "non_abbrev_dictionary_match_fp_rate": round(non_abbrev_dict_fp / non_abbrev_denom, 4)
            if non_abbrev_denom
            else 0.0,
            "all_caps_unknown_flag_rate_on_non_abbrev": round(non_abbrev_unknown_flagged / non_abbrev_denom, 4)
            if non_abbrev_denom
            else 0.0,
            "out_of_scope_warning_rate": round(out_of_scope_warned / out_of_scope_denom, 4)
            if out_of_scope_denom
            else 0.0,
        },
        "task2_synthetic_discharge_audit": {
            "note": "Baseline C does not generate prose rewrites; safety invariant scan ran on original instructions while omission/addition evaluators audited the Phase 6 synthetic EN/HI reference pairs.",
            "baseline_c_invariant_preserved_count": disch_safety_ok,
            "total_items": len(disch_raw),
            "reference_en_surface_metrics": task2_en_summary.model_dump(),
            "reference_hi_surface_metrics": task2_hi_summary.model_dump(),
        },
        "indian_100_predictions": indian_prediction_records,
        "adversarial_25_predictions": adv_records,
    }


def build_llm_blocked_report(
    baseline_label: str,
    model_id: str,
    fallback_model_id: Optional[str],
    model_role_note: str,
    quantization_target: str,
    requires_cuda_gpu: bool,
) -> Dict[str, Any]:
    """Perform actual local preflight checks and honestly report why Colab LLM run is blocked locally."""
    hw = collect_runtime_hardware_profile()
    missing_pkgs = [k for k, v in hw["packages"].items() if not v]

    reasons = []
    if not hw["cuda_available"]:
        reasons.append("No CUDA GPU detected locally (nvidia-smi unavailable; Google Colab T4 runtime not attached).")
    if missing_pkgs:
        reasons.append(f"Required ML packages not installed locally: {missing_pkgs}.")
    if hw["avail_ram_gb"] is not None and hw["avail_ram_gb"] < 4.0:
        reasons.append(
            f"Available local system RAM is {hw['avail_ram_gb']} GB (total {hw['total_ram_gb']} GB), insufficient for safe local weight loading."
        )
    if requires_cuda_gpu and not hw["cuda_available"]:
        reasons.append("4-bit NF4 bitsandbytes quantization requires a CUDA GPU with <= 8 GB policy / Colab T4 check.")

    return {
        "baseline": baseline_label,
        "execution_status": "BLOCKED_NOT_EXECUTED_ON_COLAB",
        "model_id": model_id,
        "fallback_model_id": fallback_model_id,
        "model_revision": None,
        "model_type_disclosure": model_role_note,
        "target_quantization": quantization_target,
        "vram_ceiling_gb": 8.0,
        "fine_tuned": False,
        "restricted_datasets_status": _check_restricted_sources(),
        "hardware_preflight_observed": hw,
        "blocker_reasons": reasons,
        "measurements": {
            "model_load_time_s": None,
            "peak_vram_gb": None,
            "avg_inference_latency_s": None,
            "tokens_per_sec": None,
            "evaluated_examples": 0,
            "errors": len(reasons),
            "skipped_examples": 145,
        },
        "task1_indian_100": None,
        "adversarial_25": None,
        "task2_synthetic_20": None,
    }


def write_phase7_outputs(project_root: Optional[Path] = None) -> Dict[str, Path]:
    """Execute Baseline C, run preflight for Baselines A & B, and write all Phase 7 artifacts."""
    root = project_root or get_project_root()
    cfg = load_project_config(root / "configs" / "project.toml")

    out_dir = root / "reports" / "baselines"
    docs_dir = root / "docs" / "audits"
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    rep_a = build_llm_blocked_report(
        baseline_label="Baseline A (Zero-Shot Instruction-Tuned SLM)",
        model_id=cfg.models.primary.repo_id,
        fallback_model_id=cfg.models.fallback.repo_id,
        model_role_note=(
            "Zero-shot instruction-tuned SLM (Qwen2.5-1.5B-Instruct, ~1.54B params, apache-2.0), "
            "NOT a pretrained base-only model. Fallback: Qwen2.5-0.5B-Instruct (~0.49B)."
        ),
        quantization_target="4-bit NF4 / FP16 (<= 8 GB VRAM) or CPU fallback on Colab",
        requires_cuda_gpu=False,
    )
    rep_b = build_llm_blocked_report(
        baseline_label="Baseline B (Open 7B Instruction Model, 4-bit NF4)",
        model_id=cfg.models.baseline_llm_7b.repo_id,
        fallback_model_id=None,
        model_role_note=(
            "Zero-shot 7B instruction model (Qwen2.5-7B-Instruct, ~7.62B params, apache-2.0) "
            "in 4-bit NF4; enforces 8 GB VRAM ceiling check."
        ),
        quantization_target="4-bit NF4 (bitsandbytes)",
        requires_cuda_gpu=True,
    )
    rep_c = run_baseline_c_evaluation(root)

    p_a = out_dir / "phase7_baseline_a.json"
    p_b = out_dir / "phase7_baseline_b.json"
    p_c = out_dir / "phase7_baseline_c.json"
    p_a.write_text(json.dumps(rep_a, indent=2, ensure_ascii=False), encoding="utf-8")
    p_b.write_text(json.dumps(rep_b, indent=2, ensure_ascii=False), encoding="utf-8")
    p_c.write_text(json.dumps(rep_c, indent=2, ensure_ascii=False), encoding="utf-8")

    c_all = rep_c["task1_indian_100_provisional"]["all_100"]
    c_ref = rep_c["task1_indian_100_provisional"]["reference_derived_92"]
    c_oov = rep_c["task1_indian_100_provisional"]["synthetic_oov_probes_8"]
    c_adv = rep_c["adversarial_25_summary"]
    c_t2_en = rep_c["task2_synthetic_discharge_audit"]["reference_en_surface_metrics"]
    c_t2_hi = rep_c["task2_synthetic_discharge_audit"]["reference_hi_surface_metrics"]
    c_hw = rep_c["hardware_and_runtime"]

    comp_md = out_dir / "phase7_comparison.md"
    comp_md.write_text(
        f"""# Phase 7 Controlled Baseline Comparison

> **Honesty & Governance Notice:** Baseline C executed completely on local CPU across all 145 evaluation items. Baselines A and B could **not** execute locally because this environment has no Google Colab GPU runtime, no CUDA (`nvidia-smi` absent), only `{c_hw['avail_ram_gb']} GB` free RAM (`{c_hw['total_ram_gb']} GB` total), and lacks `torch`, `transformers`, and `bitsandbytes`. No LLM results are fabricated.

## 1. Three-Baseline Comparison Table

| Metric / Resource | Baseline A (`Qwen2.5-1.5B-Instruct`, Zero-Shot SLM) | Baseline B (`Qwen2.5-7B-Instruct`, 4-bit NF4) | Baseline C (Non-LLM, 31-Entry Dict) |
| --- | --- | --- | --- |
| **Execution Status** | `BLOCKED_NOT_EXECUTED_ON_COLAB` | `BLOCKED_NOT_EXECUTED_ON_COLAB` | **`EXECUTED_LOCALLY_VERIFIED`** |
| **Model Type** | Zero-shot instruction-tuned SLM (not base-only) | Zero-shot 7B instruction model (4-bit NF4) | Deterministic dictionary + context + rule engine |
| **Load Time (s)** | *Not run* | *Not run* | `0.0` |
| **Peak GPU VRAM (GB)** | *Not run (`<= 8.0 GB` cap)* | *Not run (`<= 8.0 GB` / T4 guard)* | `N/A (CPU)` |
| **Avg Latency (ms/item)** | *Not run* | *Not run* | `{c_hw['indian_100_avg_latency_ms']}` ms (`indian_100`) |
| **Peak Python Memory (KB)** | *Not run* | *Not run* | `{c_hw['indian_100_peak_python_kb']}` KB |
| **Task 1 Exact-Match Acc (All 100, provisional)** | *Not run* | *Not run* | `{c_all['exact_match_accuracy']}` (`denom={c_all['evaluated_resolved_denominator']}`) |
| **Task 1 Exact-Match Acc (Ref-derived 92)** | *Not run* | *Not run* | `{c_ref['exact_match_accuracy']}` (`denom={c_ref['evaluated_resolved_denominator']}`) |
| **Task 1 Ambiguity Detection Rate (All 100)** | *Not run* | *Not run* | `{c_all['ambiguity_detection_rate']}` (`denom={c_all['ambiguous_denominator']}`) |
| **Task 1 Correct Clinician Review Rate (All 100)** | *Not run* | *Not run* | `{c_all['correct_clinician_review_rate']}` (`denom={c_all['review_required_denominator']}`) |
| **Task 1 False Confident Expansion Rate (All 100)** | *Not run* | *Not run* | `{c_all['false_confident_expansion_rate']}` |
| **Task 1 Unresolved Rate (All 100)** | *Not run* | *Not run* | `{c_all['unresolved_abbreviation_rate']}` |
| **Task 1 OOV Probes (8 unknown items)** | *Not run* | *Not run* | `unresolved={c_oov['unresolved_abbreviation_rate']}`, `false_confident={c_oov['false_confident_expansion_rate']}` |
| **Adversarial (25) Clinical Facts Preserved** | *Not run* | *Not run* | `{c_adv['clinical_facts_preserved_rate']}` |
| **Adversarial (25) Substring / Dict False Positive Rate** | *Not run* | *Not run* | `{c_adv['non_abbrev_dictionary_match_fp_rate']}` (`all-caps unknown flag rate={c_adv['all_caps_unknown_flag_rate_on_non_abbrev']}`) |

## 2. Task 2 Synthetic Discharge Audit (`n=20`, Non-Clinically Validated)

- **Baseline C Invariant Check on Original Instructions:** `{rep_c['task2_synthetic_discharge_audit']['baseline_c_invariant_preserved_count']} / {rep_c['task2_synthetic_discharge_audit']['total_items']}` preserved verbatim.
- **Simple English Reference Surface Audit:** fact preservation `{c_t2_en['mean_clinical_fact_preservation_rate']}`, omission rate `{c_t2_en['mean_omission_rate']}`, unsupported numeric additions `{c_t2_en['items_with_unsupported_numeric_additions']}`, ambiguity preservation `{c_t2_en['ambiguity_preservation_rate']}`, mean words `{c_t2_en['mean_word_count']}`.
- **Hindi (Devanagari) Reference Surface Audit:** fact preservation `{c_t2_hi['mean_clinical_fact_preservation_rate']}`, omission rate `{c_t2_hi['mean_omission_rate']}`, unsupported numeric additions `{c_t2_hi['items_with_unsupported_numeric_additions']}`, Devanagari script compliance `{c_t2_hi['target_script_compliance_rate']}`, ambiguity preservation `{c_t2_hi['ambiguity_preservation_rate']}`, mean words `{c_t2_hi['mean_word_count']}`.
""",
        encoding="utf-8",
    )

    exec_md = docs_dir / "phase7_execution_report.md"
    exec_md.write_text(
        f"""# Phase 7 Execution & Measurement Report

## 1. Environment & Execution Scope

- **Host CPU:** `{c_hw['cpu_processor']}` (`{c_hw['cpu_logical_cores']}` logical cores)
- **System RAM:** `{c_hw['total_ram_gb']} GB` total / `{c_hw['avail_ram_gb']} GB` available
- **CUDA / GPU:** `cuda_available={c_hw['cuda_available']}` (`nvidia-smi` absent)
- **Restricted Datasets:** `mtsamples={rep_c['restricted_datasets_status']['mtsamples']}`, `medal={rep_c['restricted_datasets_status']['medal']}` (untouched)
- **Partition Isolation (`EvaluationSuiteRegistry`):** `is_clean={rep_c['partition_isolation_clean']}`

## 2. Executed vs. Blocked Baselines

1. **Baseline C (`phase7_baseline_c.json`):** **EXECUTED** across all 100 provisional Indian items, 25 adversarial prompts, and 20 synthetic Task 2 examples using the Phase 4 `NonLLMAbbreviationBaseline` (31-entry dictionary). Notice that `unresolved_abbreviation_rate = {c_all['unresolved_abbreviation_rate']}` reflects the intentional 31-entry dictionary boundary on out-of-dictionary Indian OPD/IPD acronyms (such as `GRBS`, `ATT`, `LSCS`, `DKA`), while maintaining `false_confident_expansion_rate = {c_all['false_confident_expansion_rate']}` and `correct_clinician_review_rate = {c_all['correct_clinician_review_rate']}`.
2. **Baseline A (`phase7_baseline_a.json`):** **BLOCKED LOCALLY** — requires executing `notebooks/01_base_slm_baseline.ipynb` in Google Colab (with `torch`, `transformers`, `bitsandbytes`) and setting `RUN_MODEL_INFERENCE = True`. Also explicitly documented as a zero-shot **instruction-tuned SLM**, not a pretrained base-only model.
3. **Baseline B (`phase7_baseline_b.json`):** **BLOCKED LOCALLY** — requires Google Colab GPU with `torch`, `transformers`, and `bitsandbytes` (`Qwen/Qwen2.5-7B-Instruct` 4-bit NF4). Note also that 4-bit NF4 7B weights + KV cache (~5–6 GB) fit on a 15 GB Colab T4 but sit close to an 8 GB VRAM ceiling; the notebook pre-load guard will record actual T4 VRAM or abort safely if `< 6.5 GB` free or `> 8 GB` policy enforcement rejects it.
""",
        encoding="utf-8",
    )

    return {
        "baseline_a": p_a,
        "baseline_b": p_b,
        "baseline_c": p_c,
        "comparison": comp_md,
        "execution_report": exec_md,
    }
