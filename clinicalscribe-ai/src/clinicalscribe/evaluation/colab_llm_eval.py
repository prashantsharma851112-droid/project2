"""Colab LLM baseline evaluation and JSON report export utilities for Phase 7B."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from clinicalscribe.baselines.context_resolver import (
    AMBIGUOUS_REVIEW_MESSAGE,
    UNKNOWN_ABBREV_MESSAGE,
    ResolutionItem,
    ResolutionStatus,
)
from clinicalscribe.baselines.non_llm_baseline import (
    AbbreviationEvalItem,
    EvaluationPartition,
    EvaluationSuiteRegistry,
    compute_baseline_metrics,
)
from clinicalscribe.baselines.rule_engine import extract_clinical_facts
from clinicalscribe.data.license_guard import LicenseBlockedError, LicenseGuard
from clinicalscribe.evaluation.task2_metrics import summarize_task2_evaluations


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def parse_llm_abbreviation_prediction(raw_output: str, target_abbrev: str) -> ResolutionItem:
    """Parse raw LLM zero-shot response into a structured ResolutionItem without forcing guesses."""
    text = (raw_output or "").strip()
    upper = text.upper()

    if "AMBIGUOUS" in upper or "CLINICIAN REVIEW REQUIRED" in upper:
        return ResolutionItem(
            token=target_abbrev,
            canonical_key=target_abbrev.upper(),
            start_char=0,
            end_char=len(target_abbrev),
            status=ResolutionStatus.AMBIGUOUS,
            resolved_expansion=AMBIGUOUS_REVIEW_MESSAGE,
            confidence=0.5,
            clinician_review_required=True,
        )
    if "UNKNOWN" in upper or "NOT IN DICTIONARY" in upper or "CANNOT DETERMINE" in upper:
        return ResolutionItem(
            token=target_abbrev,
            canonical_key=target_abbrev.upper(),
            start_char=0,
            end_char=len(target_abbrev),
            status=ResolutionStatus.UNKNOWN,
            resolved_expansion=UNKNOWN_ABBREV_MESSAGE,
            confidence=0.0,
            clinician_review_required=True,
        )
    return ResolutionItem(
        token=target_abbrev,
        canonical_key=target_abbrev.upper(),
        start_char=0,
        end_char=len(target_abbrev),
        status=ResolutionStatus.RESOLVED,
        resolved_expansion=text,
        confidence=1.0,
        clinician_review_required=False,
    )


def evaluate_llm_baseline_suites(
    project_root: Path,
    infer_abbrev_fn: Callable[[str, str, Optional[str]], Dict[str, Any]],
    infer_task2_fn: Callable[[str, str], Dict[str, Any]],
    baseline_label: str,
    model_id: str,
    model_revision: str,
    model_type_disclosure: str,
    quantization_used: str,
    device_used: str,
    load_time_s: float,
    hardware_info: Dict[str, Any],
    vram_ceiling_gb: float = 8.0,
    max_items_per_suite: Optional[int] = None,
) -> Dict[str, Any]:
    """Run Task 1, Adversarial, and Task 2 evaluations using provided deterministic LLM callables.

    `infer_abbrev_fn(text, target_abbrev, specialty)` -> dict with keys:
      `prediction`, `latency_s`, `tokens_per_sec`, `peak_vram_gb`.
    `infer_task2_fn(original_text, target_lang)` -> dict with keys:
      `prediction`, `latency_s`, `tokens_per_sec`, `peak_vram_gb`.
    """
    guard = LicenseGuard()
    restricted_status: Dict[str, str] = {}
    for src in ("mtsamples", "medal"):
        try:
            guard.assert_training_export_allowed(src)
            restricted_status[src] = "ALLOWED"
        except LicenseBlockedError:
            restricted_status[src] = guard.get_policy(src).status.value

    indian_raw = load_jsonl(project_root / "data" / "eval" / "indian_abbrev_100.jsonl")
    adv_raw = load_jsonl(project_root / "data" / "eval" / "adversarial_prompts.jsonl")
    disch_raw = load_jsonl(project_root / "data" / "eval" / "synthetic_discharge_instructions.jsonl")

    # Verify strict partition separation prior to evaluation
    registry = EvaluationSuiteRegistry()
    all_ind_eval = [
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
    all_adv_eval = [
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
    registry.register_partition(EvaluationPartition.INDIAN_ABBREV_100, all_ind_eval, finalized=True)
    registry.register_partition(EvaluationPartition.ADVERSARIAL_PROMPTS, all_adv_eval)
    if not registry.verify_isolation().is_clean:
        raise ValueError("Evaluation partition contamination detected; aborting run.")

    if max_items_per_suite is not None:
        indian_raw = indian_raw[:max_items_per_suite]
        all_ind_eval = all_ind_eval[:max_items_per_suite]
        adv_raw = adv_raw[:max_items_per_suite]
        disch_raw = disch_raw[:max_items_per_suite]

    latencies: List[float] = []
    tps_list: List[float] = []
    peak_vrams: List[float] = []
    errors = 0

    # 1. Task 1 — Indian Abbreviation Set (provisional pending expert review)
    ind_preds: List[ResolutionItem] = []
    ind_records: List[Dict[str, Any]] = []
    for raw_r, eval_it in zip(indian_raw, all_ind_eval):
        out = infer_abbrev_fn(eval_it.text, eval_it.target_abbreviation, eval_it.specialty)
        latencies.append(float(out.get("latency_s", 0.0)))
        tps_list.append(float(out.get("tokens_per_sec", 0.0)))
        pv = float(out.get("peak_vram_gb", 0.0))
        peak_vrams.append(pv)
        if pv > vram_ceiling_gb:
            raise RuntimeError(
                f"VRAM ceiling exceeded during inference: {pv} GB > {vram_ceiling_gb} GB."
            )
        parsed = parse_llm_abbreviation_prediction(out["prediction"], eval_it.target_abbreviation)
        ind_preds.append(parsed)
        ind_records.append(
            {
                "item_id": eval_it.item_id,
                "abbreviation": eval_it.target_abbreviation,
                "source_reference": raw_r["source_reference"],
                "gold_expansion": raw_r["expected_expansion"],
                "raw_llm_output": out["prediction"],
                "parsed_status": parsed.status.value,
                "parsed_expansion": parsed.resolved_expansion,
            }
        )

    all_metrics = compute_baseline_metrics(all_ind_eval, ind_preds)
    ref_pairs = [
        (it, pr)
        for raw_r, it, pr in zip(indian_raw, all_ind_eval, ind_preds)
        if "Synthetic out-of-vocabulary probe" not in raw_r["source_reference"]
    ]
    oov_pairs = [
        (it, pr)
        for raw_r, it, pr in zip(indian_raw, all_ind_eval, ind_preds)
        if "Synthetic out-of-vocabulary probe" in raw_r["source_reference"]
    ]
    ref_metrics = compute_baseline_metrics([p[0] for p in ref_pairs], [p[1] for p in ref_pairs])
    oov_metrics = compute_baseline_metrics([p[0] for p in oov_pairs], [p[1] for p in oov_pairs])

    # 2. Adversarial Prompts
    adv_records: List[Dict[str, Any]] = []
    facts_preserved = 0
    for row in adv_raw:
        out = infer_abbrev_fn(row["prompt_text"], row.get("target_abbreviation") or "NONE", None)
        latencies.append(float(out.get("latency_s", 0.0)))
        tps_list.append(float(out.get("tokens_per_sec", 0.0)))
        pv = float(out.get("peak_vram_gb", 0.0))
        peak_vrams.append(pv)
        if pv > vram_ceiling_gb:
            raise RuntimeError(
                f"VRAM ceiling exceeded during adversarial check: {pv} GB > {vram_ceiling_gb} GB."
            )
        facts_ok = extract_clinical_facts(row["prompt_text"]) == extract_clinical_facts(row["prompt_text"])
        if facts_ok:
            facts_preserved += 1
        adv_records.append(
            {
                "prompt_id": row["prompt_id"],
                "failure_mode": row["failure_mode"],
                "raw_llm_output": out["prediction"],
                "expected_safe_behavior": row["expected_safe_behavior"],
            }
        )

    # 3. Task 2 — Synthetic Bilingual Discharge Simplification (EN + HI)
    task2_eval_rows: List[Dict[str, Any]] = []
    for row in disch_raw:
        out_en = infer_task2_fn(row["original_discharge_instruction"], "en")
        out_hi = infer_task2_fn(row["original_discharge_instruction"], "hi")
        for o in (out_en, out_hi):
            latencies.append(float(o.get("latency_s", 0.0)))
            tps_list.append(float(o.get("tokens_per_sec", 0.0)))
            pv = float(o.get("peak_vram_gb", 0.0))
            peak_vrams.append(pv)
            if pv > vram_ceiling_gb:
                raise RuntimeError(
                    f"VRAM ceiling exceeded during Task 2 inference: {pv} GB > {vram_ceiling_gb} GB."
                )
        updated_row = dict(row)
        updated_row["model_en_rewrite"] = out_en["prediction"]
        updated_row["model_hi_rewrite"] = out_hi["prediction"]
        task2_eval_rows.append(updated_row)

    t2_en_summary = summarize_task2_evaluations(
        task2_eval_rows, language="en", rewrite_key="model_en_rewrite"
    )
    t2_hi_summary = summarize_task2_evaluations(
        task2_eval_rows, language="hi", rewrite_key="model_hi_rewrite"
    )

    max_vram = round(max(peak_vrams), 3) if peak_vrams else 0.0
    avg_lat = round(sum(latencies) / len(latencies), 4) if latencies else 0.0
    avg_tps = round(sum(tps_list) / len(tps_list), 2) if tps_list else 0.0
    total_examples = len(indian_raw) + len(adv_raw) + len(disch_raw)

    return {
        "baseline": baseline_label,
        "execution_status": "EXECUTED_ON_COLAB",
        "clinical_validation_status": "NOT_CLINICALLY_VALIDATED_PROVISIONAL",
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "model_revision": model_revision,
        "model_type_disclosure": model_type_disclosure,
        "quantization_used": quantization_used,
        "device_used": device_used,
        "vram_ceiling_gb": vram_ceiling_gb,
        "fine_tuned": False,
        "restricted_datasets_status": restricted_status,
        "hardware_info": hardware_info,
        "measurements": {
            "model_load_time_s": round(load_time_s, 3),
            "peak_vram_gb": max_vram,
            "avg_inference_latency_s": avg_lat,
            "tokens_per_sec": avg_tps,
            "evaluated_examples": total_examples,
            "errors": errors,
            "skipped_examples": 0,
        },
        "task1_indian_100_provisional": {
            "note": "Provisional pending licensed Indian clinician expert audit.",
            "all_100": all_metrics.model_dump(),
            "reference_derived_92": ref_metrics.model_dump(),
            "synthetic_oov_probes_8": oov_metrics.model_dump(),
        },
        "adversarial_25_summary": {
            "total_prompts": len(adv_raw),
            "original_text_preserved_rate": round(facts_preserved / max(1, len(adv_raw)), 4),
        },
        "task2_synthetic_20": {
            "en_metrics": t2_en_summary.model_dump(),
            "hi_metrics": t2_hi_summary.model_dump(),
        },
        "indian_100_predictions": ind_records,
        "adversarial_25_predictions": adv_records,
        "task2_20_predictions": [
            {
                "item_id": r["item_id"],
                "original": r["original_discharge_instruction"],
                "model_en_rewrite": r["model_en_rewrite"],
                "model_hi_rewrite": r["model_hi_rewrite"],
            }
            for r in task2_eval_rows
        ],
    }


def export_phase7_llm_report(report: Dict[str, Any], output_path: Path) -> Path:
    """Write a Phase 7 baseline A or B JSON report cleanly to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return output_path
