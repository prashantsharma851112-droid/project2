"""Evaluation metrics for abbreviation expansion, hallucination, omission, and adversarial prompts."""

from clinicalscribe.evaluation.colab_llm_eval import (
    FactualComparisonResult,
    compare_clinical_facts_against_prediction,
    evaluate_llm_baseline_suites,
    export_phase7_llm_report,
    parse_llm_abbreviation_prediction,
)
from clinicalscribe.evaluation.phase7_runner import (
    build_llm_blocked_report,
    collect_runtime_hardware_profile,
    run_baseline_c_evaluation,
    write_phase7_outputs,
)
from clinicalscribe.evaluation.task2_metrics import (
    Task2AggregateSummary,
    Task2ItemEval,
    evaluate_task2_rewrite,
    summarize_task2_evaluations,
)

__all__ = [
    "FactualComparisonResult",
    "Task2AggregateSummary",
    "Task2ItemEval",
    "build_llm_blocked_report",
    "collect_runtime_hardware_profile",
    "compare_clinical_facts_against_prediction",
    "evaluate_llm_baseline_suites",
    "evaluate_task2_rewrite",
    "export_phase7_llm_report",
    "parse_llm_abbreviation_prediction",
    "run_baseline_c_evaluation",
    "summarize_task2_evaluations",
    "write_phase7_outputs",
]
