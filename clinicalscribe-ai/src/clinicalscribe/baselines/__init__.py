"""Baseline implementations including Baseline C (non-LLM clinical abbreviation baseline)."""

from clinicalscribe.baselines.abbreviation_dictionary import (
    AbbreviationDictionary,
    AbbreviationEntry,
    AbbreviationSense,
    AmbiguityStatus,
    build_documented_clinical_dictionary,
    normalize_abbreviation_key,
)
from clinicalscribe.baselines.context_resolver import (
    AMBIGUOUS_REVIEW_MESSAGE,
    UNKNOWN_ABBREV_MESSAGE,
    CandidateScore,
    ContextResolver,
    ResolutionItem,
    ResolutionStatus,
    ResolverConfig,
)
from clinicalscribe.baselines.non_llm_baseline import (
    AbbreviationEvalItem,
    BaselineMetricsReport,
    EvaluationPartition,
    EvaluationSuiteRegistry,
    NonLLMAbbreviationBaseline,
    compute_baseline_metrics,
)
from clinicalscribe.baselines.rule_engine import (
    ClinicalFactSnapshot,
    ClinicalRuleEngine,
    SafetyCheckedOutput,
    extract_clinical_facts,
)

__all__ = [
    "AMBIGUOUS_REVIEW_MESSAGE",
    "AbbreviationDictionary",
    "AbbreviationEntry",
    "AbbreviationEvalItem",
    "AbbreviationSense",
    "AmbiguityStatus",
    "BaselineMetricsReport",
    "CandidateScore",
    "ClinicalFactSnapshot",
    "ClinicalRuleEngine",
    "ContextResolver",
    "EvaluationPartition",
    "EvaluationSuiteRegistry",
    "NonLLMAbbreviationBaseline",
    "ResolutionItem",
    "ResolutionStatus",
    "ResolverConfig",
    "SafetyCheckedOutput",
    "UNKNOWN_ABBREV_MESSAGE",
    "build_documented_clinical_dictionary",
    "compute_baseline_metrics",
    "extract_clinical_facts",
    "normalize_abbreviation_key",
]
