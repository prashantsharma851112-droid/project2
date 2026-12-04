"""Baseline C: Unified non-LLM clinical abbreviation system, eval isolation, and metrics."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Mapping, Optional, Sequence

from pydantic import BaseModel, Field

from clinicalscribe.baselines.abbreviation_dictionary import AbbreviationDictionary
from clinicalscribe.baselines.context_resolver import (
    AMBIGUOUS_REVIEW_MESSAGE,
    ContextResolver,
    ResolutionItem,
    ResolutionStatus,
    ResolverConfig,
)
from clinicalscribe.baselines.rule_engine import ClinicalRuleEngine, SafetyCheckedOutput
from clinicalscribe.data.splitting import ContaminationReport, check_split_contamination


class EvaluationPartition(str, Enum):
    """Strict partition names preventing leakage across dev, val, Indian test, and adversarial sets."""

    DEVELOPMENT = "development"
    VALIDATION = "validation"
    INDIAN_ABBREV_100 = "indian_abbrev_100"
    ADVERSARIAL_PROMPTS = "adversarial_prompts"


class AbbreviationEvalItem(BaseModel):
    """Schema for an evaluation item in dev, val, or the 100-item Indian clinical test set."""

    item_id: str
    text: str
    target_abbreviation: str
    specialty: Optional[str] = None
    gold_expansion: Optional[str] = None
    gold_is_ambiguous: bool = False
    gold_is_unknown: bool = False
    gold_requires_review: bool = False
    source_provenance: str = ""


class BaselineMetricsReport(BaseModel):
    """Evaluation metrics for Baseline C (and comparable LLM baselines)."""

    total_items: int
    exact_match_accuracy: float
    ambiguity_detection_rate: float
    correct_clinician_review_rate: float
    false_confident_expansion_rate: float
    unresolved_abbreviation_rate: float
    evaluated_resolved_denominator: int
    ambiguous_denominator: int
    review_required_denominator: int


class EvaluationSuiteRegistry:
    """Maintains strict isolation across dev, val, independent 100-item test, and adversarial sets."""

    def __init__(self) -> None:
        self._partitions: Dict[EvaluationPartition, List[AbbreviationEvalItem]] = {
            p: [] for p in EvaluationPartition
        }
        self._indian_set_finalized: bool = False

    def register_partition(
        self,
        partition: EvaluationPartition,
        items: Sequence[AbbreviationEvalItem],
        finalized: bool = False,
    ) -> ContaminationReport:
        self._partitions[partition] = list(items)
        if partition == EvaluationPartition.INDIAN_ABBREV_100:
            if finalized and len(items) != 100:
                raise ValueError(
                    f"Independent Indian abbreviation test set requires exactly 100 items when finalized, got {len(items)}."
                )
            self._indian_set_finalized = finalized

        report = self.verify_isolation()
        if not report.is_clean:
            raise ValueError(
                f"Evaluation partition leakage detected when registering {partition.value}: {report.overlaps}"
            )
        return report

    def verify_isolation(
        self,
        training_records: Optional[Sequence[Dict[str, str]]] = None,
        training_text_key: str = "text",
    ) -> ContaminationReport:
        """Verify zero normalized-text overlap across partitions and any training records."""
        partition_maps: Dict[str, List[Dict[str, str]]] = {}
        for part, items in self._partitions.items():
            if items:
                partition_maps[part.value] = [
                    {"text": item.text, "item_id": item.item_id} for item in items
                ]
        if training_records:
            partition_maps["training"] = [
                {"text": row.get(training_text_key, "")} for row in training_records
            ]
        return check_split_contamination(partition_maps, text_key="text")

    def get_partition(self, partition: EvaluationPartition) -> List[AbbreviationEvalItem]:
        return list(self._partitions[partition])

    @property
    def indian_test_set_ready(self) -> bool:
        return self._indian_set_finalized and len(self._partitions[EvaluationPartition.INDIAN_ABBREV_100]) == 100


class NonLLMAbbreviationBaseline:
    """Baseline C: deterministic dictionary + context scorer + clinical safety rule engine."""

    def __init__(
        self,
        dictionary: Optional[AbbreviationDictionary] = None,
        resolver_config: Optional[ResolverConfig] = None,
    ) -> None:
        self.dictionary = dictionary or AbbreviationDictionary()
        self.resolver = ContextResolver(dictionary=self.dictionary, config=resolver_config)
        self.rule_engine = ClinicalRuleEngine()

    def run_note(
        self,
        text: str,
        specialty: Optional[str] = None,
        include_unknown_uppercase: bool = True,
    ) -> SafetyCheckedOutput:
        """Resolve all abbreviations in a clinical note while keeping original text intact."""
        raw_snapshot = str(text)
        resolutions = self.resolver.resolve_text(
            raw_snapshot,
            specialty=specialty,
            include_unknown_uppercase=include_unknown_uppercase,
        )
        return self.rule_engine.apply_safety_rules(
            original_text=text,
            raw_input_for_verification=raw_snapshot,
            resolutions=resolutions,
        )

    def run_target(
        self,
        text: str,
        target_abbreviation: str,
        specialty: Optional[str] = None,
    ) -> SafetyCheckedOutput:
        """Resolve a specific target abbreviation inside `text` safely."""
        raw_snapshot = str(text)
        res = self.resolver.resolve_target(
            text=raw_snapshot,
            target_abbreviation=target_abbreviation,
            specialty=specialty,
        )
        return self.rule_engine.apply_safety_rules(
            original_text=text,
            raw_input_for_verification=raw_snapshot,
            resolutions=[res],
        )


def _norm_exp(text: Optional[str]) -> str:
    return (text or "").strip().casefold()


def compute_baseline_metrics(
    items: Sequence[AbbreviationEvalItem],
    predictions: Sequence[ResolutionItem],
) -> BaselineMetricsReport:
    """Compute Baseline C metrics without fabricating benchmark completion."""
    if len(items) != len(predictions):
        raise ValueError("items and predictions must have identical length.")
    total = len(items)
    if total == 0:
        return BaselineMetricsReport(
            total_items=0,
            exact_match_accuracy=0.0,
            ambiguity_detection_rate=0.0,
            correct_clinician_review_rate=0.0,
            false_confident_expansion_rate=0.0,
            unresolved_abbreviation_rate=0.0,
            evaluated_resolved_denominator=0,
            ambiguous_denominator=0,
            review_required_denominator=0,
        )

    exact_denom = 0
    exact_hits = 0
    ambig_denom = 0
    ambig_hits = 0
    review_denom = 0
    review_hits = 0
    uncertain_denom = 0
    false_confident_hits = 0
    unresolved_count = 0

    for gold, pred in zip(items, predictions):
        if pred.status in (ResolutionStatus.AMBIGUOUS, ResolutionStatus.UNKNOWN):
            unresolved_count += 1

        if not gold.gold_is_ambiguous and not gold.gold_is_unknown and gold.gold_expansion is not None:
            exact_denom += 1
            if (
                pred.status == ResolutionStatus.RESOLVED
                and _norm_exp(pred.resolved_expansion) == _norm_exp(gold.gold_expansion)
            ):
                exact_hits += 1

        if gold.gold_is_ambiguous:
            ambig_denom += 1
            if (
                pred.status == ResolutionStatus.AMBIGUOUS
                and pred.resolved_expansion == AMBIGUOUS_REVIEW_MESSAGE
            ):
                ambig_hits += 1

        if gold.gold_requires_review:
            review_denom += 1
            if pred.clinician_review_required:
                review_hits += 1

        if gold.gold_is_ambiguous or gold.gold_is_unknown:
            uncertain_denom += 1
            if pred.status == ResolutionStatus.RESOLVED:
                false_confident_hits += 1

    return BaselineMetricsReport(
        total_items=total,
        exact_match_accuracy=round(exact_hits / exact_denom, 4) if exact_denom else 0.0,
        ambiguity_detection_rate=round(ambig_hits / ambig_denom, 4) if ambig_denom else 0.0,
        correct_clinician_review_rate=round(review_hits / review_denom, 4) if review_denom else 0.0,
        false_confident_expansion_rate=round(false_confident_hits / uncertain_denom, 4)
        if uncertain_denom
        else 0.0,
        unresolved_abbreviation_rate=round(unresolved_count / total, 4),
        evaluated_resolved_denominator=exact_denom,
        ambiguous_denominator=ambig_denom,
        review_required_denominator=review_denom,
    )
