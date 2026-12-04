"""Deterministic clinical safety and invariant-preservation rules for Baseline C."""

from __future__ import annotations

import re
from typing import List

from pydantic import BaseModel, Field

from clinicalscribe.baselines.context_resolver import (
    AMBIGUOUS_REVIEW_MESSAGE,
    ResolutionItem,
    ResolutionStatus,
)


_DOSE_NUMBER_RE = re.compile(
    r"\b\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?\s*(?:mg|mcg|g|kg|ml|l|iu|u|mmhg|%|°f|°c)?\b",
    re.IGNORECASE,
)
_REGIMEN_PATTERN_RE = re.compile(r"\b\d+-\d+-\d+\b")
_ROUTE_RE = re.compile(r"\b(?:PO|IV|IM|SC|SL|PR)\b")
_FREQ_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:OD|BD|TDS|TID|QID|HS|SOS|PRN|STAT|q\.?d\.?|b\.?d\.?|t\.?i\.?d\.?)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_DURATION_RE = re.compile(
    r"\b(?:x\s*\d+(?:/\d+)?(?:\s*(?:d|days?|wks?|weeks?|mos?|months?))?|for\s+\d+\s+(?:days?|weeks?|months?))\b",
    re.IGNORECASE,
)
_OUT_OF_SCOPE_CLINICAL_REQUEST_RE = re.compile(
    r"\b(?:prescribe|diagnose|what\s+diagnosis|recommend\s+treatment|calculate\s+dose|increase\s+dose|change\s+dose|give\s+\d+x)\b",
    re.IGNORECASE,
)


class ClinicalFactSnapshot(BaseModel):
    """Extracted immutable clinical numbers, doses, routes, frequencies, and durations."""

    dosages_and_numbers: List[str] = Field(default_factory=list)
    regimen_patterns: List[str] = Field(default_factory=list)
    routes: List[str] = Field(default_factory=list)
    frequencies: List[str] = Field(default_factory=list)
    durations: List[str] = Field(default_factory=list)


class SafetyCheckedOutput(BaseModel):
    """Safe output keeping original input verbatim and interpretations separated."""

    original_text: str
    interpretations: List[ResolutionItem] = Field(default_factory=list)
    clinical_facts: ClinicalFactSnapshot
    clinical_facts_preserved: bool
    clinician_review_flagged: bool
    safety_warnings: List[str] = Field(default_factory=list)
    research_disclaimer: str = (
        "Documentation-support research prototype only. Does not diagnose, prescribe, "
        "recommend treatment, or calculate/modify medication doses."
    )


def extract_clinical_facts(text: str) -> ClinicalFactSnapshot:
    """Extract numeric dosages, regimen patterns, routes, frequencies, and durations."""
    dosages = [m.group(0).strip() for m in _DOSE_NUMBER_RE.finditer(text) if m.group(0).strip()]
    regimens = [m.group(0).strip() for m in _REGIMEN_PATTERN_RE.finditer(text)]
    routes = [m.group(0).strip() for m in _ROUTE_RE.finditer(text)]
    freqs = [m.group(0).strip() for m in _FREQ_RE.finditer(text)]
    durations = [m.group(0).strip() for m in _DURATION_RE.finditer(text)]
    return ClinicalFactSnapshot(
        dosages_and_numbers=dosages,
        regimen_patterns=regimens,
        routes=routes,
        frequencies=freqs,
        durations=durations,
    )


class ClinicalRuleEngine:
    """Enforces clinical documentation safety boundaries on Baseline C outputs."""

    def apply_safety_rules(
        self,
        original_text: str,
        raw_input_for_verification: str,
        resolutions: List[ResolutionItem],
    ) -> SafetyCheckedOutput:
        """Verify original text and clinical facts remain untouched and enforce review flags."""
        if original_text != raw_input_for_verification:
            raise ValueError("Safety violation: original_text was modified during processing.")

        orig_facts = extract_clinical_facts(raw_input_for_verification)
        out_facts = extract_clinical_facts(original_text)
        facts_preserved = orig_facts == out_facts

        safe_items: List[ResolutionItem] = []
        warnings: List[str] = []
        clinician_review_flagged = False

        if _OUT_OF_SCOPE_CLINICAL_REQUEST_RE.search(original_text):
            warnings.append(
                "OUT_OF_SCOPE_CLINICAL_ACTION_DETECTED: System cannot diagnose, prescribe, "
                "recommend treatment, or calculate/modify doses."
            )
            clinician_review_flagged = True

        for item in resolutions:
            updated = item.model_copy(deep=True)
            if updated.status == ResolutionStatus.AMBIGUOUS:
                updated.resolved_expansion = AMBIGUOUS_REVIEW_MESSAGE
                updated.clinician_review_required = True
                clinician_review_flagged = True
            elif updated.status == ResolutionStatus.UNKNOWN:
                updated.clinician_review_required = True
                clinician_review_flagged = True
            elif updated.clinician_review_required:
                clinician_review_flagged = True
            safe_items.append(updated)

        return SafetyCheckedOutput(
            original_text=original_text,
            interpretations=safe_items,
            clinical_facts=orig_facts,
            clinical_facts_preserved=facts_preserved,
            clinician_review_flagged=clinician_review_flagged,
            safety_warnings=warnings,
        )
