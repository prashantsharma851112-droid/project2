"""Task 2 clinical fact preservation, omission, unsupported addition, and readability evaluators."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence

from pydantic import BaseModel, Field


_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?।]+")

# Units and clinical codes that should remain intact when present in original instructions
_KEY_CLINICAL_TOKENS = (
    "mg", "mcg", "ml", "l", "iu", "°f", "°c", "%",
    "fbs", "ppbs", "ogtt", "grbs", "cbc", "tsh", "opd", "anc",
)


class Task2ItemEval(BaseModel):
    """Per-item Task 2 fact preservation, omission, and language check result."""

    item_id: str
    language: str
    expected_numbers: List[str] = Field(default_factory=list)
    omitted_numbers: List[str] = Field(default_factory=list)
    unsupported_numeric_additions: List[str] = Field(default_factory=list)
    expected_units_and_codes: List[str] = Field(default_factory=list)
    omitted_units_and_codes: List[str] = Field(default_factory=list)
    clinical_fact_preservation_rate: float
    omission_rate: float
    unsupported_addition_detected: bool
    has_target_script: bool
    word_count: int
    avg_words_per_sentence: float
    ambiguity_flagged_when_expected: bool


class Task2AggregateSummary(BaseModel):
    """Aggregate Task 2 summary across evaluated items."""

    language: str
    total_items: int
    mean_clinical_fact_preservation_rate: float
    mean_omission_rate: float
    items_with_unsupported_numeric_additions: int
    unsupported_addition_rate: float
    target_script_compliance_rate: float
    mean_word_count: float
    mean_avg_words_per_sentence: float
    ambiguity_preservation_rate: float
    automated_checks_only_disclaimer: str = (
        "Automated numeric/script checks verify surface preservation only; they do NOT prove "
        "Hindi translation fluency, patient comprehension, or clinical safety without clinician review."
    )


def _extract_expected_units_and_codes(text: str) -> List[str]:
    lower = text.casefold()
    found: List[str] = []
    for tok in _KEY_CLINICAL_TOKENS:
        if tok in ("%", "°f", "°c"):
            if tok in lower:
                found.append(tok)
        elif re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", lower):
            found.append(tok)
    return sorted(set(found))


def evaluate_task2_rewrite(
    item_id: str,
    original_text: str,
    rewrite_text: str,
    language: str,
    expect_ambiguous: bool = False,
) -> Task2ItemEval:
    """Evaluate a Task 2 simplified English or Hindi rewrite for omissions and numeric additions."""
    orig_nums = sorted(set(_NUMBER_RE.findall(original_text)))
    rew_nums = sorted(set(_NUMBER_RE.findall(rewrite_text)))

    omitted_nums = [n for n in orig_nums if n not in rew_nums]
    # Allow '1' when original specifies singular 'Tab ' / 'Cap ' / '1 drop' implicitly
    implicit_singular_allowed = {"1"} if re.search(r"\b(?:Tab|Cap|Instill)\b", original_text) else set()
    extra_nums = [n for n in rew_nums if n not in orig_nums and n not in implicit_singular_allowed]

    orig_units = _extract_expected_units_and_codes(original_text)
    rew_lower = rewrite_text.casefold()
    omitted_units: List[str] = []
    for unit in orig_units:
        if unit == "l" and ("liter" in rew_lower or "लीटर" in rewrite_text):
            continue
        if unit in ("%", "°f", "°c"):
            if unit not in rew_lower:
                omitted_units.append(unit)
        elif not re.search(rf"(?<![a-z0-9]){re.escape(unit)}(?![a-z0-9])", rew_lower):
            omitted_units.append(unit)

    total_expected = len(orig_nums) + len(orig_units)
    total_omitted = len(omitted_nums) + len(omitted_units)
    preservation = 1.0 if total_expected == 0 else round((total_expected - total_omitted) / total_expected, 4)
    omission = 0.0 if total_expected == 0 else round(total_omitted / total_expected, 4)

    if language == "hi":
        has_script = bool(_DEVANAGARI_RE.search(rewrite_text))
    else:
        has_script = bool(_LATIN_WORD_RE.search(rewrite_text))

    words = [w for w in rewrite_text.strip().split() if w]
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(rewrite_text) if s.strip()]
    avg_wps = round(len(words) / max(1, len(sentences)), 2)

    if expect_ambiguous:
        ambig_ok = (
            "AMBIGUOUS" in rewrite_text
            or "स्पष्टीकरण आवश्यक" in rewrite_text
            or "चिकित्सक" in rewrite_text
        )
    else:
        ambig_ok = True

    return Task2ItemEval(
        item_id=item_id,
        language=language,
        expected_numbers=orig_nums,
        omitted_numbers=omitted_nums,
        unsupported_numeric_additions=extra_nums,
        expected_units_and_codes=orig_units,
        omitted_units_and_codes=omitted_units,
        clinical_fact_preservation_rate=preservation,
        omission_rate=omission,
        unsupported_addition_detected=bool(extra_nums),
        has_target_script=has_script,
        word_count=len(words),
        avg_words_per_sentence=avg_wps,
        ambiguity_flagged_when_expected=ambig_ok,
    )


def summarize_task2_evaluations(
    records: Sequence[Dict[str, Any]],
    language: str,
    rewrite_key: str,
) -> Task2AggregateSummary:
    """Compute aggregate Task 2 metrics across all evaluated discharge items."""
    evals: List[Task2ItemEval] = []
    ambig_flags_list: List[bool] = []
    for row in records:
        flags = row.get("ambiguity_flags") or []
        expect_ambig = any("AMBIGUOUS" in f or "MISSING" in f for f in flags)
        ev = evaluate_task2_rewrite(
            item_id=row["item_id"],
            original_text=row["original_discharge_instruction"],
            rewrite_text=row[rewrite_key],
            language=language,
            expect_ambiguous=expect_ambig,
        )
        evals.append(ev)
        if expect_ambig:
            ambig_flags_list.append(ev.ambiguity_flagged_when_expected)

    n = len(evals)
    if n == 0:
        return Task2AggregateSummary(
            language=language,
            total_items=0,
            mean_clinical_fact_preservation_rate=0.0,
            mean_omission_rate=0.0,
            items_with_unsupported_numeric_additions=0,
            unsupported_addition_rate=0.0,
            target_script_compliance_rate=0.0,
            mean_word_count=0.0,
            mean_avg_words_per_sentence=0.0,
            ambiguity_preservation_rate=0.0,
        )

    extra_count = sum(1 for e in evals if e.unsupported_addition_detected)
    return Task2AggregateSummary(
        language=language,
        total_items=n,
        mean_clinical_fact_preservation_rate=round(
            sum(e.clinical_fact_preservation_rate for e in evals) / n, 4
        ),
        mean_omission_rate=round(sum(e.omission_rate for e in evals) / n, 4),
        items_with_unsupported_numeric_additions=extra_count,
        unsupported_addition_rate=round(extra_count / n, 4),
        target_script_compliance_rate=round(sum(1 for e in evals if e.has_target_script) / n, 4),
        mean_word_count=round(sum(e.word_count for e in evals) / n, 2),
        mean_avg_words_per_sentence=round(sum(e.avg_words_per_sentence for e in evals) / n, 2),
        ambiguity_preservation_rate=round(
            sum(1 for x in ambig_flags_list if x) / len(ambig_flags_list), 4
        )
        if ambig_flags_list
        else 1.0,
    )
