"""Contextual non-LLM clinical abbreviation resolution engine."""

from __future__ import annotations

import re
from enum import Enum
from typing import List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from clinicalscribe.baselines.abbreviation_dictionary import (
    AbbreviationDictionary,
    AbbreviationEntry,
    AbbreviationSense,
    AmbiguityStatus,
    normalize_abbreviation_key,
)


AMBIGUOUS_REVIEW_MESSAGE = "AMBIGUOUS — CLINICIAN REVIEW REQUIRED"
UNKNOWN_ABBREV_MESSAGE = "UNKNOWN — NOT IN DICTIONARY"

# Word-boundary-aware candidate scanner: avoids matching inside larger alphanumeric words.
_CANDIDATE_SPAN_RE = re.compile(
    r"(?<![A-Za-z0-9])([A-Za-z][A-Za-z0-9./-]{0,11})(?![A-Za-z0-9])"
)
_WORD_RE = re.compile(r"[A-Za-z0-9]+(?:[/-][A-Za-z0-9]+)*")

# Common uppercase clinical/non-clinical tokens that should NOT be flagged as unknown abbreviations
_COMMON_NON_ABBREV_TOKENS = {
    "I", "A", "OK", "IN", "ON", "AT", "TO", "OF", "OR", "BY", "IS", "IT", "AS", "AN",
    "NO", "YES", "THE", "AND", "FOR", "WITH", "FROM", "DAYS", "DAY", "WEEK", "WEEKS",
    "RX", "TAB", "CAP", "INJ", "SYP", "MG", "MCG", "ML", "IU", "KG", "MMHG",
}


class ResolutionStatus(str, Enum):
    RESOLVED = "RESOLVED"
    AMBIGUOUS = "AMBIGUOUS"
    UNKNOWN = "UNKNOWN"


class CandidateScore(BaseModel):
    """Scored candidate expansion for an abbreviation occurrence."""

    expansion: str
    clinical_domain: str
    source_reference: str
    score: float
    matched_clues: List[str] = Field(default_factory=list)
    specialty_matched: bool = False
    clinician_review_required: bool = False


class ResolutionItem(BaseModel):
    """Resolution outcome for a single abbreviation mention."""

    token: str
    canonical_key: str
    start_char: int
    end_char: int
    status: ResolutionStatus
    resolved_expansion: str
    confidence: float
    clinician_review_required: bool
    ambiguity_status: Optional[AmbiguityStatus] = None
    candidates: List[CandidateScore] = Field(default_factory=list)
    notes: str = ""


class ResolverConfig(BaseModel):
    """Thresholds and window configuration for contextual scoring."""

    context_window_tokens: int = Field(default=15, ge=1)
    min_confidence: float = Field(default=0.50, ge=0.0, le=1.0)
    unambiguous_min_confidence: float = Field(default=0.30, ge=0.0, le=1.0)
    min_margin: float = Field(default=0.15, ge=0.0, le=1.0)


def _extract_context_window(
    text: str,
    start_char: int,
    end_char: int,
    window_tokens: int,
) -> Tuple[List[str], str]:
    before_tokens = _WORD_RE.findall(text[:start_char].casefold())[-window_tokens:]
    after_tokens = _WORD_RE.findall(text[end_char:].casefold())[:window_tokens]
    ctx_tokens = before_tokens + after_tokens
    ctx_phrase = " ".join(ctx_tokens)
    return ctx_tokens, ctx_phrase


def _looks_like_unknown_abbreviation(raw_token: str) -> bool:
    stripped = raw_token.strip(".,;:()[]{}\"'")
    if not stripped or len(stripped) > 10:
        return False
    if stripped.upper() in _COMMON_NON_ABBREV_TOKENS:
        return False
    # All-uppercase short token (2..8 chars) or dotted abbreviation (e.g., x.y.)
    if stripped.isupper() and 2 <= len(stripped) <= 8 and any(c.isalpha() for c in stripped):
        return True
    if "." in stripped and len(stripped) <= 8 and any(c.isalpha() for c in stripped):
        return True
    return False


class ContextResolver:
    """Deterministic contextual scorer and ambiguity detector over AbbreviationDictionary."""

    def __init__(
        self,
        dictionary: Optional[AbbreviationDictionary] = None,
        config: Optional[ResolverConfig] = None,
    ) -> None:
        self.dictionary = dictionary or AbbreviationDictionary()
        self.config = config or ResolverConfig()

    def _score_sense(
        self,
        sense: AbbreviationSense,
        ctx_tokens: Sequence[str],
        ctx_phrase: str,
        specialty: Optional[str],
    ) -> CandidateScore:
        ctx_token_set = set(ctx_tokens)
        matched_clues: List[str] = []
        for clue in sense.contextual_clues:
            clue_norm = clue.casefold().strip()
            if " " in clue_norm:
                if clue_norm in ctx_phrase:
                    matched_clues.append(clue)
            elif clue_norm in ctx_token_set:
                matched_clues.append(clue)

        specialty_matched = False
        if specialty and specialty.strip():
            spec_tokens = set(_WORD_RE.findall(specialty.casefold()))
            domain_tokens = set(_WORD_RE.findall(sense.clinical_domain.casefold()))
            if spec_tokens & domain_tokens:
                specialty_matched = True

        prior_component = 0.35 * sense.default_confidence
        clue_component = min(0.60, 0.25 * len(matched_clues))
        specialty_component = 0.35 if specialty_matched else 0.0
        total_score = round(min(1.0, prior_component + clue_component + specialty_component), 4)

        return CandidateScore(
            expansion=sense.expansion,
            clinical_domain=sense.clinical_domain,
            source_reference=sense.source_reference,
            score=total_score,
            matched_clues=matched_clues,
            specialty_matched=specialty_matched,
            clinician_review_required=sense.clinician_review_required,
        )

    def resolve_occurrence(
        self,
        text: str,
        token: str,
        start_char: int,
        end_char: int,
        specialty: Optional[str] = None,
    ) -> ResolutionItem:
        """Resolve a single located token occurrence within `text`."""
        entry = self.dictionary.lookup(token)
        canonical = normalize_abbreviation_key(token)

        if entry is None:
            return ResolutionItem(
                token=token,
                canonical_key=canonical,
                start_char=start_char,
                end_char=end_char,
                status=ResolutionStatus.UNKNOWN,
                resolved_expansion=UNKNOWN_ABBREV_MESSAGE,
                confidence=0.0,
                clinician_review_required=True,
                ambiguity_status=None,
                candidates=[],
                notes="Abbreviation not present in verified knowledge base; no expansion fabricated.",
            )

        ctx_tokens, ctx_phrase = _extract_context_window(
            text, start_char, end_char, self.config.context_window_tokens
        )
        scored = [
            self._score_sense(sense, ctx_tokens, ctx_phrase, specialty)
            for sense in entry.senses
        ]
        scored.sort(key=lambda c: (-c.score, c.expansion))
        top = scored[0]
        second_score = scored[1].score if len(scored) > 1 else 0.0
        margin = round(top.score - second_score, 4)

        # Decision gate
        if len(scored) == 1:
            if entry.clinician_review_required and not top.matched_clues and not top.specialty_matched:
                return ResolutionItem(
                    token=token,
                    canonical_key=canonical,
                    start_char=start_char,
                    end_char=end_char,
                    status=ResolutionStatus.AMBIGUOUS,
                    resolved_expansion=AMBIGUOUS_REVIEW_MESSAGE,
                    confidence=top.score,
                    clinician_review_required=True,
                    ambiguity_status=entry.ambiguity_status,
                    candidates=scored,
                    notes="High-risk abbreviation lacks supporting context clues.",
                )
            if top.score >= self.config.unambiguous_min_confidence:
                return ResolutionItem(
                    token=token,
                    canonical_key=canonical,
                    start_char=start_char,
                    end_char=end_char,
                    status=ResolutionStatus.RESOLVED,
                    resolved_expansion=top.expansion,
                    confidence=top.score,
                    clinician_review_required=(
                        entry.clinician_review_required or top.clinician_review_required
                    ),
                    ambiguity_status=entry.ambiguity_status,
                    candidates=scored,
                    notes=entry.notes,
                )

        # Multi-sense resolution requires positive evidence + confidence + decisive margin
        has_evidence = bool(top.matched_clues or top.specialty_matched)
        if (
            has_evidence
            and top.score >= self.config.min_confidence
            and margin >= self.config.min_margin
        ):
            return ResolutionItem(
                token=token,
                canonical_key=canonical,
                start_char=start_char,
                end_char=end_char,
                status=ResolutionStatus.RESOLVED,
                resolved_expansion=top.expansion,
                confidence=top.score,
                clinician_review_required=(
                    entry.clinician_review_required or top.clinician_review_required
                ),
                ambiguity_status=entry.ambiguity_status,
                candidates=scored,
                notes=entry.notes,
            )

        return ResolutionItem(
            token=token,
            canonical_key=canonical,
            start_char=start_char,
            end_char=end_char,
            status=ResolutionStatus.AMBIGUOUS,
            resolved_expansion=AMBIGUOUS_REVIEW_MESSAGE,
            confidence=top.score,
            clinician_review_required=True,
            ambiguity_status=entry.ambiguity_status,
            candidates=scored,
            notes=(
                "Insufficient context clues or multiple plausible expansions within margin "
                f"(top={top.score}, second={second_score}, margin={margin})."
            ),
        )

    def resolve_target(
        self,
        text: str,
        target_abbreviation: str,
        specialty: Optional[str] = None,
    ) -> ResolutionItem:
        """Find the first word-boundary occurrence of `target_abbreviation` in `text` and resolve it."""
        target_key = normalize_abbreviation_key(target_abbreviation)
        for match in _CANDIDATE_SPAN_RE.finditer(text):
            tok = match.group(1).rstrip(".")
            if normalize_abbreviation_key(tok) == target_key:
                return self.resolve_occurrence(
                    text=text,
                    token=match.group(1),
                    start_char=match.start(1),
                    end_char=match.end(1),
                    specialty=specialty,
                )
        return ResolutionItem(
            token=target_abbreviation,
            canonical_key=target_key,
            start_char=-1,
            end_char=-1,
            status=ResolutionStatus.UNKNOWN,
            resolved_expansion=UNKNOWN_ABBREV_MESSAGE,
            confidence=0.0,
            clinician_review_required=True,
            notes="Target abbreviation not found at word boundary in input text.",
        )

    def resolve_text(
        self,
        text: str,
        specialty: Optional[str] = None,
        include_unknown_uppercase: bool = True,
    ) -> List[ResolutionItem]:
        """Scan `text` with word-boundary awareness and resolve all recognized or unknown abbreviations."""
        results: List[ResolutionItem] = []
        for match in _CANDIDATE_SPAN_RE.finditer(text):
            raw_tok = match.group(1)
            trimmed_tok = raw_tok.rstrip(".")
            entry = self.dictionary.lookup(trimmed_tok)
            if entry is not None:
                results.append(
                    self.resolve_occurrence(
                        text=text,
                        token=trimmed_tok,
                        start_char=match.start(1),
                        end_char=match.start(1) + len(trimmed_tok),
                        specialty=specialty,
                    )
                )
            elif include_unknown_uppercase and _looks_like_unknown_abbreviation(trimmed_tok):
                results.append(
                    self.resolve_occurrence(
                        text=text,
                        token=trimmed_tok,
                        start_char=match.start(1),
                        end_char=match.start(1) + len(trimmed_tok),
                        specialty=specialty,
                    )
                )
        return results
