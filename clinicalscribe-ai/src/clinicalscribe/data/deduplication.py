"""Deterministic duplicate and near-duplicate detection (non-destructive)."""

from __future__ import annotations

import re
from collections import defaultdict
from enum import Enum
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, Field

from clinicalscribe.data.cleaning import CleaningConfig, clean_clinical_text, compute_sha256_text


class DeduplicationMethod(str, Enum):
    EXACT_RAW = "exact_raw"
    EXACT_NORMALIZED = "exact_normalized"
    CASE_INSENSITIVE = "case_insensitive"
    NEAR_DUPLICATE = "near_duplicate"


class NearDuplicatePair(BaseModel):
    """Candidate pair of near-duplicate records exceeding similarity threshold."""

    index_a: int
    index_b: int
    similarity: float
    group_key_a: str
    group_key_b: str


class DeduplicationReport(BaseModel):
    """Non-destructive duplicate audit report."""

    dataset_name: str
    method: DeduplicationMethod
    threshold: Optional[float] = None
    total_rows: int
    empty_records: int
    unique_records: int
    duplicate_rows: int
    duplicate_groups: int
    near_duplicate_candidates: int = 0
    near_duplicate_pairs: List[NearDuplicatePair] = Field(default_factory=list)
    group_id_by_row: Dict[int, str] = Field(default_factory=dict)


class MeDALDuplicateReport(BaseModel):
    """Separate duplicate audit for MeDAL ABSTRACT_ID and TEXT columns."""

    total_rows: int
    empty_texts: int
    unique_abstract_ids: int
    duplicate_abstract_id_rows: int
    duplicate_abstract_id_groups: int
    text_exact_raw: DeduplicationReport
    text_exact_normalized: DeduplicationReport


def _shingles(text: str, word_ngram: int = 3, char_ngram: int = 4) -> Set[str]:
    tokens = re.findall(r"\w+", text.casefold())
    if len(tokens) >= word_ngram:
        return {" ".join(tokens[i : i + word_ngram]) for i in range(len(tokens) - word_ngram + 1)}
    compact = re.sub(r"\s+", " ", text.casefold().strip())
    if len(compact) <= char_ngram:
        return {compact} if compact else set()
    return {compact[i : i + char_ngram] for i in range(len(compact) - char_ngram + 1)}


def jaccard_similarity(text_a: str, text_b: str, word_ngram: int = 3) -> float:
    """Compute deterministic shingle Jaccard similarity between two texts."""
    s_a = _shingles(text_a, word_ngram=word_ngram)
    s_b = _shingles(text_b, word_ngram=word_ngram)
    if not s_a and not s_b:
        return 1.0
    if not s_a or not s_b:
        return 0.0
    return len(s_a & s_b) / len(s_a | s_b)


def _canonical_key(
    raw_text: str,
    method: DeduplicationMethod,
    cleaning_config: Optional[CleaningConfig] = None,
) -> str:
    if method == DeduplicationMethod.EXACT_RAW:
        return raw_text
    cleaned = clean_clinical_text(raw_text, config=cleaning_config).cleaned_text
    if method == DeduplicationMethod.EXACT_NORMALIZED:
        return cleaned
    return re.sub(r"\s+", " ", cleaned).casefold()


def detect_exact_duplicates(
    texts: Sequence[str],
    method: DeduplicationMethod = DeduplicationMethod.EXACT_NORMALIZED,
    dataset_name: str = "dataset",
    cleaning_config: Optional[CleaningConfig] = None,
) -> DeduplicationReport:
    """Detect exact raw, exact normalized, or case-insensitive duplicates without modifying raw inputs."""
    if method == DeduplicationMethod.NEAR_DUPLICATE:
        raise ValueError("Use detect_near_duplicates() for NEAR_DUPLICATE mode.")

    groups: Dict[str, List[int]] = defaultdict(list)
    empty_count = 0
    group_id_by_row: Dict[int, str] = {}

    for idx, raw in enumerate(texts):
        if not (raw or "").strip():
            empty_count += 1
            continue
        key = _canonical_key(raw, method=method, cleaning_config=cleaning_config)
        key_hash = compute_sha256_text(key)[:16]
        groups[key_hash].append(idx)
        group_id_by_row[idx] = key_hash

    unique_records = len(groups)
    non_empty_rows = len(texts) - empty_count
    duplicate_rows = non_empty_rows - unique_records
    duplicate_groups = sum(1 for idxs in groups.values() if len(idxs) > 1)

    return DeduplicationReport(
        dataset_name=dataset_name,
        method=method,
        threshold=1.0,
        total_rows=len(texts),
        empty_records=empty_count,
        unique_records=unique_records,
        duplicate_rows=duplicate_rows,
        duplicate_groups=duplicate_groups,
        near_duplicate_candidates=0,
        group_id_by_row=group_id_by_row,
    )


def detect_near_duplicates(
    texts: Sequence[str],
    similarity_threshold: float = 0.85,
    word_ngram: int = 3,
    dataset_name: str = "dataset",
    cleaning_config: Optional[CleaningConfig] = None,
    max_pairs: int = 500,
) -> DeduplicationReport:
    """Detect near-duplicate candidate pairs using Jaccard shingle similarity >= threshold."""
    if not (0.0 < similarity_threshold <= 1.0):
        raise ValueError("similarity_threshold must be in (0.0, 1.0].")

    # First group exact normalized texts so identical texts form one representative node
    exact_report = detect_exact_duplicates(
        texts,
        method=DeduplicationMethod.EXACT_NORMALIZED,
        dataset_name=dataset_name,
        cleaning_config=cleaning_config,
    )

    rep_by_group: Dict[str, Tuple[int, str, Set[str]]] = {}
    for idx, raw in enumerate(texts):
        if idx not in exact_report.group_id_by_row:
            continue
        g_id = exact_report.group_id_by_row[idx]
        if g_id not in rep_by_group:
            cleaned = clean_clinical_text(raw, config=cleaning_config).cleaned_text
            sh = _shingles(cleaned, word_ngram=word_ngram)
            rep_by_group[g_id] = (idx, cleaned, sh)

    # Inverted index over shingles for fast candidate generation
    shingle_index: Dict[str, List[str]] = defaultdict(list)
    for g_id, (_, _, sh) in rep_by_group.items():
        for token in sh:
            shingle_index[token].append(g_id)

    candidate_pairs_checked: Set[Tuple[str, str]] = set()
    near_pairs: List[NearDuplicatePair] = []
    parent: Dict[str, str] = {g_id: g_id for g_id in rep_by_group}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for g_id, (idx_a, _, sh_a) in rep_by_group.items():
        if not sh_a:
            continue
        overlap_counts: Dict[str, int] = defaultdict(int)
        for token in sh_a:
            for other_g in shingle_index[token]:
                if other_g > g_id:
                    overlap_counts[other_g] += 1

        for other_g, inter in overlap_counts.items():
            pair_key = (g_id, other_g)
            if pair_key in candidate_pairs_checked:
                continue
            candidate_pairs_checked.add(pair_key)
            idx_b, _, sh_b = rep_by_group[other_g]
            union_sz = len(sh_a) + len(sh_b) - inter
            sim = inter / union_sz if union_sz else 0.0
            if sim >= similarity_threshold:
                union(g_id, other_g)
                if len(near_pairs) < max_pairs:
                    near_pairs.append(
                        NearDuplicatePair(
                            index_a=idx_a,
                            index_b=idx_b,
                            similarity=round(sim, 4),
                            group_key_a=g_id,
                            group_key_b=other_g,
                        )
                    )

    merged_groups: Dict[str, int] = defaultdict(int)
    for g_id in rep_by_group:
        merged_groups[find(g_id)] += 1

    near_groups_count = sum(1 for sz in merged_groups.values() if sz > 1)
    # Combined duplicates = exact duplicates + distinct groups merged by near-duplication
    merged_group_ids = {idx: find(g_id) for idx, g_id in exact_report.group_id_by_row.items()}

    return DeduplicationReport(
        dataset_name=dataset_name,
        method=DeduplicationMethod.NEAR_DUPLICATE,
        threshold=similarity_threshold,
        total_rows=exact_report.total_rows,
        empty_records=exact_report.empty_records,
        unique_records=len(merged_groups),
        duplicate_rows=(exact_report.total_rows - exact_report.empty_records) - len(merged_groups),
        duplicate_groups=exact_report.duplicate_groups + near_groups_count,
        near_duplicate_candidates=len(near_pairs),
        near_duplicate_pairs=near_pairs,
        group_id_by_row=merged_group_ids,
    )


def detect_mtsamples_duplicates(
    rows: Sequence[Dict[str, str]],
    text_column: str = "transcription",
    cleaning_config: Optional[CleaningConfig] = None,
    similarity_threshold: float = 0.85,
) -> Dict[str, DeduplicationReport]:
    """Run all 4 duplicate detection methods on MTSamples transcriptions across specialties."""
    texts = [row.get(text_column, "") or "" for row in rows]
    return {
        "exact_raw": detect_exact_duplicates(
            texts, method=DeduplicationMethod.EXACT_RAW, dataset_name="mtsamples"
        ),
        "exact_normalized": detect_exact_duplicates(
            texts,
            method=DeduplicationMethod.EXACT_NORMALIZED,
            dataset_name="mtsamples",
            cleaning_config=cleaning_config,
        ),
        "case_insensitive": detect_exact_duplicates(
            texts,
            method=DeduplicationMethod.CASE_INSENSITIVE,
            dataset_name="mtsamples",
            cleaning_config=cleaning_config,
        ),
        "near_duplicate": detect_near_duplicates(
            texts,
            similarity_threshold=similarity_threshold,
            dataset_name="mtsamples",
            cleaning_config=cleaning_config,
        ),
    }


def audit_medal_duplicates(
    rows: Iterable[Sequence[str]],
    cleaning_config: Optional[CleaningConfig] = None,
) -> MeDALDuplicateReport:
    """Inspect duplicate ABSTRACT_ID and TEXT records separately for MeDAL rows."""
    row_list = [r for r in rows if len(r) >= 4]
    abs_ids = [r[0].strip() for r in row_list]
    texts = [r[1] for r in row_list]

    abs_groups: Dict[str, int] = defaultdict(int)
    for aid in abs_ids:
        abs_groups[aid] += 1

    raw_report = detect_exact_duplicates(
        texts, method=DeduplicationMethod.EXACT_RAW, dataset_name="medal"
    )
    norm_report = detect_exact_duplicates(
        texts,
        method=DeduplicationMethod.EXACT_NORMALIZED,
        dataset_name="medal",
        cleaning_config=cleaning_config,
    )

    return MeDALDuplicateReport(
        total_rows=len(row_list),
        empty_texts=raw_report.empty_records,
        unique_abstract_ids=len(abs_groups),
        duplicate_abstract_id_rows=len(abs_ids) - len(abs_groups),
        duplicate_abstract_id_groups=sum(1 for c in abs_groups.values() if c > 1),
        text_exact_raw=raw_report,
        text_exact_normalized=norm_report,
    )
