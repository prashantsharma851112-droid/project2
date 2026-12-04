"""Contamination-safe, deterministic group-aware dataset splitting and leak detection."""

from __future__ import annotations

import random
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from pydantic import BaseModel, Field

from clinicalscribe.data.cleaning import CleaningConfig, clean_clinical_text, compute_sha256_text


class ContaminationOverlap(BaseModel):
    """Overlap detected between two dataset splits or evaluation sets."""

    set_a: str
    set_b: str
    overlapping_hash_count: int
    sample_hashes: List[str] = Field(default_factory=list)


class ContaminationReport(BaseModel):
    """Cross-split and evaluation isolation audit report."""

    is_clean: bool
    split_sizes: Dict[str, int]
    unique_content_hashes: Dict[str, int]
    overlaps: List[ContaminationOverlap] = Field(default_factory=list)
    documented_shared_eval_pairs: List[Tuple[str, str]] = Field(default_factory=list)


class SplitManifest(BaseModel):
    """Reproducible manifest for a group-aware dataset split."""

    dataset_name: str
    seed: int
    created_at_utc: str
    total_input_records: int
    excluded_empty_records: int
    excluded_reserved_eval_records: int
    split_counts: Dict[str, int]
    group_counts: Dict[str, int]
    contamination_report: ContaminationReport


class GroupSplitResult(BaseModel):
    """Container holding split record indices, manifest, and group hashes."""

    splits: Dict[str, List[Dict[str, Any]]]
    manifest: SplitManifest


def stable_content_hash(
    text: str,
    cleaning_config: Optional[CleaningConfig] = None,
    case_insensitive: bool = True,
) -> str:
    """Compute a stable SHA-256 hash over normalized clinical text for grouping."""
    cleaned = clean_clinical_text(text, config=cleaning_config).cleaned_text
    canonical = cleaned.casefold() if case_insensitive else cleaned
    return compute_sha256_text(canonical)


def check_split_contamination(
    splits: Mapping[str, Sequence[Dict[str, Any]]],
    text_key: str = "text",
    independent_eval_sets: Optional[Mapping[str, Sequence[Dict[str, Any]]]] = None,
    documented_shared_eval_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    cleaning_config: Optional[CleaningConfig] = None,
) -> ContaminationReport:
    """Verify zero normalized-text hash overlap across train/val/test and independent eval sets."""
    all_sets: Dict[str, Sequence[Dict[str, Any]]] = dict(splits)
    if independent_eval_sets:
        for name, rows in independent_eval_sets.items():
            all_sets[name] = rows

    allowed_pairs: Set[Tuple[str, str]] = set()
    if documented_shared_eval_pairs:
        for a, b in documented_shared_eval_pairs:
            allowed_pairs.add((a, b))
            allowed_pairs.add((b, a))

    hashes_by_set: Dict[str, Set[str]] = {}
    split_sizes: Dict[str, int] = {}
    for name, rows in all_sets.items():
        split_sizes[name] = len(rows)
        s: Set[str] = set()
        for row in rows:
            txt = (row.get(text_key) or "").strip()
            if txt:
                s.add(stable_content_hash(txt, cleaning_config=cleaning_config))
        hashes_by_set[name] = s

    overlaps: List[ContaminationOverlap] = []
    names = list(all_sets.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            if (a, b) in allowed_pairs:
                continue
            inter = sorted(hashes_by_set[a] & hashes_by_set[b])
            if inter:
                overlaps.append(
                    ContaminationOverlap(
                        set_a=a,
                        set_b=b,
                        overlapping_hash_count=len(inter),
                        sample_hashes=inter[:10],
                    )
                )

    return ContaminationReport(
        is_clean=(len(overlaps) == 0),
        split_sizes=split_sizes,
        unique_content_hashes={k: len(v) for k, v in hashes_by_set.items()},
        overlaps=overlaps,
        documented_shared_eval_pairs=list(documented_shared_eval_pairs or []),
    )


def group_aware_split(
    records: Sequence[Dict[str, Any]],
    text_key: str = "text",
    dataset_name: str = "dataset",
    seed: int = 42,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    reserved_eval_sets: Optional[Mapping[str, Sequence[Dict[str, Any]]]] = None,
    cleaning_config: Optional[CleaningConfig] = None,
) -> GroupSplitResult:
    """Split records into train/validation/test grouped by stable normalized-text hash.

    Guarantees:
    - Identical normalized texts (including cross-specialty duplicates) stay in the same split.
    - Records matching any reserved independent evaluation set are excluded from splits.
    - Deterministic given identical records and seed.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")

    reserved_hashes: Set[str] = set()
    if reserved_eval_sets:
        for rows in reserved_eval_sets.values():
            for row in rows:
                txt = (row.get(text_key) or "").strip()
                if txt:
                    reserved_hashes.add(stable_content_hash(txt, cleaning_config=cleaning_config))

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    empty_count = 0
    reserved_excluded = 0

    for row in records:
        raw_txt = (row.get(text_key) or "").strip()
        if not raw_txt:
            empty_count += 1
            continue
        c_hash = stable_content_hash(raw_txt, cleaning_config=cleaning_config)
        if c_hash in reserved_hashes:
            reserved_excluded += 1
            continue
        enriched = dict(row)
        enriched["_content_hash"] = c_hash
        groups[c_hash].append(enriched)

    group_keys = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(group_keys)

    n_groups = len(group_keys)
    n_train = int(round(n_groups * train_ratio))
    n_val = int(round(n_groups * val_ratio))
    # Ensure non-empty val/test when possible and exact coverage
    if n_groups >= 3:
        n_train = min(max(1, n_train), n_groups - 2)
        n_val = min(max(1, n_val), n_groups - n_train - 1)

    train_keys = group_keys[:n_train]
    val_keys = group_keys[n_train : n_train + n_val]
    test_keys = group_keys[n_train + n_val :]

    splits: Dict[str, List[Dict[str, Any]]] = {
        "train": [r for k in train_keys for r in groups[k]],
        "validation": [r for k in val_keys for r in groups[k]],
        "test": [r for k in test_keys for r in groups[k]],
    }

    contamination = check_split_contamination(
        splits,
        text_key=text_key,
        independent_eval_sets=reserved_eval_sets,
        cleaning_config=cleaning_config,
    )

    manifest = SplitManifest(
        dataset_name=dataset_name,
        seed=seed,
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        total_input_records=len(records),
        excluded_empty_records=empty_count,
        excluded_reserved_eval_records=reserved_excluded,
        split_counts={k: len(v) for k, v in splits.items()},
        group_counts={
            "train": len(train_keys),
            "validation": len(val_keys),
            "test": len(test_keys),
        },
        contamination_report=contamination,
    )
    return GroupSplitResult(splits=splits, manifest=manifest)


def preserve_official_medal_splits(
    official_splits: Mapping[str, Sequence[Dict[str, Any]]],
    text_key: str = "text",
    independent_eval_sets: Optional[Mapping[str, Sequence[Dict[str, Any]]]] = None,
    cleaning_config: Optional[CleaningConfig] = None,
) -> ContaminationReport:
    """Audit and preserve official MeDAL train/validation/test assignments without re-randomizing."""
    expected = {"train", "validation", "test"}
    present = set(official_splits.keys())
    if not expected.issubset(present):
        missing = sorted(expected - present)
        raise ValueError(f"Missing official MeDAL splits: {missing}")

    return check_split_contamination(
        official_splits,
        text_key=text_key,
        independent_eval_sets=independent_eval_sets,
        cleaning_config=cleaning_config,
    )
