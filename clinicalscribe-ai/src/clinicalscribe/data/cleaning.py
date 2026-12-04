"""Deterministic, provenance-tracked text cleaning and mojibake detection."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


MOJIBAKE_REGEXES: Dict[str, re.Pattern[str]] = {
    "latin1_utf8_atilde": re.compile(r"Ã[\x80-\xbf\u0080-\u00ff]?"),
    "latin1_utf8_icircumflex": re.compile(r"Î[\x80-\xbf\u0080-\u00ff°±²³µ¶·¸¹º»¼½¾¿\w]?"),
    "latin1_utf8_smartquote": re.compile(r"â€[\x80-\xbf\u0080-\u00ff™œžŸ]?"),
    "unicode_replacement_char": re.compile(r"\ufffd"),
    "stray_nbsp_prefix": re.compile(r"Â[\s\u00a0°±²³µ·]"),
}

_ZERO_WIDTH_CHARS = ("\u200b", "\u200c", "\u200d", "\ufeff")


class CleaningConfig(BaseModel):
    """Configuration controlling deterministic text cleaning."""

    unicode_normalization: str = "NFC"
    normalize_line_endings: bool = True
    collapse_inline_whitespace: bool = True
    strip_line_edges: bool = True
    preserve_paragraph_breaks: bool = True
    remove_zero_width_chars: bool = True
    lowercase: bool = False  # Keep False by default to preserve clinical abbreviations


class MojibakeFinding(BaseModel):
    """Details of mojibake patterns detected in a text without altering content."""

    pattern_name: str
    matches: List[str] = Field(default_factory=list)


class CleaningRecordResult(BaseModel):
    """Cleaned text plus full transformation audit trail."""

    raw_sha256: str
    cleaned_sha256: str
    cleaned_text: str
    transformations: List[str] = Field(default_factory=list)
    mojibake_detected: bool
    mojibake_findings: List[MojibakeFinding] = Field(default_factory=list)


class FileProvenanceManifest(BaseModel):
    """Immutable provenance record for a raw input file prior to cleaning."""

    source_name: str
    file_path: str
    file_size_bytes: int
    sha256: str
    retrieval_date: str
    audited_at_utc: str
    cleaning_config: CleaningConfig


def compute_sha256_text(text: str) -> str:
    """Return hex SHA-256 digest of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def compute_sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return hex SHA-256 digest of a file without modifying it."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def build_file_provenance_manifest(
    file_path: Path,
    source_name: str,
    retrieval_date: str,
    config: Optional[CleaningConfig] = None,
) -> FileProvenanceManifest:
    """Record SHA-256, size, source, retrieval date, and config for a raw input file."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Raw input file does not exist: {file_path}")
    cfg = config or CleaningConfig()
    return FileProvenanceManifest(
        source_name=source_name,
        file_path=str(file_path),
        file_size_bytes=file_path.stat().st_size,
        sha256=compute_sha256_file(file_path),
        retrieval_date=retrieval_date,
        audited_at_utc=datetime.now(timezone.utc).isoformat(),
        cleaning_config=cfg,
    )


def decode_strict_utf8(raw_bytes: bytes) -> str:
    """Decode bytes strictly as UTF-8 without silently replacing or discarding characters."""
    return raw_bytes.decode("utf-8", errors="strict")


def detect_mojibake(text: str) -> List[MojibakeFinding]:
    """Detect probable mojibake sequences and report them separately without mutating text."""
    findings: List[MojibakeFinding] = []
    for name, pattern in MOJIBAKE_REGEXES.items():
        found = pattern.findall(text)
        if found:
            unique_samples = sorted(set(found))[:10]
            findings.append(MojibakeFinding(pattern_name=name, matches=unique_samples))
    return findings


def clean_clinical_text(
    raw_text: str,
    config: Optional[CleaningConfig] = None,
) -> CleaningRecordResult:
    """Deterministically normalize whitespace/line endings while preserving clinical tokens and punctuation.

    Explicitly avoids expanding abbreviations or altering medication dose, route, frequency, or duration.
    """
    cfg = config or CleaningConfig()
    raw_sha = compute_sha256_text(raw_text)
    transformations: List[str] = []

    text = raw_text

    if cfg.unicode_normalization:
        normalized = unicodedata.normalize(cfg.unicode_normalization, text)
        if normalized != text:
            transformations.append(f"unicode_normalize:{cfg.unicode_normalization}")
        text = normalized

    if cfg.remove_zero_width_chars:
        stripped_zw = text
        for zw in _ZERO_WIDTH_CHARS:
            stripped_zw = stripped_zw.replace(zw, "")
        if stripped_zw != text:
            transformations.append("remove_zero_width_chars")
        text = stripped_zw

    if cfg.normalize_line_endings:
        le_fixed = text.replace("\r\n", "\n").replace("\r", "\n")
        if le_fixed != text:
            transformations.append("normalize_line_endings:lf")
        text = le_fixed

    if cfg.collapse_inline_whitespace or cfg.strip_line_edges:
        lines = text.split("\n")
        new_lines: List[str] = []
        for line in lines:
            updated = line
            if cfg.collapse_inline_whitespace:
                updated = re.sub(r"[ \t\f\v]+", " ", updated)
            if cfg.strip_line_edges:
                updated = updated.strip()
            new_lines.append(updated)
        rejoined = "\n".join(new_lines)
        if cfg.preserve_paragraph_breaks:
            rejoined = re.sub(r"\n{3,}", "\n\n", rejoined)
        else:
            rejoined = re.sub(r"\n+", " ", rejoined)
        rejoined = rejoined.strip()
        if rejoined != text:
            transformations.append("normalize_whitespace")
        text = rejoined

    if cfg.lowercase:
        lowered = text.lower()
        if lowered != text:
            transformations.append("lowercase")
        text = lowered

    mojibake_findings = detect_mojibake(text)
    cleaned_sha = compute_sha256_text(text)

    return CleaningRecordResult(
        raw_sha256=raw_sha,
        cleaned_sha256=cleaned_sha,
        cleaned_text=text,
        transformations=transformations,
        mojibake_detected=bool(mojibake_findings),
        mojibake_findings=mojibake_findings,
    )
