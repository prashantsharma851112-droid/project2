"""Phase 3 tests for deterministic cleaning, clinical preservation, and mojibake reporting."""

from pathlib import Path
import pytest

from clinicalscribe.data.cleaning import (
    CleaningConfig,
    build_file_provenance_manifest,
    clean_clinical_text,
    compute_sha256_file,
    decode_strict_utf8,
)


def test_raw_file_remains_unchanged_and_provenance_recorded(tmp_path: Path) -> None:
    raw_file = tmp_path / "raw_sample.txt"
    original_bytes = b"Tab Paracetamol 500 mg BD x 3 days\r\nBP 120/80 mmHg\r\n"
    raw_file.write_bytes(original_bytes)
    pre_hash = compute_sha256_file(raw_file)

    manifest = build_file_provenance_manifest(
        file_path=raw_file,
        source_name="synthetic_clinical",
        retrieval_date="2026-12-03",
    )
    decoded = decode_strict_utf8(raw_file.read_bytes())
    _ = clean_clinical_text(decoded)

    assert raw_file.read_bytes() == original_bytes
    assert compute_sha256_file(raw_file) == pre_hash
    assert manifest.sha256 == pre_hash
    assert manifest.file_size_bytes == len(original_bytes)
    assert manifest.source_name == "synthetic_clinical"


def test_cleaning_is_deterministic() -> None:
    cfg = CleaningConfig()
    sample = "  Pt  c/o SOB   &  CP.\r\n\r\nTab Metformin 500 mg   BD  "
    res1 = clean_clinical_text(sample, config=cfg)
    res2 = clean_clinical_text(sample, config=cfg)

    assert res1.cleaned_text == res2.cleaned_text
    assert res1.raw_sha256 == res2.raw_sha256
    assert res1.cleaned_sha256 == res2.cleaned_sha256
    assert res1.transformations == res2.transformations


def test_unicode_clinical_punctuation_abbreviations_and_doses_preserved() -> None:
    sample = (
        "Rx: Tab Augmentin 625 mg BD (1-0-1) x 5/7 PO; "
        "Inj Insulin 10 IU SC q.d. s/p CABG; Temp 98.6°F; "
        "दवा भोजन के बाद लें।"
    )
    res = clean_clinical_text(sample)
    assert "625 mg BD (1-0-1) x 5/7 PO" in res.cleaned_text
    assert "10 IU SC q.d. s/p CABG" in res.cleaned_text
    assert "98.6°F" in res.cleaned_text
    assert "दवा भोजन के बाद लें।" in res.cleaned_text
    assert res.mojibake_detected is False


def test_mojibake_detected_and_reported_without_silent_discard() -> None:
    sample = "Elevated tgfÎ² and ÃŸ-blocker therapy â€” follow up"
    res = clean_clinical_text(sample)
    assert res.mojibake_detected is True
    pattern_names = {f.pattern_name for f in res.mojibake_findings}
    assert "latin1_utf8_icircumflex" in pattern_names
    assert "latin1_utf8_atilde" in pattern_names
    assert "latin1_utf8_smartquote" in pattern_names
    # Original characters are NOT silently dropped
    assert "tgfÎ²" in res.cleaned_text


def test_strict_utf8_decoding_rejects_invalid_bytes() -> None:
    with pytest.raises(UnicodeDecodeError):
        decode_strict_utf8(b"\xff\xfeinvalid")
