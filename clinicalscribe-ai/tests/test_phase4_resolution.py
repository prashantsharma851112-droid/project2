"""Phase 4 tests for contextual resolution, ambiguity detection, and word boundaries."""

from clinicalscribe.baselines.context_resolver import (
    AMBIGUOUS_REVIEW_MESSAGE,
    UNKNOWN_ABBREV_MESSAGE,
    ContextResolver,
    ResolutionStatus,
)


def test_known_unambiguous_and_context_dependent_resolution() -> None:
    resolver = ContextResolver()

    htn = resolver.resolve_target("Patient has HTN and takes Telmisartan 40 mg.", "HTN")
    assert htn.status == ResolutionStatus.RESOLVED
    assert htn.resolved_expansion == "hypertension"

    od_rx = resolver.resolve_target("Rx: Tab Metformin 500 mg PO OD after breakfast.", "OD")
    assert od_rx.status == ResolutionStatus.RESOLVED
    assert od_rx.resolved_expansion == "once daily (omne in die)"

    od_eye = resolver.resolve_target("Instill 2 ophthalmic drops in OD eye for vision check.", "OD")
    assert od_eye.status == ResolutionStatus.RESOLVED
    assert od_eye.resolved_expansion == "right eye (oculus dexter)"


def test_specialty_aware_resolution_and_insufficient_context_ambiguity() -> None:
    resolver = ContextResolver()

    # Same text without clues or specialty -> AMBIGUOUS
    bare_cad = resolver.resolve_target("Assessment: CAD noted.", "CAD")
    assert bare_cad.status == ResolutionStatus.AMBIGUOUS
    assert bare_cad.resolved_expansion == AMBIGUOUS_REVIEW_MESSAGE
    assert bare_cad.clinician_review_required is True

    # Specialty disambiguates cleanly
    cad_cardio = resolver.resolve_target("Assessment: CAD noted.", "CAD", specialty="cardiology")
    assert cad_cardio.status == ResolutionStatus.RESOLVED
    assert cad_cardio.resolved_expansion == "coronary artery disease"

    cad_rad = resolver.resolve_target("Assessment: CAD noted.", "CAD", specialty="radiology")
    assert cad_rad.status == ResolutionStatus.RESOLVED
    assert cad_rad.resolved_expansion == "computer-aided detection"


def test_competing_context_clues_trigger_ambiguity_not_forced_guess() -> None:
    resolver = ContextResolver()
    # Both neurology ('brain', 'mri') and cardiology ('valve', 'echo') clues appear
    mixed = "Patient with MS underwent brain MRI and cardiology echo for valve murmur."
    res = resolver.resolve_target(mixed, "MS")
    assert res.status == ResolutionStatus.AMBIGUOUS
    assert res.resolved_expansion == AMBIGUOUS_REVIEW_MESSAGE
    assert res.clinician_review_required is True
    assert len(res.candidates) >= 2


def test_unknown_abbreviation_and_word_boundary_matching() -> None:
    resolver = ContextResolver()

    # Unknown uppercase abbreviation must not be fabricated
    unk = resolver.resolve_target("Patient tested positive for XYZQ syndrome.", "XYZQ")
    assert unk.status == ResolutionStatus.UNKNOWN
    assert unk.resolved_expansion == UNKNOWN_ABBREV_MESSAGE
    assert unk.clinician_review_required is True

    # Word-boundary check: 'CODE', 'BLOOD', 'SYSTEMS', 'PERIOD' must NOT match 'OD' or 'MS'
    items = resolver.resolve_text("CODE BLOOD SYSTEMS PERIOD")
    matched_keys = {i.canonical_key for i in items}
    assert "OD" not in matched_keys
    assert "MS" not in matched_keys


def test_case_and_punctuation_handling_in_note_scan() -> None:
    resolver = ContextResolver()
    note = "Rx: Tab Augmentin 625 mg b.d., Paracetamol 500 mg s.o.s. for fever."
    items = resolver.resolve_text(note, include_unknown_uppercase=False)
    by_key = {item.canonical_key: item for item in items}
    assert by_key["BD"].status == ResolutionStatus.RESOLVED
    assert by_key["BD"].resolved_expansion == "twice daily (bis in die)"
    assert by_key["SOS"].status == ResolutionStatus.RESOLVED
