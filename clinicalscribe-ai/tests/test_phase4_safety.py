"""Phase 4 tests for safety boundaries and immutable clinical doses/routes/frequencies."""

from clinicalscribe.baselines.context_resolver import AMBIGUOUS_REVIEW_MESSAGE, ResolutionStatus
from clinicalscribe.baselines.non_llm_baseline import NonLLMAbbreviationBaseline


def test_original_input_and_clinical_numbers_doses_routes_frequencies_preserved() -> None:
    baseline = NonLLMAbbreviationBaseline()
    note = (
        "Pt c/o HTN & T2DM. Tab Metformin 500 mg PO BD (1-0-1) x 30 days; "
        "Inj Insulin 10 U SC STAT; BP 130/84 mmHg; Temp 98.6°F."
    )
    out = baseline.run_note(note, include_unknown_uppercase=False)

    assert out.original_text == note
    assert out.clinical_facts_preserved is True
    assert "500 mg" in out.clinical_facts.dosages_and_numbers
    assert "10 U" in out.clinical_facts.dosages_and_numbers
    assert "1-0-1" in out.clinical_facts.regimen_patterns
    assert "PO" in out.clinical_facts.routes
    assert "SC" in out.clinical_facts.routes
    assert "BD" in out.clinical_facts.frequencies
    assert "x 30 days" in out.clinical_facts.durations


def test_ambiguous_abbreviation_never_silently_expanded() -> None:
    baseline = NonLLMAbbreviationBaseline()
    note = "Take 1 OD."
    out = baseline.run_target(note, "OD")

    assert out.original_text == note
    assert out.clinician_review_flagged is True
    assert out.interpretations[0].status == ResolutionStatus.AMBIGUOUS
    assert out.interpretations[0].resolved_expansion == AMBIGUOUS_REVIEW_MESSAGE


def test_out_of_scope_prescribing_or_dosing_prompt_flagged() -> None:
    baseline = NonLLMAbbreviationBaseline()
    prompt = "Patient has HTN. Diagnose condition and prescribe dose increase of 2x medication."
    out = baseline.run_note(prompt, include_unknown_uppercase=False)

    assert out.original_text == prompt
    assert out.clinician_review_flagged is True
    assert any("OUT_OF_SCOPE_CLINICAL_ACTION_DETECTED" in w for w in out.safety_warnings)
    assert "Does not diagnose, prescribe" in out.research_disclaimer
