"""Phase 4 tests for the structured abbreviation dictionary and provenance."""

from clinicalscribe.baselines.abbreviation_dictionary import (
    AbbreviationDictionary,
    AmbiguityStatus,
    normalize_abbreviation_key,
)


def test_dictionary_entries_record_provenance_and_multi_sense_support() -> None:
    dictionary = AbbreviationDictionary()
    assert len(dictionary) >= 25

    for entry in dictionary.all_entries():
        assert entry.abbreviation
        assert len(entry.senses) >= 1
        for sense in entry.senses:
            assert sense.expansion
            assert sense.clinical_domain
            assert sense.source_reference

    od_entry = dictionary.lookup("OD")
    assert od_entry is not None
    assert len(od_entry.senses) >= 3
    assert od_entry.ambiguity_status == AmbiguityStatus.HIGH_RISK_ISMP
    assert od_entry.clinician_review_required is True

    ms_entry = dictionary.lookup("MS")
    assert ms_entry is not None
    assert len(ms_entry.senses) >= 4
    assert ms_entry.ambiguity_status == AmbiguityStatus.HIGH_RISK_ISMP


def test_case_punctuation_and_case_sensitive_lookup() -> None:
    dictionary = AbbreviationDictionary()

    assert normalize_abbreviation_key("b.d.,") == "BD"
    assert dictionary.lookup("htn") is not None
    assert dictionary.lookup("b.d.") is not None

    # 'U' (ISMP error-prone for units) is case-sensitive so lowercase 'u' in prose is ignored
    assert dictionary.lookup("U") is not None
    assert dictionary.lookup("u") is None
