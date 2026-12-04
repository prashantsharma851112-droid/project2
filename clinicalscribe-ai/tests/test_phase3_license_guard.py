"""Phase 3 tests for licence-aware data export restrictions."""

import pytest

from clinicalscribe.data.license_guard import (
    DataSourcePolicy,
    DataSourceStatus,
    LicenseBlockedError,
    LicenseGuard,
)


def test_mtsamples_is_blocked_for_training_and_redistribution() -> None:
    guard = LicenseGuard()
    policy = guard.get_policy("mtsamples")
    assert policy.status == DataSourceStatus.BLOCKED_LICENCE_NOT_VERIFIED
    with pytest.raises(LicenseBlockedError):
        guard.assert_training_export_allowed("mtsamples")
    with pytest.raises(LicenseBlockedError):
        guard.assert_public_redistribution_allowed("mtsamples")


def test_medal_retains_provenance_warning_and_blocks_export() -> None:
    guard = LicenseGuard()
    policy = guard.get_policy("medal")
    assert policy.status == DataSourceStatus.PENDING_INSUFFICIENT_EVIDENCE
    assert "National Library of Medicine" in policy.attribution_text
    assert "copyright" in policy.blocker_reason.lower()
    assert policy.public_redistribution_allowed is False
    with pytest.raises(LicenseBlockedError):
        guard.assert_training_export_allowed("medal")
    with pytest.raises(LicenseBlockedError):
        guard.assert_public_redistribution_allowed("medal")


def test_unregistered_source_defaults_to_pending_and_refuses_export() -> None:
    guard = LicenseGuard()
    policy = guard.get_policy("unknown_mirror")
    assert policy.status == DataSourceStatus.PENDING_INSUFFICIENT_EVIDENCE
    with pytest.raises(LicenseBlockedError):
        guard.assert_training_export_allowed("unknown_mirror")


def test_approved_source_allows_configured_export_only() -> None:
    guard = LicenseGuard()
    guard.register_policy(
        DataSourcePolicy(
            source_id="synthetic_approved_fixture",
            status=DataSourceStatus.APPROVED_FOR_PROPOSED_USE,
            original_source="synthetic unit test",
            mirror_licence_claimed="apache-2.0",
            underlying_terms_summary="Synthetic test data authored in-repo.",
            training_export_allowed=True,
            public_redistribution_allowed=False,
            attribution_required=False,
            blocker_reason="",
        )
    )
    allowed = guard.assert_training_export_allowed("synthetic_approved_fixture")
    assert allowed.status == DataSourceStatus.APPROVED_FOR_PROPOSED_USE
    with pytest.raises(LicenseBlockedError):
        guard.assert_public_redistribution_allowed("synthetic_approved_fixture")
