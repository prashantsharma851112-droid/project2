"""Licence-aware data access guard enforcing provenance and export restrictions."""

from __future__ import annotations

from enum import Enum
from typing import Dict, Optional

from pydantic import BaseModel


class DataSourceStatus(str, Enum):
    """Governance status for external or synthetic datasets."""

    APPROVED_FOR_PROPOSED_USE = "APPROVED_FOR_PROPOSED_USE"
    BLOCKED_LICENCE_NOT_VERIFIED = "BLOCKED_LICENCE_NOT_VERIFIED"
    PENDING_INSUFFICIENT_EVIDENCE = "PENDING_INSUFFICIENT_EVIDENCE"


class LicenseBlockedError(PermissionError):
    """Raised when a pipeline attempts to export a blocked or unverified dataset."""


class DataSourcePolicy(BaseModel):
    """Licence and usage policy metadata for a dataset source."""

    source_id: str
    status: DataSourceStatus
    original_source: str
    mirror_licence_claimed: str
    underlying_terms_summary: str
    training_export_allowed: bool
    public_redistribution_allowed: bool
    attribution_required: bool
    attribution_text: str = ""
    blocker_reason: str = ""


DEFAULT_DATA_SOURCE_POLICIES: Dict[str, DataSourcePolicy] = {
    "mtsamples": DataSourcePolicy(
        source_id="mtsamples",
        status=DataSourceStatus.BLOCKED_LICENCE_NOT_VERIFIED,
        original_source="https://www.mtsamples.com/",
        mirror_licence_claimed="apache-2.0 (harishnair04/mtsamples) / empty (galileo-ai)",
        underlying_terms_summary=(
            "mtsamples.com permits printing, sharing, or linking sample reports for educational purposes "
            "with attribution; does not establish permission for model training or derivative redistribution."
        ),
        training_export_allowed=False,
        public_redistribution_allowed=False,
        attribution_required=True,
        attribution_text="Source: www.mtsamples.com (educational reference examples).",
        blocker_reason=(
            "Educational sharing permission on mtsamples.com is not verified as training or "
            "derivative dataset redistribution clearance; HF mirror apache-2.0 tag is unverified."
        ),
    ),
    "medal": DataSourcePolicy(
        source_id="medal",
        status=DataSourceStatus.PENDING_INSUFFICIENT_EVIDENCE,
        original_source="https://github.com/McGill-NLP/medal & NLM PubMed/MEDLINE",
        mirror_licence_claimed="unknown (HF) / other-at (Zenodo)",
        underlying_terms_summary=(
            "NLM PubMed/MEDLINE abstracts may carry third-party publisher copyrights. "
            "NLM attribution ('Courtesy of the U.S. National Library of Medicine') is mandatory; "
            "raw abstracts must not be publicly redistributed."
        ),
        training_export_allowed=False,
        public_redistribution_allowed=False,
        attribution_required=True,
        attribution_text="Courtesy of the U.S. National Library of Medicine.",
        blocker_reason=(
            "Underlying PubMed/MEDLINE abstracts may contain third-party copyrighted material; "
            "public redistribution is prohibited and unrestricted training rights are not established."
        ),
    ),
}


class LicenseGuard:
    """Enforces dataset export restrictions before training or public distribution."""

    def __init__(self, policies: Optional[Dict[str, DataSourcePolicy]] = None) -> None:
        self._policies: Dict[str, DataSourcePolicy] = dict(
            policies if policies is not None else DEFAULT_DATA_SOURCE_POLICIES
        )

    def register_policy(self, policy: DataSourcePolicy) -> None:
        self._policies[policy.source_id] = policy

    def get_policy(self, source_id: str) -> DataSourcePolicy:
        if source_id not in self._policies:
            return DataSourcePolicy(
                source_id=source_id,
                status=DataSourceStatus.PENDING_INSUFFICIENT_EVIDENCE,
                original_source="unknown",
                mirror_licence_claimed="unknown",
                underlying_terms_summary="Unregistered data source.",
                training_export_allowed=False,
                public_redistribution_allowed=False,
                attribution_required=True,
                blocker_reason="Unregistered source defaults to PENDING_INSUFFICIENT_EVIDENCE.",
            )
        return self._policies[source_id]

    def assert_training_export_allowed(self, source_id: str) -> DataSourcePolicy:
        """Raise LicenseBlockedError unless source is APPROVED_FOR_PROPOSED_USE and export-enabled."""
        policy = self.get_policy(source_id)
        if (
            policy.status != DataSourceStatus.APPROVED_FOR_PROPOSED_USE
            or not policy.training_export_allowed
        ):
            raise LicenseBlockedError(
                f"Training export refused for '{source_id}' "
                f"(status={policy.status.value}): {policy.blocker_reason}"
            )
        return policy

    def assert_public_redistribution_allowed(self, source_id: str) -> DataSourcePolicy:
        """Raise LicenseBlockedError unless source explicitly permits public redistribution."""
        policy = self.get_policy(source_id)
        if (
            policy.status != DataSourceStatus.APPROVED_FOR_PROPOSED_USE
            or not policy.public_redistribution_allowed
        ):
            raise LicenseBlockedError(
                f"Public redistribution refused for '{source_id}' "
                f"(status={policy.status.value}): {policy.blocker_reason}"
            )
        return policy
