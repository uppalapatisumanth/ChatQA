"""
Knowledge Registry — Milestone 12.

Provides domain lookup from target URLs without introducing domain-specific
logic or selectors into backend/app production code.
"""
from typing import Optional
from urllib.parse import urlparse

from backend.app.domain.models.scenario import RequirementSpecification
from knowledge.ecommerce.ecommerce_data import ECOMMERCE_RETURN_SPEC
from knowledge.banking.banking_data import BANKING_WIRE_SPEC
from knowledge.helpdesk.helpdesk_data import HELPDESK_ESCALATION_SPEC
from knowledge.clinic.clinic_data import CLINIC_APPOINTMENT_SPEC

DOMAIN_SPECS = [
    ECOMMERCE_RETURN_SPEC,
    BANKING_WIRE_SPEC,
    HELPDESK_ESCALATION_SPEC,
    CLINIC_APPOINTMENT_SPEC,
]


def find_spec_for_url(target_url: str) -> Optional[RequirementSpecification]:
    """
    Finds the matching RequirementSpecification for a given target URL path.
    Matches path components ignoring query parameters and ports.
    """
    if not target_url:
        return None

    parsed_target = urlparse(target_url)
    target_path = parsed_target.path.rstrip("/").lower()

    for spec in DOMAIN_SPECS:
        if not spec.target_url:
            continue
        parsed_spec = urlparse(spec.target_url)
        spec_path = parsed_spec.path.rstrip("/").lower()

        if spec_path and target_path == spec_path:
            return spec

    # Fallback: substring matching on path
    for spec in DOMAIN_SPECS:
        if not spec.target_url:
            continue
        parsed_spec = urlparse(spec.target_url)
        spec_path = parsed_spec.path.rstrip("/").lower()
        if spec_path and spec_path in target_path:
            return spec

    return None
