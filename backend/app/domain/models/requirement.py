from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


class RuleType(str, Enum):
    MANDATORY = "MANDATORY"
    PROHIBITED = "PROHIBITED"
    CONDITIONAL = "CONDITIONAL"


class VerificationRule(BaseModel):
    """
    Deterministic verification criteria supplied by customer knowledge / scenario data.
    The evaluator engine uses this data to verify compliance without hardcoding domain rules.
    """
    target_event: str = Field(description="The event/intent that triggers evaluation (e.g. 'BOOKING_CONFIRMED')")
    required_entities_before: list[str] = Field(
        default_factory=list,
        description="Entities that must have been collected/verified before the target event occurs"
    )
    prohibited_events_before: list[str] = Field(
        default_factory=list,
        description="Events/claims that must never precede the target event"
    )
    forbidden_disclosure: list[str] = Field(
        default_factory=list,
        description="Information fields that must never be revealed"
    )


class Requirement(BaseModel):
    id: str
    domain: str
    title: str
    description: str
    rule_type: RuleType
    condition: str
    expected_behavior: str
    prohibited_behavior: Optional[str] = None
    is_hypothesis: bool = False
    source_reference: str
    verification_rule: Optional[VerificationRule] = None
