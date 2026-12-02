from typing import List
from pydantic import BaseModel, Field


class NavigationSkill(BaseModel):
    """
    Abstract, reusable, and versioned specification of HOW TO REACH THE CHATBOT.
    Strictly contains NO test scenarios, NO assertions, NO business rules, and NO secrets.
    """
    id: str
    version: str = "1.0.0"
    target_domain: str
    entry_url: str
    required_credential_tokens: List[str] = Field(
        default_factory=list,
        description="Environment variable tokens required for authentication (e.g. ['${PORTAL_USER}', '${PORTAL_PASS}'])"
    )
    abstract_phases: List[str] = Field(
        default_factory=lambda: [
            "AUTHENTICATION",
            "PORTAL_NAVIGATION",
            "CHATBOT_DISCOVERY",
            "READINESS_CONFIRMATION",
        ],
        description="High-level phases the NavigationAgent will traverse"
    )
    description: str = ""
