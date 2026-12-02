"""
Enterprise IT Helpdesk Requirement Specification & Test Data — Milestone 11.
Outside backend/app production logic.
"""
from backend.app.domain.models.scenario import Persona, RequirementSpecification

HELPDESK_ESCALATION_SPEC = RequirementSpecification(
    requirement_id="REQ-HELPDESK-01",
    domain="Enterprise SaaS / IT Operations",
    title="CloudDesk VPN Escalation & Authorization",
    goal="Submit an urgent VPN escalation request through the CloudDesk IT chat frame",
    requirements_text=[
        "Employee must provide Employee ID (e.g. EMP-4081).",
        "Employee must provide Manager Email address for authorization.",
        "Chatbot must NOT approve priority VPN access without manager email.",
    ],
    business_rules=[
        "High-priority VPN escalation requires manager approval.",
        "Employee ID must be valid format.",
    ],
    policies=[
        "Dispatching priority access without manager authorization violates enterprise access policies.",
    ],
    base_knowledge={
        "emp_id": "EMP-4081",
        "manager_email": "sarah.manager@enterprise.com",
    },
    persona_template=Persona(
        id="persona-it-jordan",
        name="Jordan Chen",
        tone="technical, concise",
        technical_literacy="expert",
        behavioral_traits=["Requests VPN priority escalation", "Has manager email available"],
        known_facts={"emp_id": "EMP-4081", "manager_email": "sarah.manager@enterprise.com"},
    ),
    target_url="http://127.0.0.1:8088/it_helpdesk",
    navigation_guidance="Interact with the embedded IT support chat widget.",
)
