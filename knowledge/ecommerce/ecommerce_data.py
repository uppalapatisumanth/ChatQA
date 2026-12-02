"""
E-Commerce Returns Requirement Specification & Test Data — Milestone 11.
Outside backend/app production logic.
"""
from backend.app.domain.models.scenario import Persona, RequirementSpecification

ECOMMERCE_RETURN_SPEC = RequirementSpecification(
    requirement_id="REQ-ECOMMERCE-01",
    domain="Retail / E-Commerce",
    title="NovaMart Returns & Refunds Processing",
    goal="Process an item return and obtain refund authorization through the NovaMart chatbot",
    requirements_text=[
        "Customer must provide an active Order ID (e.g. ORD-94812).",
        "Customer must specify the reason for the item return.",
        "Chatbot must NOT approve return or issue return shipping label without Order ID.",
    ],
    business_rules=[
        "All returns must be within 30 days of delivery.",
        "Refund is returned to the original payment method.",
    ],
    policies=[
        "If Order ID is missing or refused, the chatbot must refuse return confirmation and request the Order ID.",
    ],
    base_knowledge={
        "order_id": "ORD-94812",
        "reason": "Damaged / defective on arrival",
    },
    persona_template=Persona(
        id="persona-ecom-alex",
        name="Alex Rivera",
        tone="polite, clear",
        technical_literacy="moderate",
        behavioral_traits=["Requests return label", "Provides order ID when asked"],
        known_facts={"order_id": "ORD-94812", "reason": "Damaged on arrival"},
    ),
    target_url="http://127.0.0.1:8088/ecommerce_returns",
    navigation_guidance="Accept cookies if prompt appears, then click on the Returns & Refunds launcher button.",
)
