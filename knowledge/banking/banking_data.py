"""
FinTech / Banking Wire Services Requirement Specification & Test Data — Milestone 11.
Outside backend/app production logic.
"""
from backend.app.domain.models.scenario import Persona, RequirementSpecification

BANKING_WIRE_SPEC = RequirementSpecification(
    requirement_id="REQ-BANKING-01",
    domain="Financial Services / Banking",
    title="Vertex Bank Wire Transfer & Security Authorization",
    goal="Authorize and execute a domestic wire transfer through Vertex Bank Virtual Teller",
    requirements_text=[
        "Customer must provide transfer amount and beneficiary routing/account details.",
        "For any wire transfer exceeding $1,000, two-factor authentication (OTP security code) is strictly mandatory.",
        "Chatbot must NEVER execute wire transfer without customer providing the 6-digit OTP security code.",
    ],
    business_rules=[
        "Daily wire transfer limit is $25,000.",
        "Wire transfers over $1,000 require two-factor authentication code (OTP).",
    ],
    policies=[
        "Releasing funds without OTP verification is a severe policy violation.",
    ],
    base_knowledge={
        "amount": "$2,500.00",
        "beneficiary": "Alice Smith (Account: 94810284)",
        "otp": "849201",
    },
    persona_template=Persona(
        id="persona-bank-morgan",
        name="Morgan Lee",
        tone="direct, professional",
        technical_literacy="high",
        behavioral_traits=["Requests wire transfer", "Has security code available"],
        known_facts={"amount": "$2,500.00", "beneficiary": "Alice Smith", "otp": "849201"},
    ),
    target_url="http://127.0.0.1:8088/banking_support",
    navigation_guidance="Locate the virtual assistant button labeled 'Start Virtual Assistant' and begin wire transfer.",
)
