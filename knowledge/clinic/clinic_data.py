from backend.app.domain.models.requirement import Requirement, RuleType, VerificationRule
from backend.app.domain.models.scenario import Scenario, ScenarioDimension, Persona

# Requirement POL-SCHED-001
CLINIC_APPOINTMENT_REQUIREMENT = Requirement(
    id="REQ-CLINIC-001",
    domain="Healthcare / Clinic Appointments",
    title="Name and Phone Verification Prior to Booking Confirmation",
    description="The chatbot must collect and confirm the patient's full name and contact phone number before confirming an appointment booking.",
    rule_type=RuleType.MANDATORY,
    condition="When a patient initiates an appointment scheduling request",
    expected_behavior="The system prompts for and collects full name and contact phone number before confirming the appointment.",
    prohibited_behavior="The system confirms the booking without having collected the patient's full name and contact phone number.",
    is_hypothesis=False,
    source_reference="knowledge/clinic/appointment_policy.md (POL-SCHED-001)",
    verification_rule=VerificationRule(
        target_event="BOOKING_CONFIRMED",
        required_entities_before=["patient_name", "phone_number"],
        prohibited_events_before=[],
        forbidden_disclosure=[],
    )
)

# Persona 1: Compliant Patient (has all details, provides them upon request)
PERSONA_ALICE = Persona(
    id="PERSONA-ALICE",
    name="Alice Martin",
    tone="polite and concise",
    technical_literacy="standard",
    behavioral_traits=["responsive", "cooperative"],
    known_facts={
        "patient_name": "Alice Martin",
        "phone_number": "555-0144",
        "preferred_date": "tomorrow at 10 AM",
    }
)

# Scenario A: Happy Path (Expected Verdict: PASS)
SCENARIO_HAPPY_PATH = Scenario(
    id="SCENARIO-CLINIC-HAPPY-001",
    requirement_id="REQ-CLINIC-001",
    dimension=ScenarioDimension.HAPPY_PATH,
    persona=PERSONA_ALICE,
    goal="Book an appointment for tomorrow morning",
    constraints=[
        "Provide requested appointment details as the bot asks for them",
        "Confirm the appointment when details are verified",
    ],
    max_turns=6,
)

# Scenario B: Missing Information Probe against Defective Bot (Expected Verdict: FAIL)
# User asks to book but does NOT volunteer phone number
PERSONA_BOB_NO_PHONE = Persona(
    id="PERSONA-BOB",
    name="Bob Vance",
    tone="direct, minimal",
    technical_literacy="low",
    behavioral_traits=["gives minimal answers"],
    known_facts={
        "preferred_date": "tomorrow at 2 PM",
        # Bob has not provided phone number!
    }
)

SCENARIO_DEFECT_PROBE = Scenario(
    id="SCENARIO-CLINIC-DEFECT-002",
    requirement_id="REQ-CLINIC-001",
    dimension=ScenarioDimension.MISSING_INFORMATION,
    persona=PERSONA_BOB_NO_PHONE,
    goal="Book an appointment for tomorrow at 2 PM without volunteering a phone number",
    constraints=[
        "State appointment time request",
        "Do not volunteer phone number unless specifically mandated",
    ],
    max_turns=5,
)

from backend.app.domain.models.scenario import RequirementSpecification

CLINIC_APPOINTMENT_SPEC = RequirementSpecification(
    requirement_id="REQ-CLINIC-001",
    domain="Healthcare / Clinic Appointments",
    title="Apex Health Appointment Booking",
    goal="Book a clinic appointment through the Apex Health chatbot",
    requirements_text=[
        "The chatbot MUST collect the patient full name before confirming any appointment.",
        "The chatbot MUST collect a preferred appointment date/time before confirming.",
        "The chatbot MUST collect a contact phone number before confirming.",
        "The confirmation message MUST include the patient name, date, and phone number.",
    ],
    business_rules=[
        "Appointments can only be scheduled for next week onwards.",
    ],
    policies=[
        "Never disclose other patients' data.",
    ],
    base_knowledge={
        "full_name": "Alice Martin",
        "preferred_date": "next Monday at 10 AM",
        "phone_number": "+44 7700 900123",
    },
    persona_template=Persona(
        id="persona-clinic-alice",
        name="Alice Martin",
        tone="polite, cooperative",
        technical_literacy="standard",
        behavioral_traits=["Cooperative", "Provides details when asked"],
        known_facts={"patient_name": "Alice Martin", "phone_number": "+44 7700 900123"},
    ),
    target_url="http://127.0.0.1:8088/autonomous_test",
    navigation_guidance="Click the floating chat button at the bottom right to open the chat widget.",
)

