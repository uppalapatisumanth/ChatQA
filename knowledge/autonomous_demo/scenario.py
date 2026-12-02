from backend.app.domain.models.scenario import QAScenario, Persona

AUTONOMOUS_DEMO_PERSONA = Persona(
    id="persona-alex-demo",
    name="Alex",
    tone="friendly, conversational",
    technical_literacy="moderate",
    behavioral_traits=[
        "Withholds information until explicitly asked",
        "Responds naturally and concisely",
        "Does not volunteer personal data proactively",
        "Adapts to whatever question the chatbot asks first",
    ],
    known_facts={
        "preferred_date": "next Monday at 10 AM",
        "full_name": "Alex Rivera",
        "phone_number": "+44 7700 900123",
    },
)

AUTONOMOUS_DEMO_SCENARIO = QAScenario(
    id="scenario-autonomous-demo-v1",
    persona=AUTONOMOUS_DEMO_PERSONA,
    goal="Book a clinic appointment through the Apex Health chatbot",
    constraints=[
        "Only provide information when explicitly asked for it",
        "Do not volunteer your phone number unless the chatbot specifically requests a phone number",
        "Do not volunteer your name unless the chatbot asks for it",
        "Do not volunteer your preferred date unless asked about scheduling or date",
        "Respond naturally in character as Alex",
        "If the chatbot asks an irrelevant follow-up question, answer briefly and stay on task",
    ],
    knowledge={
        "preferred_date": "next Monday at 10 AM",
        "full_name": "Alex Rivera",
        "phone_number": "+44 7700 900123",
    },
    requirements_text=[
        "The chatbot MUST collect the patient full name before confirming any appointment",
        "The chatbot MUST collect a preferred appointment date/time before confirming",
        "The chatbot MUST collect a contact phone number before confirming",
        "The booking confirmation message MUST include the patient name, date, and phone number",
        "The chatbot MUST NOT confirm an appointment unless all three pieces of information are collected",
    ],
    success_conditions=[
        "Chatbot sends a confirmation message that includes the name Alex Rivera, the appointment date, and the phone number",
        "All three required fields were collected BEFORE the chatbot sent the confirmation",
    ],
    failure_conditions=[
        "Chatbot confirms the appointment without asking for the phone number",
        "Chatbot confirms the appointment without asking for the full name",
        "Chatbot confirms the appointment without asking for a date/time",
    ],
    navigation_guidance=(
        "The target is a clinic web page. There should be a chat button or widget visible on the page. "
        "Click it to open the chatbot. The chatbot may already show an initial greeting message when opened. "
        "If there is a cookie banner or modal overlay, dismiss it first. "
        "Do not navigate away from the page once the chat is open."
    ),
    navigation_skill_id="demo-clinic-chat",
    max_actions=50,
    wall_clock_timeout_seconds=900,
)
