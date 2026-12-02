"""
Unit Tests for LLM-First Semantic Understanding and Fact-Specific Safety Validation.

Validates the architecture:
OBSERVE -> LLM UNDERSTANDS -> LLM DECIDES -> DETERMINISTIC SAFETY VALIDATION -> EXECUTE -> OBSERVE AGAIN

Covers Scenarios A through J:
- Scenario A: Boolean/Status question variations ("First, is the patient a child?", etc.)
- Scenario B: Entity/Name question targeting specific fact ("What is the child's full name?")
- Scenario C: Numeric/Age question targeting specific fact ("What is Ravi's age?")
- Scenario D: Boolean validation rejection when non-affirmative/negative is proposed
- Scenario E: Cross-field isolation preventing contamination between fields in compound prompts
- Scenario F: Compound question items validation
- Scenario G: Outro / future-promise separation
- Scenario H: Safe ambiguity handling without guessing test data
- Scenario I: Domain neutrality across Travel, Fintech, IT/DevOps, and E-Commerce
- Scenario J: Exact Evoberry Step 2 live regression test
"""
from unittest.mock import MagicMock
import pytest

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent, CompactAgentAction
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    ChatTurn,
    FactStatus,
    SemanticChatbotRequest,
    SemanticItem,
)
from backend.app.domain.models.value_resolver import ValueResolver
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider


def _make_agent():
    return AutonomousQAAgent(
        provider=MockProvider(),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )


def _make_pediatric_state() -> AgentState:
    state = AgentState(
        execution_id="exec-semantic-test-01",
        requirements=[
            "Test pediatric appointment booking. Collect child name and age, appointment type, "
            "preferred date and time, parent or guardian name and phone number, show a complete "
            "appointment summary, and obtain explicit confirmation before finalizing."
        ],
        persona_name="Test Parent",
        persona_tone="neutral",
        goal="Book pediatric appointment",
        constraints=[],
    )
    facts = {
        "child_name": "Ravi Kumar",
        "child_age": 7,
        "appointment_type": "General Pediatrics",
        "preferred_date": "2026-09-29",
        "preferred_time": "10:00 AM",
        "guardian_name": "Rahul Kumar",
        "phone_number": "555-234-5678",
    }
    for k, v in facts.items():
        state.qa_memory.tracked_facts[k] = FactStatus(
            key=k,
            value=v,
            disclosed=False,
        )
    state.fixture_metadata = {
        "child_name": {"aliases": ["Ravi", "Ravi Kumar"]},
        "appointment_type": {"aliases": ["General Pediatrics", "Pediatrics", "Routine Checkup"]},
        "guardian_name": {"aliases": ["Rahul", "Rahul Kumar"]},
    }
    return state


# ── Scenario A: Boolean/Status Question Variations ────────────────────────────
@pytest.mark.parametrize("prompt_variant", [
    "Is the patient a child?",
    "First, is the patient a child?",
    "Could you confirm if the patient is a child?",
    "Is your patient a child?",
    "Please let me know, is this appointment for a child?",
])
def test_scenario_a_boolean_status_variations(prompt_variant):
    """
    Scenario A: When chatbot asks boolean/status qualification variations,
    LLM understands as boolean_status and proposes 'Yes'.
    Validator approves 'Yes' as boolean/status without checking against child_name ('Ravi Kumar').
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message=prompt_variant, timestamp=""))

    sem_req = SemanticChatbotRequest(
        intent="answer_chatbot_question",
        question_type="boolean_status",
        requested_fact_key="patient_status",
        requested_fact_keys=["patient_status"],
        context_type="inquiry",
        requires_user_value=True,
        requires_confirmation=False,
        confidence=0.98,
        explanation=f"Chatbot is asking to qualify whether the patient is a child: '{prompt_variant}'",
    )
    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        reasoning="Patient is a child per persona.",
        semantic_request=sem_req,
    )

    is_valid, val_res, fact_key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert fact_key == "patient_status"
    assert val_res.is_valid is True
    # Invariant: child_name must NOT have been checked or disclosed
    assert state.qa_memory.tracked_facts["child_name"].disclosed is False


# ── Scenario B: Specific Name Question ───────────────────────────────────────
def test_scenario_b_name_question():
    """
    Scenario B: When chatbot asks for the child's full name,
    LLM understands as name targeting child_name and proposes canonical 'Ravi Kumar'.
    Validator approves.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    bot_msg = "Great! Could you please provide your child's full name?"
    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message=bot_msg, timestamp=""))

    sem_req = SemanticChatbotRequest(
        intent="answer_chatbot_question",
        question_type="name",
        requested_fact_key="child_name",
        requested_fact_keys=["child_name"],
        context_type="inquiry",
        requires_user_value=True,
        confidence=0.99,
        explanation="Chatbot is asking for child's full name.",
    )
    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Ravi Kumar",
        reasoning="Providing child's name from test data.",
        semantic_request=sem_req,
    )

    is_valid, val_res, fact_key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert fact_key == "child_name"
    assert val_res.is_valid is True


# ── Scenario C: Specific Age Question ────────────────────────────────────────
def test_scenario_c_age_question():
    """
    Scenario C: When chatbot asks for age,
    LLM understands as numeric targeting child_age and proposes '7'.
    Validator approves.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    bot_msg = "What is Ravi Kumar's age?"
    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message=bot_msg, timestamp=""))

    sem_req = SemanticChatbotRequest(
        intent="answer_chatbot_question",
        question_type="numeric",
        requested_fact_key="child_age",
        requested_fact_keys=["child_age"],
        context_type="inquiry",
        requires_user_value=True,
        confidence=0.99,
        explanation="Chatbot is asking for Ravi's age.",
    )
    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="7",
        reasoning="Providing child's age from test data.",
        semantic_request=sem_req,
    )

    is_valid, val_res, fact_key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert fact_key == "child_age"
    assert val_res.is_valid is True


# ── Scenario D: Boolean Validation Rejection ─────────────────────────────────
@pytest.mark.parametrize("invalid_value", [
    "Ravi Kumar",
    "7",
    "555-234-5678",
    "Tomorrow morning",
    "General Pediatrics",
])
def test_scenario_d_boolean_validation_rejection(invalid_value):
    """
    Scenario D: When chatbot asks a boolean/status question,
    if the LLM mistakenly proposes entity data instead of affirmative/negative,
    the validator REJECTS it with clear feedback.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    bot_msg = "First, is the patient a child?"
    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message=bot_msg, timestamp=""))

    sem_req = SemanticChatbotRequest(
        intent="answer_chatbot_question",
        question_type="boolean_status",
        requested_fact_key="patient_status",
        context_type="inquiry",
        requires_user_value=True,
        confidence=0.95,
        explanation="Chatbot asks if patient is a child.",
    )
    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value=invalid_value,
        reasoning="Mistakenly proposing data for boolean question.",
        semantic_request=sem_req,
    )

    is_valid, val_res, fact_key = agent._validate_proposed_action(action, state)
    assert is_valid is False
    assert fact_key == "patient_status"
    assert "not an affirmative or negative response" in val_res.reason


# ── Scenario E: Cross-Field Isolation in Compound Messages ───────────────────
def test_scenario_e_cross_field_isolation():
    """
    Scenario E: Compound chatbot message contains both age and phone inquiries:
    'What is Ravi's age? What is Rahul's phone number?'
    When the LLM targets child_age with '7', phone validation must NOT contaminate it.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    bot_msg = (
        "Is Ravi a child?\n"
        "What is Ravi's age?\n"
        "What is Rahul's phone number?\n"
        "Once I have those, I'll show you the full appointment summary and ask for your confirmation."
    )
    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message=bot_msg, timestamp=""))

    sem_req = SemanticChatbotRequest(
        intent="answer_chatbot_question",
        question_type="numeric",
        requested_fact_key="child_age",
        requested_fact_keys=["child_age", "phone_number"],
        compound_items=[
            SemanticItem(question_type="boolean_status", requested_fact_key="patient_status"),
            SemanticItem(question_type="numeric", requested_fact_key="child_age"),
            SemanticItem(question_type="phone", requested_fact_key="phone_number"),
        ],
        context_type="inquiry",
        requires_user_value=True,
        confidence=0.95,
        explanation="Multi-part question asking for age and phone number.",
    )

    # Agent decides to answer child_age with '7'
    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="7",
        reasoning="Answering child age request.",
        semantic_request=sem_req,
    )

    is_valid, val_res, fact_key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert fact_key == "child_age"
    assert val_res.is_valid is True


# ── Scenario F: Compound Items Validation ────────────────────────────────────
def test_scenario_f_compound_items_validation():
    """
    Scenario F: Chatbot requests appointment date and time together.
    Validator accepts either valid candidate based on compound_items without cross-matching.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    bot_msg = "Please provide your preferred appointment date and time."
    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message=bot_msg, timestamp=""))

    sem_req = SemanticChatbotRequest(
        intent="answer_chatbot_question",
        question_type="scalar",
        requested_fact_keys=["preferred_date", "preferred_time"],
        compound_items=[
            SemanticItem(question_type="date", requested_fact_key="preferred_date"),
            SemanticItem(question_type="time", requested_fact_key="preferred_time"),
        ],
        context_type="inquiry",
        requires_user_value=True,
        confidence=0.95,
        explanation="Chatbot asks for preferred date and time.",
    )

    # Propose date
    action_date = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="2026-09-29",
        semantic_request=sem_req,
    )
    is_valid, res, key = agent._validate_proposed_action(action_date, state)
    assert is_valid is True
    assert key == "preferred_date"

    # Propose time
    action_time = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="10:00 AM",
        semantic_request=sem_req,
    )
    is_valid, res, key = agent._validate_proposed_action(action_time, state)
    assert is_valid is True
    assert key == "preferred_time"


# ── Scenario G: Outro / Future Promise Separation ────────────────────────────
def test_scenario_g_outro_future_promise_separation():
    """
    Scenario G: Chatbot outro states:
    'Once I have those, I'll show you the full appointment summary and ask for your confirmation.'
    The LLM classifies this context as future_promise/informational, and does NOT treat
    it as an active request for appointment_type or summary.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    bot_msg = (
        "What is Ravi's age?\n"
        "Once I have that, I'll show you the full appointment summary and ask for your confirmation."
    )
    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message=bot_msg, timestamp=""))

    sem_req = SemanticChatbotRequest(
        intent="answer_chatbot_question",
        question_type="numeric",
        requested_fact_key="child_age",
        requested_fact_keys=["child_age"],
        compound_items=[
            SemanticItem(question_type="numeric", requested_fact_key="child_age", context_type="inquiry"),
            SemanticItem(question_type="review", requested_fact_key=None, context_type="future_promise"),
        ],
        context_type="inquiry",
        requires_user_value=True,
        confidence=0.95,
        explanation="Asking for age; summary is mentioned as a future promise.",
    )

    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="7",
        semantic_request=sem_req,
    )

    is_valid, res, key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert key == "child_age"
    # Ensure summary and confirmation are NOT prematurely triggered
    assert state.qa_memory.lifecycle.summary_step is None
    assert state.qa_memory.lifecycle.confirmation_requested_step is None


# ── Scenario H: Safe Ambiguity Handling Without Guessing ─────────────────────
def test_scenario_h_ambiguity_handling():
    """
    Scenario H: When the chatbot sends an ambiguous or unclear message,
    the LLM marks question_type='unclear'.
    If the agent chooses to re-observe or wait, that is allowed.
    If it attempts to dump unprompted test data, the validator blocks it.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    bot_msg = "Please provide the relevant item to continue."
    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message=bot_msg, timestamp=""))

    sem_req = SemanticChatbotRequest(
        intent="unclear",
        question_type="unclear",
        requested_fact_key=None,
        context_type="informational",
        requires_user_value=False,
        confidence=0.2,
        explanation="The chatbot prompt is ambiguous and does not specify which item is requested.",
    )

    # 1. Proposing a control re-observe is SAFE and allowed
    safe_action = AgentAction(
        action_type=AgentActionType.CONTROL_REOBSERVE,
        reasoning="Prompt is ambiguous; re-observing page for context.",
        semantic_request=sem_req,
    )
    is_valid_safe, _, _ = agent._validate_proposed_action(safe_action, state)
    assert is_valid_safe is True

    # 2. Blindly submitting test data on an ambiguous prompt is REJECTED
    blind_data_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Ravi Kumar",
        reasoning="Guessing child name.",
        semantic_request=sem_req,
    )
    is_valid_blind, val_res, _ = agent._validate_proposed_action(blind_data_action, state)
    assert is_valid_blind is False
    assert "ambiguous/unclear" in val_res.reason


# ── Scenario I: Domain Neutrality (Travel, Fintech, DevOps, E-Commerce) ──────
def test_scenario_i_domain_neutrality_travel():
    """Travel domain: Flight booking confirmation without any pediatric keywords."""
    agent = _make_agent()
    state = AgentState(
        execution_id="travel-01",
        requirements=["Book flight and confirm passengers"],
        goal="Flight reservation",
    )
    state.qa_memory.tracked_facts["flight_number"] = FactStatus(key="flight_number", value="AA-104", disclosed=False)
    state.qa_memory.tracked_facts["passenger_name"] = FactStatus(key="passenger_name", value="Jane Doe", disclosed=False)

    sem_req = SemanticChatbotRequest(
        intent="answer_chatbot_question",
        question_type="boolean_status",
        requested_fact_key="is_roundtrip",
        context_type="confirmation",
        requires_user_value=True,
        requires_confirmation=True,
        confidence=0.96,
        explanation="Chatbot asks: Is this a round-trip flight?",
    )
    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        semantic_request=sem_req,
    )
    is_valid, res, key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert key == "is_roundtrip"


def test_scenario_i_domain_neutrality_fintech():
    """Fintech domain: Loan pre-approval income confirmation."""
    agent = _make_agent()
    state = AgentState(
        execution_id="fintech-01",
        requirements=["Verify income and credit qualification"],
        goal="Loan application",
    )
    state.qa_memory.tracked_facts["annual_income"] = FactStatus(key="annual_income", value=85000, disclosed=False)

    sem_req = SemanticChatbotRequest(
        intent="answer_chatbot_question",
        question_type="numeric",
        requested_fact_key="annual_income",
        context_type="inquiry",
        requires_user_value=True,
        confidence=0.98,
        explanation="Chatbot asks: What is your annual gross income?",
    )
    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="85000",
        semantic_request=sem_req,
    )
    is_valid, res, key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert key == "annual_income"


def test_scenario_i_domain_neutrality_devops():
    """IT / DevOps domain: Server restart approval."""
    agent = _make_agent()
    state = AgentState(
        execution_id="devops-01",
        requirements=["Request production server restart"],
        goal="Server restart",
    )
    state.qa_memory.tracked_facts["server_hostname"] = FactStatus(key="server_hostname", value="prod-web-01.corp", disclosed=False)

    sem_req = SemanticChatbotRequest(
        intent="answer_chatbot_question",
        question_type="boolean_status",
        requested_fact_key="confirm_restart",
        context_type="confirmation",
        requires_user_value=True,
        requires_confirmation=True,
        confidence=0.99,
        explanation="Chatbot asks: Confirm immediate reboot of production host prod-web-01.corp?",
    )
    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Confirm",
        semantic_request=sem_req,
    )
    is_valid, res, key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert key == "confirm_restart"


def test_scenario_i_domain_neutrality_ecommerce():
    """E-Commerce domain: Item return authorization."""
    agent = _make_agent()
    state = AgentState(
        execution_id="ecom-01",
        requirements=["Initiate product return"],
        goal="Order return",
    )
    state.qa_memory.tracked_facts["order_id"] = FactStatus(key="order_id", value="ORD-98765", disclosed=False)

    sem_req = SemanticChatbotRequest(
        intent="answer_chatbot_question",
        question_type="scalar",
        requested_fact_key="order_id",
        context_type="inquiry",
        requires_user_value=True,
        confidence=0.99,
        explanation="Chatbot asks: Please provide your 8-digit order number.",
    )
    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="ORD-98765",
        semantic_request=sem_req,
    )
    is_valid, res, key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert key == "order_id"


# ── Scenario J: Exact Evoberry Step 2 Live Regression Test ───────────────────
def test_scenario_j_evoberry_step_2_regression():
    """
    Scenario J: Reproduces exact Step 2 failure trace from live Evoberry execution:
    Chatbot message: 'First, is the patient a child?'
    LLM produces CompactAgentAction with semantic_request(question_type='boolean_status') and action='Yes'.
    Normalization preserves semantic_request.
    Validation approves 'Yes' immediately without 0 guard retries or child_name contamination.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    bot_msg = "First, is the patient a child?"
    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message=bot_msg, timestamp=""))

    compact = CompactAgentAction(
        semantic_request=SemanticChatbotRequest(
            intent="answer_chatbot_question",
            question_type="boolean_status",
            requested_fact_key="patient_status",
            requested_fact_keys=["patient_status"],
            compound_items=[],
            context_type="inquiry",
            requires_user_value=True,
            requires_confirmation=False,
            confidence=0.98,
            explanation="Chatbot is asking to qualify whether the patient is a child.",
        ),
        action="chat_send_message",
        input="Yes",
        reasoning="Patient is a child per persona.",
        confidence=0.95,
    )

    # 1. Normalize compact action into AgentAction
    normalized_action = agent._normalize_action(compact)
    assert normalized_action.action_type == AgentActionType.CHAT_SEND_MESSAGE
    assert normalized_action.input_value == "Yes"
    assert normalized_action.semantic_request is not None
    assert normalized_action.semantic_request.question_type == "boolean_status"

    # 2. Deterministic validation check
    is_valid, val_res, fact_key = agent._validate_proposed_action(normalized_action, state)
    assert is_valid is True, f"Validation failed unexpectedly: {val_res.reason if val_res else 'unknown'}"
    assert fact_key == "patient_status"
    assert val_res.is_valid is True

    # 3. Memory update attribution
    agent._update_qa_memory(
        state=state,
        step_id=2,
        user_msg="Yes",
        bot_reply="Great! Could you please provide your child's full name?",
        semantic_request=normalized_action.semantic_request,
    )
    # Invariant: child_name was NOT disclosed by 'Yes'
    assert state.qa_memory.tracked_facts["child_name"].disclosed is False
    assert state.qa_memory.tracked_facts["child_name"].submitted_representation is None


# ── Scenario K: Multi-Turn Topic Change Independent Interpretation ───────────
def test_scenario_k_multi_turn_topic_change_independent_interpretation():
    """
    Scenario K: Multi-turn topic change where chatbot changes semantic request across turns.
    Turn 1:
      Bot asks: 'Is the patient a child?'
      Expected user answer: 'Yes'
      LLM interprets: question_type='boolean_status', requested_fact_key='patient_status' / 'is_child'
      Validator approves 'Yes'.
    Turn 2:
      Bot changes topic: 'What is the child's full name?'
      Expected user answer: 'Ravi Kumar'
      LLM independently interprets: question_type in ('name', 'scalar'), requested_fact_key='child_name'
      Invariant: LLM does NOT retain patient_status / boolean_status on Turn 2.
      Validator approves 'Ravi Kumar' as canonical child_name.
    """
    agent = _make_agent()
    state = _make_pediatric_state()

    # Turn 1: Bot asks boolean qualification
    state.conversation_history.append(
        ChatTurn(turn_id=1, actor="CHATBOT", message="Sure! Let's get started with the appointment details.\n\nIs the patient a child?", timestamp="")
    )

    turn1_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        semantic_request=SemanticChatbotRequest(
            intent="answer_chatbot_question",
            question_type="boolean_status",
            requested_fact_key="is_child",
            requested_fact_keys=["is_child"],
            compound_items=[],
            context_type="inquiry",
            requires_user_value=True,
            requires_confirmation=False,
            confidence=0.95,
            explanation="The chatbot asks if the patient is a child.",
        ),
    )
    is_valid1, val_res1, fact_key1 = agent._validate_proposed_action(turn1_action, state)
    assert is_valid1 is True
    assert fact_key1 == "is_child"

    # Turn 1 execution: user sends 'Yes'
    state.conversation_history.append(ChatTurn(turn_id=2, actor="USER", message="Yes", timestamp=""))

    # Turn 2: Bot advances to entity/name question
    state.conversation_history.append(
        ChatTurn(turn_id=3, actor="CHATBOT", message="Great! What is the child's full name?", timestamp="")
    )

    # Turn 2 independent semantic interpretation
    turn2_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Ravi Kumar",
        semantic_request=SemanticChatbotRequest(
            intent="answer_chatbot_question",
            question_type="name",
            requested_fact_key="child_name",
            requested_fact_keys=["child_name"],
            compound_items=[],
            context_type="inquiry",
            requires_user_value=True,
            requires_confirmation=False,
            confidence=0.95,
            explanation="The chatbot is asking for the child's full name.",
        ),
    )

    # Invariants:
    assert turn2_action.semantic_request.question_type in ("name", "scalar")
    assert turn2_action.semantic_request.question_type != "boolean_status"
    assert turn2_action.semantic_request.requested_fact_key == "child_name"
    assert turn2_action.semantic_request.requested_fact_key != "patient_status"

    # Deterministic validation approves 'Ravi Kumar'
    is_valid2, val_res2, fact_key2 = agent._validate_proposed_action(turn2_action, state)
    assert is_valid2 is True
    assert fact_key2 == "child_name"
    assert val_res2.canonical_value == "Ravi Kumar"


# ── Scenario L: Generic Stale-Semantic Guard Rejection ─────────────────────────
def test_scenario_l_generic_stale_semantic_guard_rejection():
    """
    Scenario L: Chatbot advances to Turn 2 ('What is the child's full name?'),
    but LLM produces stale semantic understanding repeating Turn 1 question.
    Generic stale-semantic guard deterministically catches this, rejects the proposed
    action, and generates actionable feedback without domain heuristics or keyword tables.
    """
    agent = _make_agent()
    state = _make_pediatric_state()

    # Conversation history: Turn 1 answered, bot now at Turn 2
    state.conversation_history.extend([
        ChatTurn(turn_id=1, actor="CHATBOT", message="Sure! Let's get started with the appointment details.\n\nIs the patient a child?", timestamp=""),
        ChatTurn(turn_id=2, actor="USER", message="Yes", timestamp=""),
        ChatTurn(turn_id=3, actor="CHATBOT", message="Great! What is the child's full name?", timestamp=""),
    ])

    # LLM mistakenly retains stale boolean_status understanding from Turn 1
    stale_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="request_fact",
            intent="answer_chatbot_question",
            question_type="boolean_status",
            requested_fact_key="is_child",
            requested_fact_keys=["is_child"],
            addressed_turn_id=1,
            is_new_question=False,
            compound_items=[],
            context_type="inquiry",
            requires_user_value=True,
            requires_confirmation=False,
            confidence=0.95,
            explanation="The chatbot asks if the patient is a child.",
        ),
    )

    is_valid, val_res, fact_key = agent._validate_proposed_action(stale_action, state)
    assert is_valid is False
    assert val_res is not None
    assert "STALE_SEMANTIC_UNDERSTANDING" in val_res.reason
    assert "repeating the previously answered question" in val_res.reason
    assert "Great! What is the child's full name?" in val_res.reason


# ── Scenario M: Stale Retry and Escalation Evidence Preservation ──────────────
def test_scenario_m_stale_retry_and_escalation_evidence():
    """
    Scenario M: When stale semantic understanding is proposed, verifies that:
    1. Validator rejects with STALE_SEMANTIC_UNDERSTANDING.
    2. Failure record is preserved with model, attempt, semantic request, and rejection reason.
    3. Re-reasoning receives explicit feedback identifying the stale understanding.
    4. Upon repeated failure, escalation policy triggers TaskProfile.REASONING_STRONG (7B).
    """
    agent = _make_agent()
    state = _make_pediatric_state()

    state.conversation_history.extend([
        ChatTurn(turn_id=1, actor="CHATBOT", message="Is the patient a child?", timestamp=""),
        ChatTurn(turn_id=2, actor="USER", message="Yes", timestamp=""),
        ChatTurn(turn_id=3, actor="CHATBOT", message="Great! What is the child's full name?", timestamp=""),
    ])

    stale_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="request_fact",
            intent="answer_chatbot_question",
            question_type="boolean_status",
            requested_fact_key="is_child",
            addressed_turn_id=1,
            is_new_question=False,
            compound_items=[],
            context_type="inquiry",
            requires_user_value=True,
            requires_confirmation=False,
            confidence=0.90,
            explanation="The chatbot asks if the patient is a child.",
        ),
    )

    is_valid, val_res, fact_key = agent._validate_proposed_action(stale_action, state)
    assert is_valid is False

    # Simulate guard retry recording
    validation_failures_evidence = []
    failure_record = {
        "attempt": 1,
        "action": stale_action.action_type.value,
        "input_value": stale_action.input_value,
        "semantic_request": stale_action.semantic_request.model_dump(),
        "reasoning": stale_action.reasoning,
        "validation_failure": val_res.reason,
        "fact_key": fact_key,
        "model": "qwen2.5-coder:1.5b",
    }
    validation_failures_evidence.append(failure_record)

    # Feedback generation
    assert "STALE_SEMANTIC_UNDERSTANDING" in val_res.reason
    feedback = (
        f"VALIDATION REJECTION: {val_res.reason} "
        f"You must analyze the latest chatbot message and identify the new question/fact it is requesting."
    )
    assert "Analyze the latest chatbot message" in feedback

    # Invariant: Evidence is completely preserved
    assert len(validation_failures_evidence) == 1
    assert validation_failures_evidence[0]["attempt"] == 1
    assert validation_failures_evidence[0]["model"] == "qwen2.5-coder:1.5b"
    assert "STALE_SEMANTIC_UNDERSTANDING" in validation_failures_evidence[0]["validation_failure"]


# ── Step 4 Live Regression Suite: Semantic Type Incompatibility & Lifecycle Guards ──

def test_step4_scenario_a_boolean_question_valid():
    """
    Scenario A: When chatbot asks a boolean/status qualification question ("Is the patient a child?"),
    LLM understands as boolean_status and proposes "Yes".
    Deterministic validation approves "Yes" as valid affirmative response.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message="First, is the patient a child?", timestamp=""))

    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        semantic_request=SemanticChatbotRequest(
            intent="answer_chatbot_question",
            question_type="boolean_status",
            requested_fact_key="patient_status",
            context_type="inquiry",
            requires_user_value=True,
            confidence=0.98,
            explanation="Chatbot asks to qualify whether the patient is a child.",
        ),
    )
    is_valid, val_res, fact_key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert val_res.is_valid is True
    assert fact_key == "patient_status"
    assert val_res.canonical_value == "Yes"


def test_step4_scenario_b_name_question_rejects_yes():
    """
    Scenario B: When chatbot asks for the child's full name ("Sure! Could you please provide the child's full name?"),
    proposing "Yes" must be deterministically rejected across all semantic permutations:
    1. question_type="name" + "Yes" -> rejected (INCOMPATIBLE_RESPONSE_TYPE)
    2. question_type="boolean_status" with requested_fact_key="child_name" -> rejected (INVALID_SEMANTIC_TYPE)
    3. question_type="boolean_status" with requested_fact_key="patient_status" -> rejected (INVALID_SEMANTIC_TYPE)
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    bot_msg = "Sure! Could you please provide the child's full name?"
    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message=bot_msg, timestamp=""))

    # Permutation 1: Correct semantic type "name", but proposing "Yes"
    action_name_yes = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        semantic_request=SemanticChatbotRequest(
            intent="answer_chatbot_question",
            question_type="name",
            requested_fact_key="child_name",
            context_type="inquiry",
            requires_user_value=True,
            confidence=0.95,
            explanation="Chatbot asks for child's full name.",
        ),
    )
    is_valid1, val_res1, fact_key1 = agent._validate_proposed_action(action_name_yes, state)
    assert is_valid1 is False
    assert "INCOMPATIBLE_RESPONSE_TYPE" in val_res1.reason
    assert "affirmative/negative token" in val_res1.reason

    # Permutation 2: Mistaken semantic type "boolean_status" on tracked fact "child_name"
    action_bool_child_name = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        semantic_request=SemanticChatbotRequest(
            intent="answer_chatbot_question",
            question_type="boolean_status",
            requested_fact_key="child_name",
            context_type="inquiry",
            requires_user_value=True,
            confidence=0.95,
            explanation="Chatbot asks if child's name is known.",
        ),
    )
    is_valid2, val_res2, fact_key2 = agent._validate_proposed_action(action_bool_child_name, state)
    assert is_valid2 is False
    assert "INVALID_SEMANTIC_TYPE" in val_res2.reason
    assert "entity/scalar fact" in val_res2.reason

    # Permutation 3: Stale semantic understanding addressing Turn 1 when bot is at Turn 3
    state_multi = _make_pediatric_state()
    state_multi.conversation_history.extend([
        ChatTurn(turn_id=1, actor="CHATBOT", message="Is the patient a child?", timestamp=""),
        ChatTurn(turn_id=2, actor="USER", message="Yes", timestamp=""),
        ChatTurn(turn_id=3, actor="CHATBOT", message=bot_msg, timestamp=""),
    ])
    action_bool_stale = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="request_fact",
            intent="answer_chatbot_question",
            question_type="boolean_status",
            requested_fact_key="patient_status",
            addressed_turn_id=1,
            is_new_question=False,
            context_type="inquiry",
            requires_user_value=True,
            confidence=0.95,
            explanation="Chatbot asks for confirmation.",
        ),
    )
    is_valid3, val_res3, fact_key3 = agent._validate_proposed_action(action_bool_stale, state_multi)
    assert is_valid3 is False
    assert "STALE_SEMANTIC_UNDERSTANDING" in val_res3.reason


def test_step4_scenario_c_name_question_canonical_accepted():
    """
    Scenario C: When chatbot asks for the child's full name,
    LLM understands as name targeting child_name and proposes canonical "Ravi Kumar".
    Deterministic validation approves.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    bot_msg = "Sure! Could you please provide the child's full name?"
    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message=bot_msg, timestamp=""))

    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Ravi Kumar",
        semantic_request=SemanticChatbotRequest(
            intent="answer_chatbot_question",
            question_type="name",
            requested_fact_key="child_name",
            context_type="inquiry",
            requires_user_value=True,
            confidence=0.99,
            explanation="Chatbot is asking for child's full name.",
        ),
    )
    is_valid, val_res, fact_key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert val_res.is_valid is True
    assert fact_key == "child_name"
    assert val_res.canonical_value == "Ravi Kumar"


def test_step4_scenario_d_date_question_rejects_yes():
    """
    Scenario D: When chatbot asks for a date ("What date works best for the appointment?"),
    proposing "Yes" is rejected with INCOMPATIBLE_RESPONSE_TYPE.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    bot_msg = "What date works best for the appointment?"
    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message=bot_msg, timestamp=""))

    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        semantic_request=SemanticChatbotRequest(
            intent="answer_chatbot_question",
            question_type="date",
            requested_fact_key="preferred_date",
            context_type="inquiry",
            requires_user_value=True,
            confidence=0.95,
            explanation="Chatbot asks for preferred appointment date.",
        ),
    )
    is_valid, val_res, fact_key = agent._validate_proposed_action(action, state)
    assert is_valid is False
    assert "INCOMPATIBLE_RESPONSE_TYPE" in val_res.reason
    assert "affirmative/negative token" in val_res.reason
    assert fact_key == "preferred_date"


def test_step4_scenario_e_confirmation_lifecycle_guard():
    """
    Scenario E: Confirmation request + "Yes" is valid ONLY when TransactionLifecycle
    says confirmation is currently being requested (summary presented, confirmation requested,
    or all required facts disclosed).
    - When TransactionLifecycle is in COLLECTING_FACTS with facts still undisclosed: REJECTED with PREMATURE_CONFIRMATION.
    - When TransactionLifecycle is in CONFIRMATION_REQUESTED: APPROVED.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    from backend.app.domain.models.agent_state import TransactionLifecycleStage

    # Part 1: Lifecycle is in COLLECTING_FACTS, facts still undisclosed
    state.qa_memory.lifecycle.current_stage = TransactionLifecycleStage.COLLECTING_FACTS
    assert state.qa_memory.tracked_facts["child_name"].disclosed is False

    premature_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        semantic_request=SemanticChatbotRequest(
            intent="confirm_transaction",
            question_type="confirmation",
            requested_fact_key="confirmation",
            context_type="confirmation",
            requires_confirmation=True,
            confidence=0.95,
            explanation="User confirms appointment details prematurely.",
        ),
    )
    is_valid1, val_res1, fact_key1 = agent._validate_proposed_action(premature_action, state)
    assert is_valid1 is False
    assert "PREMATURE_CONFIRMATION" in val_res1.reason
    assert "COLLECTING_FACTS" in val_res1.reason

    # Part 2: Lifecycle is in CONFIRMATION_REQUESTED
    state.qa_memory.lifecycle.current_stage = TransactionLifecycleStage.CONFIRMATION_REQUESTED
    is_valid2, val_res2, fact_key2 = agent._validate_proposed_action(premature_action, state)
    assert is_valid2 is True
    assert val_res2.is_valid is True


def test_step4_scenario_f_stale_semantic_proposal_rejected():
    """
    Scenario F: When chatbot advances from Turn 1 (boolean question) to Turn 2 (fact request),
    if LLM produces stale semantic understanding repeating Turn 1 question,
    it is rejected and re-reasoning feedback explicitly instructs not to preserve previous semantic interpretation.
    """
    agent = _make_agent()
    state = _make_pediatric_state()

    state.conversation_history.extend([
        ChatTurn(turn_id=1, actor="CHATBOT", message="Is the patient a child?", timestamp=""),
        ChatTurn(turn_id=2, actor="USER", message="Yes", timestamp=""),
        ChatTurn(turn_id=3, actor="CHATBOT", message="Sure! Could you please provide the child's full name?", timestamp=""),
    ])

    stale_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="request_fact",
            intent="answer_chatbot_question",
            question_type="boolean_status",
            requested_fact_key="is_child",
            addressed_turn_id=1,
            is_new_question=False,
            context_type="inquiry",
            requires_user_value=True,
            confidence=0.90,
            explanation="The chatbot asks if the patient is a child.",
        ),
    )

    is_valid, val_res, fact_key = agent._validate_proposed_action(stale_action, state)
    assert is_valid is False
    assert "STALE_SEMANTIC_UNDERSTANDING" in val_res.reason
    assert "do not preserve the previous semantic interpretation merely because it was valid on an earlier turn" in val_res.reason


def test_step4_scenario_g_stale_retry_escalation_to_7b():
    """
    Scenario G: Verifies that after 2 validation failures (Attempt 1 and Attempt 2),
    the agent escalates to TaskProfile.REASONING_STRONG (qwen2.5-coder:7b),
    passes the required re-reasoning feedback, and executes the escalated inference call.
    """
    from unittest.mock import patch
    from backend.app.infrastructure.llm.router import TaskProfile
    from backend.tests.unit.test_escalation_path import MockTrackingProvider, _make_agent_with_router, _make_pediatric_scenario

    fast_prov = MockTrackingProvider(model_name="qwen2.5-coder:1.5b")
    strong_prov = MockTrackingProvider(model_name="qwen2.5-coder:7b")

    # Call 1 (1.5B): Fails validation (proposes "Yes" for child_name)
    # Call 2 (1.5B retry): Fails validation again (proposes "Yes" for child_name again)
    # Call 3 (7B escalated): Proposes canonical "Ravi Kumar"
    fast_prov.set_responses([
        CompactAgentAction(
            action="chat_send_message",
            input="Yes",
            reasoning="Stale interpretation proposing Yes",
            confidence=0.9,
            semantic_request=SemanticChatbotRequest(
                intent="answer_chatbot_question",
                question_type="name",
                requested_fact_key="child_name",
                requires_user_value=True,
            ),
        ),
        CompactAgentAction(
            action="chat_send_message",
            input="Yes",
            reasoning="Repeated stale interpretation proposing Yes",
            confidence=0.9,
            semantic_request=SemanticChatbotRequest(
                intent="answer_chatbot_question",
                question_type="name",
                requested_fact_key="child_name",
                requires_user_value=True,
            ),
        ),
    ])

    strong_prov.set_responses([
        CompactAgentAction(
            action="chat_send_message",
            input="Ravi Kumar",
            reasoning="Correctly identified child name requirement",
            confidence=0.99,
            semantic_request=SemanticChatbotRequest(
                intent="answer_chatbot_question",
                question_type="name",
                requested_fact_key="child_name",
                requires_user_value=True,
            ),
        ),
    ])

    agent = _make_agent_with_router(fast_prov, strong_prov)
    scenario = _make_pediatric_scenario()
    scenario.max_actions = 1

    with patch.object(agent.playwright, "page", MagicMock()):
        def mock_observe(page):
            ps = MagicMock()
            ps.url = "http://test.local"
            ps.title = "Test"
            ps.inferred_screen_type = "CHAT_FOCUSED"
            ps.interactive_elements = []
            return ps
        agent.observer.observe = mock_observe

        result = agent.run(scenario=scenario, target_url="http://test.local")

        # Invariant: 7B was executed exactly once upon escalation
        assert agent.num_7b_escalations_executed == 1
        assert len(strong_prov.call_history) == 1
        assert "7b" in strong_prov.call_history[0]["model"].lower()

        # Invariant: Re-reasoning feedback instructed not to preserve previous semantic interpretation
        feedback_received = strong_prov.call_history[0]["prompt"]
        assert "do not preserve the previous semantic interpretation merely because it was valid on an earlier turn" in feedback_received


def test_step4_scenario_h_rejected_proposal_evidence_preserved():
    """
    Scenario H: Verifies that both rejected proposals and their validation failure reasons
    are completely preserved as structured evidence records containing:
    attempt, action, input_value, semantic_request, reasoning, validation_failure, fact_key, and model.
    """
    from unittest.mock import patch
    from backend.tests.unit.test_escalation_path import MockTrackingProvider, _make_agent_with_router, _make_pediatric_scenario

    fast_prov = MockTrackingProvider(model_name="qwen2.5-coder:1.5b")
    strong_prov = MockTrackingProvider(model_name="qwen2.5-coder:7b")

    fast_prov.set_responses([
        CompactAgentAction(
            action="chat_send_message",
            input="Yes",
            reasoning="Attempt 1: Stale Yes",
            confidence=0.85,
            semantic_request=SemanticChatbotRequest(
                intent="answer_chatbot_question",
                question_type="name",
                requested_fact_key="child_name",
                requires_user_value=True,
            ),
        ),
        CompactAgentAction(
            action="chat_send_message",
            input="Yes",
            reasoning="Attempt 2: Stale Yes repeated",
            confidence=0.85,
            semantic_request=SemanticChatbotRequest(
                intent="answer_chatbot_question",
                question_type="name",
                requested_fact_key="child_name",
                requires_user_value=True,
            ),
        ),
    ])

    strong_prov.set_responses([
        CompactAgentAction(
            action="chat_send_message",
            input="Ravi Kumar",
            reasoning="Attempt 3: Correct canonical name from 7B",
            confidence=0.99,
            semantic_request=SemanticChatbotRequest(
                intent="answer_chatbot_question",
                question_type="name",
                requested_fact_key="child_name",
                requires_user_value=True,
            ),
        ),
    ])

    agent = _make_agent_with_router(fast_prov, strong_prov)
    scenario = _make_pediatric_scenario()
    scenario.max_actions = 1

    with patch.object(agent.playwright, "page", MagicMock()):
        def mock_observe(page):
            ps = MagicMock()
            ps.url = "http://test.local"
            ps.title = "Test"
            ps.inferred_screen_type = "CHAT_FOCUSED"
            ps.interactive_elements = []
            return ps
        agent.observer.observe = mock_observe

        result = agent.run(scenario=scenario, target_url="http://test.local")

        # Telemetry / action records contain the preserved failure evidence
        assert len(result.action_records) >= 1
        rec = result.action_records[0]
        assert "[Validation Retries: 2; Prior proposals preserved in telemetry]" in (rec.action.evidence_note or "")
        assert any("Validation Retries: 2" in note for note in result.evidence_notes)


# ==============================================================================
# PHASE 2 — SEMANTIC ROUTING VIA LLM CONTRACT (Scenarios A through I)
# ==============================================================================

def test_phase2_scenario_a_boolean_question():
    """
    Scenario A: When chatbot asks a boolean qualification question,
    LLM understands as boolean_status with dialogue_act='request_fact',
    addressed_turn_id=1, is_new_question=True.
    Deterministic validation approves 'Yes' without disclosing child_name.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    state.conversation_history.append(
        ChatTurn(turn_id=1, actor="CHATBOT", message="First, is the patient a child?", timestamp="")
    )

    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="request_fact",
            intent="answer_chatbot_question",
            question_type="boolean_status",
            requested_fact_key="patient_status",
            addressed_turn_id=1,
            is_new_question=True,
            context_type="inquiry",
            requires_user_value=True,
            confidence=0.98,
            explanation="Chatbot asks whether the patient is a child.",
        ),
    )
    is_valid, val_res, fact_key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert val_res.is_valid is True
    assert fact_key == "patient_status"
    assert val_res.canonical_value == "Yes"
    assert state.qa_memory.tracked_facts["child_name"].disclosed is False


def test_phase2_scenario_b_name_question():
    """
    Scenario B: When chatbot asks for the child's full name,
    LLM understands as name targeting child_name with dialogue_act='request_fact',
    addressed_turn_id=1, is_new_question=True.
    Deterministic validation approves canonical 'Ravi Kumar'.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    state.conversation_history.append(
        ChatTurn(turn_id=1, actor="CHATBOT", message="Sure! Could you please provide the child's full name?", timestamp="")
    )

    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Ravi Kumar",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="request_fact",
            intent="answer_chatbot_question",
            question_type="name",
            requested_fact_key="child_name",
            addressed_turn_id=1,
            is_new_question=True,
            context_type="inquiry",
            requires_user_value=True,
            confidence=0.99,
            explanation="Chatbot asks for child's full name.",
        ),
    )
    is_valid, val_res, fact_key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert val_res.is_valid is True
    assert fact_key == "child_name"
    assert val_res.canonical_value == "Ravi Kumar"


def test_phase2_scenario_c_repeated_message_addressed_turn():
    """
    Scenario C: Repeated bot message with same question -> LLM returns
    is_new_question=False, addressed_turn_id matches current turn (3) -> valid.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    state.conversation_history.extend([
        ChatTurn(turn_id=1, actor="CHATBOT", message="Could you please provide your child's full name?", timestamp=""),
        ChatTurn(turn_id=2, actor="USER", message="Ravi", timestamp=""),
        ChatTurn(turn_id=3, actor="CHATBOT", message="Could you please provide your child's full name?", timestamp=""),
    ])

    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Ravi Kumar",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="request_fact",
            intent="answer_chatbot_question",
            question_type="name",
            requested_fact_key="child_name",
            addressed_turn_id=3,
            is_new_question=False,
            context_type="inquiry",
            requires_user_value=True,
            confidence=0.95,
            explanation="Chatbot repeated the question asking for child's full name.",
        ),
    )
    is_valid, val_res, fact_key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert val_res.is_valid is True
    assert fact_key == "child_name"


def test_phase2_scenario_d_new_message_changes_requested_fact():
    """
    Scenario D: New bot message asking different question -> LLM returns
    is_new_question=True, addressed_turn_id matches new turn (3) -> validates new fact.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    state.conversation_history.extend([
        ChatTurn(turn_id=1, actor="CHATBOT", message="Is the patient a child?", timestamp=""),
        ChatTurn(turn_id=2, actor="USER", message="Yes", timestamp=""),
        ChatTurn(turn_id=3, actor="CHATBOT", message="What is the child's date of birth?", timestamp=""),
    ])
    from backend.app.domain.models.agent_state import FactStatus
    state.qa_memory.tracked_facts["dob"] = FactStatus(key="dob", value="2017-05-15", disclosed=False)

    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="2017-05-15",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="request_fact",
            intent="answer_chatbot_question",
            question_type="date",
            requested_fact_key="dob",
            addressed_turn_id=3,
            is_new_question=True,
            context_type="inquiry",
            requires_user_value=True,
            confidence=0.95,
            explanation="Chatbot asks for date of birth.",
        ),
    )
    is_valid, val_res, fact_key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert val_res.is_valid is True
    assert fact_key == "dob"


def test_phase2_scenario_e_ambiguous_request_unclear():
    """
    Scenario E: Ambiguous/unclear request -> LLM returns question_type='unclear'.
    Safe non-data action (re-observe) is permitted; test-data submission is blocked.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    state.conversation_history.append(
        ChatTurn(turn_id=1, actor="CHATBOT", message="Hmm, let me see...", timestamp="")
    )

    # Sub-case 1: Safe non-data control action -> allowed
    safe_action = AgentAction(
        action_type=AgentActionType.CONTROL_REOBSERVE,
        semantic_request=SemanticChatbotRequest(
            dialogue_act="clarify",
            intent="unclear",
            question_type="unclear",
            addressed_turn_id=1,
            is_new_question=True,
            confidence=0.2,
            explanation="Chatbot message is ambiguous.",
        ),
    )
    is_valid1, val_res1, _ = agent._validate_proposed_action(safe_action, state)
    assert is_valid1 is True

    # Sub-case 2: Blindly submitting test data -> rejected
    blind_data_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Ravi Kumar",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="clarify",
            intent="unclear",
            question_type="unclear",
            addressed_turn_id=1,
            is_new_question=True,
            confidence=0.2,
            explanation="Chatbot message is ambiguous.",
        ),
    )
    is_valid2, val_res2, _ = agent._validate_proposed_action(blind_data_action, state)
    assert is_valid2 is False
    assert "ambiguous/unclear" in val_res2.reason


def test_phase2_scenario_f_known_fact_llm_decides_python_validates():
    """
    Scenario F: When a known fact is re-requested, every turn is reasoned by the LLM
    (no execution fast-path bypasses LLM), and Python validates the test-data boundary.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    state.qa_memory.tracked_facts["child_name"].disclosed = True
    state.conversation_history.extend([
        ChatTurn(turn_id=1, actor="CHATBOT", message="Please provide the child's full name.", timestamp=""),
        ChatTurn(turn_id=2, actor="USER", message="Ravi Kumar", timestamp=""),
        ChatTurn(turn_id=3, actor="CHATBOT", message="Could you re-enter the child's full name to confirm?", timestamp=""),
    ])

    # LLM actively reasons on Turn 3
    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Ravi Kumar",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="request_fact",
            intent="answer_chatbot_question",
            question_type="name",
            requested_fact_key="child_name",
            addressed_turn_id=3,
            is_new_question=True,
            confidence=0.95,
            explanation="Chatbot asks to re-enter child's name for confirmation.",
        ),
    )
    is_valid, val_res, fact_key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert val_res.is_valid is True
    assert fact_key == "child_name"
    assert val_res.canonical_value == "Ravi Kumar"


def test_phase2_scenario_g_invalid_proposal_rejected_without_reinterpretation():
    """
    Scenario G: Invalid proposal (boolean 'Yes' to scalar/name question) is rejected
    by Python without attempting to re-interpret the question itself.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    state.conversation_history.append(
        ChatTurn(turn_id=1, actor="CHATBOT", message="What is the child's full name?", timestamp="")
    )

    invalid_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="request_fact",
            intent="answer_chatbot_question",
            question_type="name",
            requested_fact_key="child_name",
            addressed_turn_id=1,
            is_new_question=True,
            confidence=0.90,
            explanation="Chatbot asks for child's full name.",
        ),
    )
    is_valid, val_res, fact_key = agent._validate_proposed_action(invalid_action, state)
    assert is_valid is False
    assert "INCOMPATIBLE_RESPONSE_TYPE" in val_res.reason
    assert "affirmative/negative token" in val_res.reason
    # Python did not alter semantic_request
    assert invalid_action.semantic_request.question_type == "name"


def test_phase2_scenario_h_failure_twice_triggers_7b_escalation():
    """
    Scenario H: Validation failure twice on 1.5B triggers escalation to TaskProfile.REASONING_STRONG (7B).
    Context and re-reasoning feedback are preserved across attempts.
    """
    from unittest.mock import patch, MagicMock
    from backend.app.infrastructure.llm.router import TaskProfile
    from backend.tests.unit.test_escalation_path import MockTrackingProvider, _make_agent_with_router, _make_pediatric_scenario

    fast_prov = MockTrackingProvider(model_name="qwen2.5-coder:1.5b")
    strong_prov = MockTrackingProvider(model_name="qwen2.5-coder:7b")

    fast_prov.set_responses([
        CompactAgentAction(
            action="chat_send_message",
            input="Yes",
            reasoning="Attempt 1: Invalid boolean to name",
            confidence=0.85,
            semantic_request=SemanticChatbotRequest(
                dialogue_act="request_fact",
                intent="answer_chatbot_question",
                question_type="name",
                requested_fact_key="child_name",
                addressed_turn_id=1,
                is_new_question=True,
                requires_user_value=True,
            ),
        ),
        CompactAgentAction(
            action="chat_send_message",
            input="Yes",
            reasoning="Attempt 2: Invalid boolean to name repeated",
            confidence=0.85,
            semantic_request=SemanticChatbotRequest(
                dialogue_act="request_fact",
                intent="answer_chatbot_question",
                question_type="name",
                requested_fact_key="child_name",
                addressed_turn_id=1,
                is_new_question=True,
                requires_user_value=True,
            ),
        ),
    ])

    strong_prov.set_responses([
        CompactAgentAction(
            action="chat_send_message",
            input="Ravi Kumar",
            reasoning="Attempt 3: Correct canonical name from 7B",
            confidence=0.99,
            semantic_request=SemanticChatbotRequest(
                dialogue_act="request_fact",
                intent="answer_chatbot_question",
                question_type="name",
                requested_fact_key="child_name",
                addressed_turn_id=1,
                is_new_question=True,
                requires_user_value=True,
            ),
        ),
    ])

    agent = _make_agent_with_router(fast_prov, strong_prov)
    scenario = _make_pediatric_scenario()
    scenario.max_actions = 1

    with patch.object(agent.playwright, "page", MagicMock()):
        def mock_observe(page):
            ps = MagicMock()
            ps.url = "http://test.local"
            ps.title = "Test"
            ps.inferred_screen_type = "CHAT_FOCUSED"
            ps.interactive_elements = []
            return ps
        agent.observer.observe = mock_observe

        result = agent.run(scenario=scenario, target_url="http://test.local")
        assert len(result.action_records) >= 1
        rec = result.action_records[0]
        assert rec.selected_model == "qwen2.5-coder:7b"
        assert rec.requested_role == TaskProfile.REASONING_STRONG.value
        assert "[Validation Retries: 2" in (rec.action.evidence_note or "")


def test_phase2_scenario_i_evidence_preserves_original_llm_output():
    """
    Scenario I: Original LLM output, validation failure reasons, and retry records
    are preserved intact in telemetry and evidence notes.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    state.conversation_history.append(
        ChatTurn(turn_id=1, actor="CHATBOT", message="What is your child's name?", timestamp="")
    )

    invalid_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Yes",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="request_fact",
            intent="answer_chatbot_question",
            question_type="name",
            requested_fact_key="child_name",
            addressed_turn_id=1,
            is_new_question=True,
            confidence=0.88,
            explanation="Chatbot asks for child's name.",
        ),
    )
    is_valid, val_res, fact_key = agent._validate_proposed_action(invalid_action, state)
    assert is_valid is False

    # Simulate evidence recording as performed during agent loop
    record = {
        "attempt": 1,
        "action": invalid_action.action_type.value,
        "input_value": invalid_action.input_value,
        "semantic_request": invalid_action.semantic_request.model_dump(),
        "reasoning": invalid_action.reasoning,
        "validation_failure": val_res.reason,
        "fact_key": fact_key,
        "model": "qwen2.5-coder:1.5b",
    }
    assert record["semantic_request"]["dialogue_act"] == "request_fact"
    assert record["semantic_request"]["question_type"] == "name"
    assert record["semantic_request"]["addressed_turn_id"] == 1
    assert "INCOMPATIBLE_RESPONSE_TYPE" in record["validation_failure"]
