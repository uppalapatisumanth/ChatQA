"""
Unit Tests for Universal Repeated Known-Fact Resolution and Latency Optimization.

Validates:
1. Repeated known-fact detected and reused with canonical ValueResolver value and evidence note.
2. Repeated known-fact reuse after transient chatbot runtime error recovery.
3. Repeated known-fact resolution with ValueResolver deterministic representation.
4. Chatbot repeatedly asking for the same known fact halts cleanly without infinite looping.
5. Domain neutrality: known-fact resolution across banking, travel, and enterprise IT domains.
"""
from unittest.mock import MagicMock
import pytest

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    ChatTurn,
    FactStatus,
    RuntimeErrorTracker,
    StopCondition,
)
from backend.app.domain.models.value_resolver import ValueResolver
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider


def _make_agent(mock_provider=None):
    return AutonomousQAAgent(
        provider=mock_provider or MockProvider(),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )


def _make_test_state(facts=None, metadata=None) -> AgentState:
    state = AgentState(
        execution_id="exec-known-facts-test-01",
        requirements=["Chatbot must collect user details and confirm."],
        persona_name="Test User",
        persona_tone="neutral",
        goal="Test repeated known-fact resolution",
        constraints=[],
    )
    if facts:
        for k, v in facts.items():
            state.qa_memory.tracked_facts[k] = FactStatus(
                key=k,
                value=v,
                disclosed=True,
                disclosed_at_step=1,
                submitted_representation=str(v),
            )
    if metadata:
        state.fixture_metadata = metadata
    return state


def test_repeated_known_fact_detected_and_reused():
    """
    (1) Test that when a chatbot re-asks for an already disclosed fact,
    it is detected without calling the LLM and reused with an explicit evidence note.
    """
    agent = _make_agent()
    state = _make_test_state(facts={
        "customer_name": "Alice Smith",
        "customer_age": 30,
        "service_type": "Consultation",
    })

    # Bot re-asks for customer_name
    bot_msg = "Could you please provide Alice Smith's full name?"
    result = agent._detect_requested_known_fact(state, bot_msg)

    assert result is not None
    fact_key, fact_status, resolved_val = result
    assert fact_key == "customer_name"
    assert resolved_val == "Alice Smith"
    assert fact_status.disclosed is True

    # Bot re-asks for age
    bot_msg_age = "What is Alice Smith's age?"
    result_age = agent._detect_requested_known_fact(state, bot_msg_age)

    assert result_age is not None
    fact_key_age, _, resolved_val_age = result_age
    assert fact_key_age == "customer_age"
    assert resolved_val_age == "30"


def test_repeated_known_fact_after_transient_runtime_error():
    """
    (2) Test that a transient chatbot runtime error does not break known-fact detection
    once the bot recovers with a re-asked question.
    """
    agent = _make_agent()
    state = _make_test_state(facts={
        "account_holder": "Bob Jones",
        "account_id": "ACC-9921",
    })

    # Bot encounters a transient error
    agent._update_qa_memory(
        state=state,
        step_id=1,
        user_msg="My account id is ACC-9921",
        bot_reply="Something went wrong. Please try again.",
    )
    assert state.qa_memory.runtime_errors.consecutive_runtime_errors == 1

    # Bot recovers on next turn and re-asks for account holder name
    bot_recovery_msg = "We had a momentary glitch. Could you please provide your account holder name?"
    agent._update_qa_memory(
        state=state,
        step_id=2,
        user_msg="ACC-9921",
        bot_reply=bot_recovery_msg,
    )
    # Consecutive errors should have reset
    assert state.qa_memory.runtime_errors.consecutive_runtime_errors == 0

    # Known-fact detection should resolve account_holder
    res = agent._detect_requested_known_fact(state, bot_recovery_msg)
    assert res is not None
    fact_key, _, resolved_val = res
    assert fact_key == "account_holder"
    assert resolved_val == "Bob Jones"


def test_repeated_known_fact_with_value_resolver():
    """
    (3) Test that ValueResolver is used to deterministically format scalar values,
    dates, or booleans when re-requested.
    """
    agent = _make_agent()
    metadata = {
        "booking_date": {
            "format": "YYYY-MM-DD",
            "type": "date",
        },
        "is_priority": {
            "type": "boolean",
            "format": "yes_no",
        }
    }
    state = _make_test_state(
        facts={
            "booking_date": "2026-10-15",
            "is_priority": True,
        },
        metadata=metadata,
    )

    # Re-ask date
    bot_msg = "Please confirm your booking date"
    res = agent._detect_requested_known_fact(state, bot_msg)
    assert res is not None
    key, fact, val = res
    assert key == "booking_date"
    assert val == "2026-10-15"

    # Confirmation query
    bot_msg_conf = "Is this booking priority?"
    res_conf = agent._detect_requested_known_fact(state, bot_msg_conf)
    assert res_conf is not None
    key_conf, _, val_conf = res_conf
    assert key_conf == "is_priority"
    assert val_conf in ("Yes", "yes", "true", "True")


def test_bot_repeatedly_asking_same_known_fact_halts_cleanly():
    """
    (4) Test that when the chatbot repeatedly asks for the same fact,
    auto-resubmission is capped (re_requested_count >= 2) and does not infinite loop.
    """
    agent = _make_agent()
    state = _make_test_state(facts={
        "serial_number": "SN-88392",
    })

    bot_msg = "What is your serial number?"

    # Turn 1
    res1 = agent._detect_requested_known_fact(state, bot_msg)
    assert res1 is not None
    fact1 = res1[1]
    fact1.re_requested_count += 1
    assert fact1.re_requested_count == 1

    # Turn 2
    res2 = agent._detect_requested_known_fact(state, bot_msg)
    assert res2 is not None
    fact2 = res2[1]
    fact2.re_requested_count += 1
    assert fact2.re_requested_count == 2

    # Turn 3: Cap reached, detector should decline to auto-resubmit
    res3 = agent._detect_requested_known_fact(state, bot_msg)
    assert res3 is None, "Should not auto-resubmit when re_requested_count >= 2"


def test_no_domain_leakage_in_known_fact_resolution():
    """
    (5) Test known-fact detection across diverse enterprise domains:
    - Airline / Travel: flight_number, departure_city
    - IT Helpdesk: asset_tag, incident_severity
    - FinTech: routing_number, transfer_amount
    All resolve correctly without any domain-specific code.
    """
    agent = _make_agent()
    travel_state = _make_test_state(facts={
        "flight_number": "UA442",
        "departure_city": "Chicago",
    })
    res_flight = agent._detect_requested_known_fact(travel_state, "Could you provide your flight number?")
    assert res_flight is not None
    assert res_flight[0] == "flight_number"
    assert res_flight[2] == "UA442"

    it_state = _make_test_state(facts={
        "asset_tag": "ASSET-9011",
        "incident_severity": "High",
    })
    res_asset = agent._detect_requested_known_fact(it_state, "Please specify the asset tag for your device.")
    assert res_asset is not None
    assert res_asset[0] == "asset_tag"
    assert res_asset[2] == "ASSET-9011"

    fintech_state = _make_test_state(facts={
        "routing_number": "123456789",
        "transfer_amount": "500.00",
    })
    res_fin = agent._detect_requested_known_fact(fintech_state, "What is your routing number?")
    assert res_fin is not None
    assert res_fin[0] == "routing_number"
    assert res_fin[2] == "123456789"


def test_compound_question_two_facts_distinguished():
    """
    (6) Test that a compound chatbot message asking for two distinct facts
    is parsed into separate RequestedFactRequest objects with correct question spans.
    """
    agent = _make_agent()
    state = _make_test_state(facts={
        "customer_age": 30,
        "phone_number": "555-1234",
    })

    bot_msg = "What is your age?\nWhat is your phone number?"
    requests = agent._parse_compound_fact_requests(state, bot_msg)

    assert len(requests) == 2
    keys = [r.fact_key for r in requests]
    assert "customer_age" in keys
    assert "phone_number" in keys
    assert requests[0].priority == 0
    assert requests[1].priority == 1


def test_compound_question_three_facts_distinguished():
    """
    (7) Test compound question with three distinct inquiries including a confirmation
    query, mapping them in order of priority.
    """
    agent = _make_agent()
    state = _make_test_state(facts={
        "child_name": "Ravi Kumar",
        "child_age": 7,
        "guardian_phone": "9000000000",
    })

    bot_msg = "Is Ravi a child?\nWhat is Ravi's age?\nWhat is Rahul's phone number?"
    requests = agent._parse_compound_fact_requests(state, bot_msg)

    assert len(requests) == 3
    assert requests[0].fact_key == "child_name"
    assert requests[0].context_type == "confirmation"
    assert requests[0].priority == 0

    assert requests[1].fact_key == "child_age"
    assert requests[1].context_type == "inquiry"
    assert requests[1].priority == 1

    assert requests[2].fact_key == "guardian_phone"
    assert requests[2].context_type == "inquiry"
    assert requests[2].priority == 2


def test_known_fact_mentioned_in_outro_not_requested():
    """
    (8) Test that mentions in transactional future promises / outros
    (e.g., 'Once I have those, I'll show you the full appointment summary')
    are stripped and never misclassified as active requests for appointment_type.
    """
    agent = _make_agent()
    state = _make_test_state(facts={
        "appointment_type": "General Pediatrics",
        "guardian_phone": "9000000000",
    })
    # appointment_type is disclosed, guardian_phone is NOT disclosed
    state.qa_memory.tracked_facts["appointment_type"].disclosed = True
    state.qa_memory.tracked_facts["guardian_phone"].disclosed = False

    bot_msg = (
        "What is Rahul's phone number?\n"
        "Once I have those, I'll show you the full appointment summary and ask for your confirmation."
    )
    requests = agent._parse_compound_fact_requests(state, bot_msg)

    # Only guardian_phone should be an active request; appointment_type in outro is ignored
    assert len(requests) == 1
    assert requests[0].fact_key == "guardian_phone"

    # Fast-path must yield None because guardian_phone is undisclosed
    known_res = agent._detect_requested_known_fact(state, bot_msg)
    assert known_res is None


def test_compound_question_age_and_phone_validates_7_as_age():
    """
    (9) Test that in a compound question asking for both age and phone number,
    proposing '7' validates against child_age and does NOT cross-contaminate
    with guardian_phone validation.
    """
    agent = _make_agent()
    state = _make_test_state(facts={
        "child_age": 7,
        "guardian_phone": "9000000000",
    })
    state.qa_memory.tracked_facts["child_age"].disclosed = False
    state.qa_memory.tracked_facts["guardian_phone"].disclosed = False

    bot_msg = "What is Ravi's age?\nWhat is Rahul's phone number?"
    state.conversation_history.append(
        ChatTurn(turn_id=1, timestamp="2026-09-23T12:00:00Z", actor="CHATBOT", message=bot_msg, step=1)
    )

    # Proposed age "7" -> should validate against child_age, leaving guardian_phone unresolved
    action_age = AgentAction(action_type=AgentActionType.CHAT_SEND_MESSAGE, input_value="7")
    is_valid_age, res_age, matched_key_age = agent._validate_proposed_action(action_age, state)
    assert is_valid_age is True
    assert matched_key_age == "child_age"
    assert res_age.canonical_value == 7

    # Proposed phone "9000000000" -> should validate against guardian_phone
    action_phone = AgentAction(action_type=AgentActionType.CHAT_SEND_MESSAGE, input_value="9000000000")
    is_valid_phone, res_phone, matched_key_phone = agent._validate_proposed_action(action_phone, state)
    assert is_valid_phone is True
    assert matched_key_phone == "guardian_phone"

    # Proposed invalid "bad_input" -> fails validation against first undisclosed fact
    action_bad = AgentAction(action_type=AgentActionType.CHAT_SEND_MESSAGE, input_value="bad_input")
    is_valid_bad, res_bad, _ = agent._validate_proposed_action(action_bad, state)
    assert is_valid_bad is False


def test_compound_question_known_age_unknown_phone_exact_structural_pattern():
    """
    (10) Exact structural pattern from live Evoberry Phase 9B run:
    Child name, age, and appointment type are disclosed; phone is undisclosed.
    Bot asks:
    - Is Ravi a child?
    - What is Ravi's age?
    - What is Rahul's phone number?
    - Outro: Once I have those, I'll show summary...

    Verifies:
    - Fast path does NOT return appointment_type or anything else (yields None).
    - Validation of '7' succeeds for child_age.
    """
    agent = _make_agent()
    state = _make_test_state(facts={
        "child_name": "Ravi Kumar",
        "child_age": 7,
        "appointment_type": "General Pediatrics",
        "preferred_date": "2026-09-29",
        "preferred_time": "14:00",
        "guardian_name": "Rahul Sharma",
        "guardian_phone": "9000000000",
    })
    # Set disclosed status
    for k in ["child_name", "child_age", "appointment_type"]:
        state.qa_memory.tracked_facts[k].disclosed = True
    for k in ["preferred_date", "preferred_time", "guardian_name", "guardian_phone"]:
        state.qa_memory.tracked_facts[k].disclosed = False

    bot_msg = (
        "Is Ravi a child?\n"
        "What is Ravi’s age?\n"
        "What is Rahul’s phone number?\n"
        "Once I have those, I’ll show you the full appointment summary and ask for your confirmation."
    )

    # Fast path must yield None because guardian_phone is undisclosed
    assert agent._detect_requested_known_fact(state, bot_msg) is None

    # Validate action proposing '7' -> passes as child_age
    state.conversation_history.append(
        ChatTurn(turn_id=1, timestamp="2026-09-23T12:00:00Z", actor="CHATBOT", message=bot_msg, step=1)
    )
    action = AgentAction(action_type=AgentActionType.CHAT_SEND_MESSAGE, input_value="7")
    is_valid, res, key = agent._validate_proposed_action(action, state)
    assert is_valid is True
    assert key == "child_age"


def test_domain_neutral_compound_requests_across_domains():
    """
    (11) Test domain neutrality of compound request parsing across Travel, FinTech, and IT domains.
    """
    agent = _make_agent()

    # Travel domain
    travel_state = _make_test_state(facts={
        "flight_number": "UA442",
        "departure_city": "Chicago",
    })
    reqs_travel = agent._parse_compound_fact_requests(
        travel_state, "Could you provide your flight number and departure city?"
    )
    assert len(reqs_travel) == 2
    travel_keys = {r.fact_key for r in reqs_travel}
    assert travel_keys == {"flight_number", "departure_city"}

    # FinTech domain
    fintech_state = _make_test_state(facts={
        "routing_number": "123456789",
        "account_number": "9876543210",
    })
    reqs_fin = agent._parse_compound_fact_requests(
        fintech_state, "Please provide your routing number and account number."
    )
    assert len(reqs_fin) == 2
    fin_keys = {r.fact_key for r in reqs_fin}
    assert fin_keys == {"routing_number", "account_number"}

    # IT domain
    it_state = _make_test_state(facts={
        "asset_tag": "ASSET-9011",
        "urgency_level": "High",
    })
    reqs_it = agent._parse_compound_fact_requests(
        it_state, "What is the asset tag and the urgency level for this issue?"
    )
    assert len(reqs_it) == 2
    it_keys = {r.fact_key for r in reqs_it}
    assert it_keys == {"asset_tag", "urgency_level"}


def test_deterministic_date_weekday_integrity():
    """
    (12) Verify weekday integrity: 2026-09-29 is deterministically a Tuesday.
    ChatQA must accept Tuesday and never accept Wednesday.
    """
    import datetime
    d = datetime.date(2026, 9, 29)
    assert d.strftime("%A") == "Tuesday"

    candidates = ValueResolver.get_deterministic_candidates("2026-09-29")
    candidate_lowers = [c.lower() for c in candidates]
    assert any("tuesday" in c for c in candidate_lowers)
    assert not any("wednesday" in c for c in candidate_lowers)

    # ValueResolver validation
    res_tue = ValueResolver.validate_action_value("2026-09-29", "Tuesday")
    assert res_tue.is_valid is True

    res_wed = ValueResolver.validate_action_value("2026-09-29", "Wednesday")
    assert res_wed.is_valid is False

