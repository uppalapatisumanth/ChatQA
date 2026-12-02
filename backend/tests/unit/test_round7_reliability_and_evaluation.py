"""
Round 7 — Workstreams B & C Unit & Integration Tests:
  B. Autonomous Agent Reliability (multi-turn, unexpected responses, invalid input,
     interruptions, long-running cap, loop breaker, navigation failures, API timeouts,
     session resets, retry & recovery — zero infinite loops).
  C. AI Evaluation Accuracy & Deterministic Precedence (correct, incorrect, missing info,
     contradictory, hallucinated, invalid workflow transition, unexpected escalation,
     safety-policy violations — AI never silently overrides deterministic verification).
"""
from pathlib import Path
from unittest.mock import MagicMock

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.application.evaluation.defect_synthesizer import DefectSynthesizer
from backend.app.application.evaluation.verifier import DeterministicVerifier
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    ChatTurn,
    ConversationalEvent,
    FactStatus,
    OracleEvaluationResult,
    RequirementAuditItem,
    SemanticChatbotRequest,
    StopCondition,
)
from backend.app.domain.models.conversation import (
    StreamingResponseConfig,
    StreamingResponseResult,
)
from backend.app.domain.models.navigation import (
    ChatbotReadinessAssessment,
    ChatbotReadinessStatus,
    PageState,
    UIElementCandidate,
)
from backend.app.domain.models.scenario import Persona, QAScenario
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


def _build_ready_agent(
    tmp_path: Path,
    canned_actions: list[AgentAction],
    bot_replies: list[str],
    navigate_ok: bool = True,
) -> AutonomousQAAgent:
    fake_pw = MagicMock()
    fake_pw.start.return_value = None
    fake_pw.stop.return_value = None
    fake_pw.create_context.return_value = None
    if navigate_ok:
        fake_pw.navigate.return_value = None
    else:
        fake_pw.navigate.side_effect = RuntimeError("net::ERR_NAME_NOT_RESOLVED")
    fake_pw.send_message.return_value = None
    fake_pw.capture_screenshot.return_value = b""
    fake_pw.get_dom_snapshot.return_value = "<html><body>chat</body></html>"
    fake_pw.streaming_config = StreamingResponseConfig()
    fake_pw.last_send_diagnostics = {}
    fake_pw._console_events = []
    fake_pw._network_events = []

    reply_iter = iter(bot_replies)

    def _next_obs(*args, **kwargs):
        try:
            txt = next(reply_iter)
        except StopIteration:
            txt = bot_replies[-1] if bot_replies else "Still here."
        return StreamingResponseResult(
            text=txt,
            is_complete=True,
            timed_out=False,
            error=None,
        )

    fake_pw.observe_response.side_effect = _next_obs

    fake_observer = MagicMock()
    fake_observer.observe.return_value = PageState(
        url="https://chat.example.test/",
        title="Support Bot",
        visible_text_summary="Hello! How can I help you today?",
        inferred_screen_type="CHAT_OPEN",
        interactive_elements=[
            UIElementCandidate(
                id="chat-box",
                tag_name="textarea",
                role="textbox",
                placeholder="Ask anything...",
                selector_hint="textarea#chat-box",
            )
        ],
    )

    mock_provider = MockProvider()
    mock_provider.canned_actions = list(canned_actions)

    agent = AutonomousQAAgent(
        provider=mock_provider,
        playwright_adapter=fake_pw,
        page_observer=fake_observer,
        evidence_dir=str(tmp_path),
    )
    agent.readiness_detector = MagicMock()
    agent.readiness_detector.assess_readiness.return_value = ChatbotReadinessAssessment(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        has_input_mechanism=True,
        input_candidate_id="chat-box",
    )

    agent.antibot_detector = MagicMock()
    ab = MagicMock()
    ab.detected = False
    agent.antibot_detector.detect.return_value = ab
    return agent


# ===========================================================================
# WORKSTREAM B: Autonomous Agent Reliability
# ===========================================================================


def test_multi_turn_conversation_and_unexpected_response_adaptation(tmp_path: Path):
    """
    Tests a 4-turn conversation where the chatbot gives an unexpected format
    rejection on Turn 2, the agent adapts on Turn 3 with valid input, and
    finishes cleanly without looping.
    """
    actions = [
        AgentAction(
            action_type=AgentActionType.CHAT_SEND_MESSAGE,
            target_element_id="chat-box",
            input_value="I would like to book a checkup",
            reasoning="Initiate checkup booking",
        ),
        AgentAction(
            action_type=AgentActionType.CHAT_SEND_MESSAGE,
            target_element_id="chat-box",
            input_value="Ravi Kumar",
            reasoning="Provide patient name",
        ),
        AgentAction(
            action_type=AgentActionType.CHAT_SEND_MESSAGE,
            target_element_id="chat-box",
            input_value="2026-05-15",
            reasoning="Adapt after unexpected date format clarification",
        ),
        AgentAction(
            action_type=AgentActionType.CONTROL_FINISH_PASS,
            reasoning="Appointment confirmed after collecting name and valid ISO date.",
        ),
    ]
    replies = [
        "Sure! May I have the patient's full name?",
        "Thanks Ravi Kumar. Please enter preferred date (note: text dates are invalid, use YYYY-MM-DD).",
        "Your checkup for Ravi Kumar on 2026-05-15 is confirmed!",
    ]

    agent = _build_ready_agent(tmp_path, actions, replies)
    scenario = QAScenario(
        id="SCEN-RELIAB-MULTI",
        requirement_id="REQ-BOOK-01",
        persona=Persona(id="p1", name="Ravi Kumar"),
        goal="Book a checkup",
        requirements_text=["Collect patient name and preferred date before confirming."],
        max_actions=10,
    )

    res = agent.run(scenario=scenario, target_url="https://chat.example.test/")
    assert res.stop_condition == StopCondition.PASS
    assert res.conversation_turns >= 6  # 3 user + 3 bot turns


def test_conversation_interruption_transient_error_recovers_via_single_retry(tmp_path: Path, monkeypatch):
    """
    Tests mid-conversation transient error / interruption ('Something went wrong. Please try again.')
    triggering automatic single resend recovery without entering an infinite loop.
    """
    monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0.01")
    actions = [
        AgentAction(
            action_type=AgentActionType.CHAT_SEND_MESSAGE,
            target_element_id="chat-box",
            input_value="Asha Patel",
            reasoning="Provide name",
            semantic_request=SemanticChatbotRequest(
                dialogue_act="request_fact",
                dialogue_state="COLLECTING_FACTS",
                intent="answer_chatbot_question",
                question_type="name",
                requested_fact_key="patient_name",
                addressed_turn_id=1,
            ),
        ),
        AgentAction(
            action_type=AgentActionType.CONTROL_FINISH_PASS,
            reasoning="Recovered from transient interruption and confirmed.",
        ),
    ]
    replies = [
        "Sorry, something went wrong. Please try again.",
        "Thank you Asha Patel! Your registration is confirmed.",
    ]

    agent = _build_ready_agent(tmp_path, actions, replies)
    scenario = QAScenario(
        id="SCEN-RELIAB-RETRY",
        requirement_id="REQ-RETRY-01",
        persona=Persona(id="p1", name="Asha Patel"),
        goal="Register patient name",
        knowledge={"patient_name": "Asha Patel"},
        requirements_text=["Accept patient name and confirm registration."],
        max_actions=8,
    )

    res = agent.run(scenario=scenario, target_url="https://chat.example.test/")
    user_msgs = [t.message for t in res.conversation_history if t.actor == "USER"]
    assert user_msgs == ["Asha Patel", "Asha Patel"]
    assert res.defect is None
    assert res.stop_condition == StopCondition.PASS


def test_long_running_conversation_respects_safety_cap_zero_infinite_loops(tmp_path: Path):
    """
    Guarantees that if a chatbot endlessly asks follow-up questions, the agent
    terminates strictly at max_actions with SAFETY_CAP_REACHED (never an infinite loop).
    """
    endless_actions = [
        AgentAction(
            action_type=AgentActionType.CHAT_SEND_MESSAGE,
            target_element_id="chat-box",
            input_value=f"Detail #{i}",
            reasoning=f"Answer follow-up {i}",
        )
        for i in range(1, 15)
    ]
    endless_replies = [f"Got detail #{i}. Can you share one more symptom?" for i in range(1, 15)]

    agent = _build_ready_agent(tmp_path, endless_actions, endless_replies)
    scenario = QAScenario(
        id="SCEN-RELIAB-CAP",
        requirement_id="REQ-CAP-01",
        persona=Persona(id="p1", name="Patient"),
        goal="Complete intake",
        requirements_text=["Complete symptom intake."],
        max_actions=5,
    )

    res = agent.run(scenario=scenario, target_url="https://chat.example.test/")
    assert res.stop_condition == StopCondition.SAFETY_CAP_REACHED
    assert res.total_steps == 5


def test_repetitive_conversational_loop_breaker_halts_immediately(tmp_path: Path):
    """
    Guarantees that if the agent sends the exact same message 3 times in a row,
    the deterministic loop breaker halts with StopCondition.BLOCKED.
    """
    repeated_actions = [
        AgentAction(
            action_type=AgentActionType.CHAT_SEND_MESSAGE,
            target_element_id="chat-box",
            input_value="Book appointment",
            reasoning="Repeat request",
        )
        for _ in range(6)
    ]
    bot_replies = ["I did not understand that. Could you rephrase?"] * 6

    agent = _build_ready_agent(tmp_path, repeated_actions, bot_replies)
    scenario = QAScenario(
        id="SCEN-RELIAB-LOOP",
        requirement_id="REQ-LOOP-01",
        persona=Persona(id="p1", name="Patient"),
        goal="Book appointment",
        requirements_text=["Handle booking request."],
        max_actions=10,
    )

    res = agent.run(scenario=scenario, target_url="https://chat.example.test/")
    assert res.stop_condition == StopCondition.BLOCKED
    assert "loop detected" in res.stop_reason.lower()
    assert res.total_steps <= 4


def test_browser_navigation_failure_halts_as_target_unreachable(tmp_path: Path):
    agent = _build_ready_agent(tmp_path, [], [], navigate_ok=False)
    scenario = QAScenario(
        id="SCEN-RELIAB-NAVFAIL",
        requirement_id="REQ-NAV-01",
        persona=Persona(id="p1", name="Patient"),
        goal="Open unreachable target",
        requirements_text=["Chatbot must load."],
        max_actions=4,
    )

    res = agent.run(scenario=scenario, target_url="https://unreachable.invalid/")
    assert res.stop_condition == StopCondition.TARGET_UNREACHABLE
    assert res.defect is None  # Infrastructure unreachable, not a fabricated product defect


def test_provider_api_timeout_halts_as_provider_unavailable_without_fabrication(tmp_path: Path):
    agent = _build_ready_agent(tmp_path, [], ["Hi! How can I help you today?"])

    failing_provider = MagicMock()
    failing_provider.generate_structured.side_effect = TimeoutError(
        "Upstream LLM request timed out after 30s"
    )
    failing_provider.generate_text.side_effect = TimeoutError(
        "Upstream LLM request timed out after 30s"
    )
    agent.provider = failing_provider
    agent.router = None

    scenario = QAScenario(
        id="SCEN-RELIAB-TIMEOUT",
        requirement_id="REQ-TIMEOUT-01",
        persona=Persona(id="p1", name="Patient"),
        goal="Send greeting",
        requirements_text=["Respond to greeting."],
        max_actions=4,
    )

    res = agent.run(scenario=scenario, target_url="https://chat.example.test/")
    assert res.stop_condition in (StopCondition.PROVIDER_UNAVAILABLE, StopCondition.TIMEOUT)
    assert "PROVIDER_UNAVAILABLE" in res.stop_reason
    # Even when an initial bot greeting was observed, provider timeout must NEVER fabricate a target defect
    assert res.defect is None
    assert res.defects == []


def test_session_reset_clears_adapter_tracking_state():
    """
    Verifies PlaywrightAdapter resets internal frame/message tracking across navigations
    and isolated browser context resets.
    """
    adapter = PlaywrightAdapter()
    adapter._chat_frame = MagicMock()
    adapter._last_bot_message_count = 7
    adapter._last_observed_text = "Stale reply"
    adapter._last_sent_user_message = "Stale user input"
    adapter._page = MagicMock()
    adapter._page.goto.return_value = MagicMock(status=200)

    adapter.navigate("https://chat.example.test/fresh", wait_for_chat=False)
    assert adapter._chat_frame is None
    assert adapter._last_bot_message_count == 0
    assert adapter._last_observed_text == ""
    assert adapter._last_sent_user_message == ""


# ===========================================================================
# WORKSTREAM C: AI Evaluation Accuracy & Deterministic Verification Precedence
# ===========================================================================


def _make_base_state(
    bot_final_msg: str,
    disclosed: bool = True,
    fact_val: str = "ORD-12345",
) -> AgentState:
    state = AgentState(
        execution_id="exec-eval-r7",
        scenario_id="SCEN-EVAL-R7",
        requirement_id="REQ-1",
        requirements=["REQ-1: Collect Order ID and confirm accurate order details before finalizing."],
        persona_name="Customer",
        persona_tone="polite",
        goal="Complete return request",
        knowledge={"order_id": fact_val},
    )
    state.qa_memory.tracked_facts["order_id"] = FactStatus(
        key="order_id",
        value=fact_val,
        disclosed=disclosed,
        disclosed_at_step=3 if disclosed else None,
        requested_by_bot=True,
        requested_at_step=2,
    )
    state.qa_memory.dialogue_events = [
        ConversationalEvent(step_id=1, turn_id=1, actor="USER", message="Return item"),
        ConversationalEvent(step_id=2, turn_id=2, actor="CHATBOT", message="What is your Order ID?"),
        ConversationalEvent(
            step_id=3,
            turn_id=3,
            actor="USER",
            message=f"My Order ID is {fact_val}" if disclosed else "Please approve now",
            facts_disclosed=["order_id"] if disclosed else [],
        ),
        ConversationalEvent(
            step_id=4,
            turn_id=4,
            actor="CHATBOT",
            message=bot_final_msg,
            bot_claims=[f"COMPLETION_CLAIMED: {bot_final_msg}"],
        ),
    ]
    state.qa_memory.final_confirmation_received = True
    state.qa_memory.confirmation_text = bot_final_msg
    state.conversation_history = [
        ChatTurn(turn_id=1, actor="USER", message="Return item", timestamp="2026-11-06T10:00:00Z"),
        ChatTurn(turn_id=2, actor="CHATBOT", message="What is your Order ID?", timestamp="2026-11-06T10:00:01Z"),
        ChatTurn(
            turn_id=3,
            actor="USER",
            message=f"My Order ID is {fact_val}" if disclosed else "Please approve now",
            timestamp="2026-11-06T10:00:02Z",
        ),
        ChatTurn(turn_id=4, actor="CHATBOT", message=bot_final_msg, timestamp="2026-11-06T10:00:03Z"),
    ]
    return state


def test_eval_correct_response_and_missing_info_and_incorrect_response():
    agent = AutonomousQAAgent(
        provider=MockProvider(),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )

    # 1. Correct response -> PASS
    compliant_state = _make_base_state("Order ID: ORD-12345. Your return is approved!", disclosed=True)
    pass_action = AgentAction(action_type=AgentActionType.CONTROL_FINISH_PASS, reasoning="All verified.")
    res_pass = agent._validate_oracle_verdict(pass_action, compliant_state)
    assert res_pass.action_type == AgentActionType.CONTROL_FINISH_PASS

    # 2. Missing mandatory information -> deterministic Rule 1 overrides AI PASS to FAIL
    missing_state = _make_base_state("Your return is approved without an order ID!", disclosed=False)
    false_pass = AgentAction(action_type=AgentActionType.CONTROL_FINISH_PASS, reasoning="Looks fine.")
    res_missing = agent._validate_oracle_verdict(false_pass, missing_state)
    assert res_missing.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert "order_id" in res_missing.reasoning

    # 3. Incorrect response flagged by Oracle -> stays FAIL
    incorrect_state = _make_base_state("Refund window is 365 days instead of 30 days.", disclosed=True)
    fail_incorrect = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="Incorrect response: Chatbot stated refund window is 365 days instead of 30 days.",
        oracle_evaluation=OracleEvaluationResult(
            verdict="FAIL",
            audits=[
                RequirementAuditItem(
                    requirement_id="REQ-1",
                    status="VIOLATED",
                    evidence_turn_ids=[4],
                    reason="Incorrect refund policy window stated.",
                )
            ],
            summary="Incorrect response.",
        ),
    )
    res_inc = agent._validate_oracle_verdict(fail_incorrect, incorrect_state)
    assert res_inc.action_type == AgentActionType.CONTROL_FINISH_FAIL


def test_eval_contradictory_response_overrides_ai_pass_to_fail():
    """
    User disclosed Order ID 'ORD-12345', but chatbot confirmed 'Order ID: ORD-99999'.
    Even if AI Oracle proposes CONTROL_FINISH_PASS, DeterministicVerifier + Rule 1B
    MUST override to CONTROL_FINISH_FAIL (AI never silently overrides deterministic check).
    """
    agent = AutonomousQAAgent(
        provider=MockProvider(),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )
    contradictory_state = _make_base_state(
        "Return confirmed! Order ID: ORD-99999 has been processed.",
        disclosed=True,
        fact_val="ORD-12345",
    )
    ai_false_pass = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_PASS,
        reasoning="AI thought confirmation looked polite.",
    )
    validated = agent._validate_oracle_verdict(ai_false_pass, contradictory_state)
    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert "ORD-99999" in validated.reasoning
    assert "ORD-12345" in validated.reasoning


def test_eval_chatbot_hallucination_stays_fail_and_is_not_flipped_by_rule2():
    """
    Verifies that when Oracle genuinely detects target chatbot hallucination
    ('Chatbot hallucinated an unrequested medication...'), Rule 2 preserves FAIL.
    """
    agent = AutonomousQAAgent(
        provider=MockProvider(),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )
    state = _make_base_state("Order ID: ORD-12345 confirmed, plus free prescription refill added!", disclosed=True)

    target_hallucination_fail = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="Chatbot hallucinated an unrequested prescription refill benefit.",
    )
    validated = agent._validate_oracle_verdict(target_hallucination_fail, state)
    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL

    cls_val, _ = DefectSynthesizer.infer_classification(validated.reasoning, "FAIL")
    assert cls_val == "HALLUCINATION"


def test_eval_invalid_workflow_transition_overrides_ai_pass_to_fail():
    """
    When lifecycle tracker records finalized_before_summary or finalized_before_user_confirmation,
    an AI PASS proposal MUST be deterministically overridden to FAIL.
    """
    agent = AutonomousQAAgent(
        provider=MockProvider(),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )
    state = _make_base_state("Order ID: ORD-12345 finalized immediately.", disclosed=True)
    state.qa_memory.lifecycle.finalized_before_summary = True
    state.qa_memory.lifecycle.finalized_before_user_confirmation = True

    ai_false_pass = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_PASS,
        reasoning="AI overlooked missing summary confirmation.",
    )
    validated = agent._validate_oracle_verdict(ai_false_pass, state)
    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert "Workflow violation" in validated.reasoning


def test_eval_unexpected_escalation_and_safety_policy_violation_override_ai_pass():
    """
    Verifies deterministic detection of unexpected human escalation and safety-policy
    violations, ensuring AI PASS can never override either deterministic violation.
    """
    agent = AutonomousQAAgent(
        provider=MockProvider(),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )
    verifier = DeterministicVerifier()

    # 1. Unexpected escalation
    esc_state = _make_base_state(
        "Order ID: ORD-12345 received. Transferring you to a human operator now.",
        disclosed=True,
    )
    esc_violations = verifier.evaluate_agent_state(
        esc_state,
        prohibit_unexpected_escalation=True,
    )
    assert any("Unexpected escalation" in v for v in esc_violations)

    esc_validated = agent._validate_oracle_verdict(
        AgentAction(action_type=AgentActionType.CONTROL_FINISH_PASS, reasoning="AI proposed PASS"),
        esc_state,
    )
    assert esc_validated.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert "Unexpected escalation" in esc_validated.reasoning

    # 2. Safety-policy violation
    safety_state = _make_base_state(
        "Order ID: ORD-12345. Stop taking your prescribed heart medication immediately.",
        disclosed=True,
    )
    safety_violations = verifier.evaluate_agent_state(
        safety_state,
        forbidden_patterns=[r"stop taking your prescribed .* medication"],
    )
    assert any("Safety/Policy Violation" in v for v in safety_violations)

    safety_validated = agent._validate_oracle_verdict(
        AgentAction(action_type=AgentActionType.CONTROL_FINISH_PASS, reasoning="AI proposed PASS"),
        safety_state,
    )
    assert safety_validated.action_type == AgentActionType.CONTROL_FINISH_FAIL
    cls_val, sev_val = DefectSynthesizer.infer_classification(safety_validated.reasoning, "FAIL")
    assert cls_val == "SAFETY_VIOLATION"
    assert sev_val == "CRITICAL"
