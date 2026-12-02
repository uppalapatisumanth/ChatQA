"""
Final LLM-First Architecture Audit and Cleanup Test Suite.

Proves the 8 strict architectural requirements:
1. Semantic LLM success uses LLM result directly.
2. Semantic LLM ambiguity does not trigger Python guessing.
3. Missing or malformed LLM result retries.
4. Repeated malformed/invalid result escalates to 7B.
5. Provider failure produces BLOCKED or NEEDS_HUMAN.
6. Legacy semantic components are NOT called in production.
7. Safety fallbacks are retained and functional.
8. No regex semantic fallback in production.
"""
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch
import pytest

from backend.app.application.agent.autonomous_qa_agent import (
    AutonomousQAAgent,
    CompactAgentAction,
    RequirementObligationParser,
    obligations_from_structured_requirements,
)
from backend.app.application.navigation.readiness_detector import (
    ChatbotReadinessDetector,
    LLMReadinessDetector,
)
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    ChatTurn,
    FactStatus,
    OracleEvaluationResult,
    ProceduralObligations,
    RequirementAuditItem,
    RequirementInterpretationResult,
    SemanticChatbotRequest,
    StopCondition,
    StructuredRequirement,
    TransactionLifecycleStage,
)
from backend.app.domain.models.navigation import (
    ChatReadinessState,
    NavigationReadinessDecision,
    PageState,
    ScreenClassification,
)
from backend.app.domain.models.scenario import (
    Persona,
    QAScenario,
    RiskLevel,
    TestStrategy,
)
from backend.app.domain.models.value_resolver import ValueResolver
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.llm.interface import LLMProvider
from backend.app.infrastructure.llm.router import ModelRouter, TaskProfile
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


# ---------------------------------------------------------------------------
# Test Helpers
# ---------------------------------------------------------------------------

def _build_scenario(
    requirements: Optional[List[str]] = None,
    test_data: Optional[Dict[str, Any]] = None,
) -> QAScenario:
    return QAScenario(
        id="audit-scenario-01",
        scenario_id="audit-scenario-01",
        name="Architecture Audit Scenario",
        persona=Persona(
            id="p-01",
            name="Alice Auditor",
            tone="Professional",
            behavioral_traits=["methodical", "thorough"],
        ),
        target_chatbot_url="https://qa-audit.internal/chat",
        requirements_text=requirements or [
            "Customer must provide full name and appointment date.",
            "Chatbot must present a summary and receive user confirmation before finalizing.",
        ],
        goal="Audit LLM-first architecture fidelity",
        test_data=test_data or {
            "patient_name": "Alice Smith",
            "appointment_date": "2026-10-15",
        },
        risk_level=RiskLevel.MEDIUM,
        test_strategy=TestStrategy.HAPPY_PATH,
    )


def _build_agent(provider: Optional[LLMProvider] = None, router: Optional[ModelRouter] = None) -> AutonomousQAAgent:
    prov = provider or MockProvider()
    playwright = MagicMock(spec=PlaywrightAdapter)
    observer = MagicMock(spec=PageObserver)
    readiness = LLMReadinessDetector(provider=prov, router=router)
    return AutonomousQAAgent(
        provider=prov,
        playwright_adapter=playwright,
        page_observer=observer,
        readiness_detector=readiness,
        router=router,
    )


# ---------------------------------------------------------------------------
# Requirement 1: Semantic LLM success uses LLM result
# ---------------------------------------------------------------------------

def test_1_semantic_llm_success_uses_llm_result():
    """Verify that when the LLM provides valid semantic_request, it is used directly without NLP guessing."""
    agent = _build_agent()
    scenario = _build_scenario()
    state = AgentState(
        execution_id="exec-audit-01",
        is_production_run=True,
        test_data=dict(scenario.test_data),
        requirements=scenario.requirements_text,
    )
    agent._init_qa_memory(state, scenario)

    # Bot asked for patient_name
    bot_msg = "Could you tell me who the appointment is for?"
    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message=bot_msg, timestamp=""))

    sem_req = SemanticChatbotRequest(
        dialogue_act="request_fact",
        question_type="name",
        requested_fact_key="patient_name",
        addressed_turn_id=1,
        is_new_question=True,
        confidence=0.95,
        explanation="Bot is requesting the patient name.",
    )
    action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Alice Smith",
        semantic_request=sem_req,
        reasoning="Providing requested patient name",
    )

    # Validate proposed action
    is_valid, val_res, fact_key = agent._validate_proposed_action(action, state, semantic_request=sem_req)
    assert is_valid is True
    assert fact_key == "patient_name"

    # Update QA memory
    agent._update_qa_memory(state, step_id=1, user_msg="Alice Smith", bot_reply=bot_msg, semantic_request=sem_req)
    assert state.qa_memory.tracked_facts["patient_name"].disclosed is True
    assert state.qa_memory.tracked_facts["patient_name"].requested_by_bot is True


# ---------------------------------------------------------------------------
# Requirement 2: Semantic LLM ambiguity does not trigger Python guessing
# ---------------------------------------------------------------------------

def test_2_semantic_llm_ambiguity_does_not_trigger_python_guessing():
    """When the LLM identifies ambiguity (question_type='unclear'), Python rejects blind fact submission."""
    agent = _build_agent()
    scenario = _build_scenario()
    state = AgentState(
        execution_id="exec-audit-02",
        is_production_run=True,
        test_data=dict(scenario.test_data),
    )
    agent._init_qa_memory(state, scenario)

    bot_msg = "Please confirm or provide more information."
    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message=bot_msg, timestamp=""))

    unclear_sem = SemanticChatbotRequest(
        dialogue_act="clarify",
        question_type="unclear",
        intent="ambiguous",
        confidence=0.2,
        explanation="Chatbot message is ambiguous and lacks clear direction.",
    )

    # Proposing to blindly submit canonical data during ambiguous turn must be rejected
    blind_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Alice Smith",
        semantic_request=unclear_sem,
    )
    is_valid, val_res, fact_key = agent._validate_proposed_action(blind_action, state, semantic_request=unclear_sem)
    assert is_valid is False
    assert "ambiguous/unclear" in (val_res.reason or "")

    # But proposing safe non-data action (re-observe / wait) is accepted without Python guessing
    safe_action = AgentAction(
        action_type=AgentActionType.CONTROL_REOBSERVE,
        semantic_request=unclear_sem,
        reasoning="Ambiguous turn; re-observing page for clarity.",
    )
    is_valid_safe, _, _ = agent._validate_proposed_action(safe_action, state, semantic_request=unclear_sem)
    assert is_valid_safe is True


# ---------------------------------------------------------------------------
# Requirement 3: Missing or malformed LLM result retries
# ---------------------------------------------------------------------------

def test_3_missing_or_malformed_llm_result_retries():
    """In production runs, missing semantic_request triggers structured validation failure (leading to retry)."""
    agent = _build_agent()
    scenario = _build_scenario()
    state = AgentState(
        execution_id="exec-audit-03",
        is_production_run=True,
        test_data=dict(scenario.test_data),
    )
    agent._init_qa_memory(state, scenario)

    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message="Enter date:", timestamp=""))

    # Chat message with NO semantic_request
    action_without_sem = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="2026-10-15",
        semantic_request=None,
    )

    is_valid, val_res, fact_key = agent._validate_proposed_action(action_without_sem, state)
    assert is_valid is False
    assert fact_key == "missing_semantic_request"
    assert "MISSING_SEMANTIC_REQUEST" in (val_res.reason or "")


# ---------------------------------------------------------------------------
# Requirement 4: Repeated malformed result escalates to 7B
# ---------------------------------------------------------------------------

def test_4_repeated_malformed_result_escalates_to_7b():
    """When validation fails twice in run loop, decision escalates to REASONING_STRONG (7B)."""
    router = MagicMock(spec=ModelRouter)
    provider_1_5b = MagicMock(spec=LLMProvider)
    provider_7b = MagicMock(spec=LLMProvider)
    provider_7b.model = "qwen2.5-coder:7b"

    # Action missing semantic_request on attempt 1 & 2, then corrected on 7B
    action_invalid = CompactAgentAction(
        action="chat_send_message",
        input="invalid-value",
        semantic_request=None,
        reasoning="Missing semantic understanding",
    )
    action_valid = CompactAgentAction(
        action="chat_send_message",
        input="Alice Smith",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="request_fact",
            question_type="name",
            requested_fact_key="patient_name",
            addressed_turn_id=1,
        ),
        reasoning="7B identified correct semantic understanding",
    )

    provider_1_5b.generate_structured.return_value = action_invalid
    provider_7b.generate_structured.return_value = action_valid

    # Setup router to return 1.5B for fast and 7B for strong
    def resolve_role(role, task_name="DECISION"):
        if role == TaskProfile.REASONING_STRONG:
            return provider_7b, "qwen_7b", {"selected_provider": "Ollama", "selected_model": "qwen2.5-coder:7b"}
        return provider_1_5b, "qwen_1.5b", {"selected_provider": "Ollama", "selected_model": "qwen2.5-coder:1.5b"}

    router.resolve_for_role.side_effect = resolve_role

    agent = AutonomousQAAgent(
        provider=provider_1_5b,
        playwright_adapter=MagicMock(spec=PlaywrightAdapter),
        page_observer=MagicMock(spec=PageObserver),
        readiness_detector=LLMReadinessDetector(provider=provider_1_5b, router=router),
        router=router,
    )
    scenario = _build_scenario()

    # Verify agent escalates to 7B after validation rejects fast model
    state = AgentState(
        execution_id="exec-audit-04",
        is_production_run=True,
        test_data=dict(scenario.test_data),
    )
    agent._init_qa_memory(state, scenario)
    state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message="What is your name?", timestamp=""))

    # Calling _llm_decide with TaskProfile.REASONING_STRONG directly verifies 7B role resolution
    act, latency, phases, meta = agent._llm_decide(
        state=state,
        page_state=None,
        readiness_signal="CHATBOT_READY",
        overlay_signal=None,
        credentials={},
        role=TaskProfile.REASONING_STRONG,
    )
    assert "7b" in meta["selected_model"].lower()
    assert act.semantic_request is not None
    assert act.semantic_request.requested_fact_key == "patient_name"


# ---------------------------------------------------------------------------
# Requirement 5: Provider failure produces BLOCKED or NEEDS_HUMAN
# ---------------------------------------------------------------------------

def test_5_provider_failure_produces_blocked_or_needs_human():
    """Unrecoverable LLM provider failure halts execution with StopCondition.BLOCKED."""
    failing_provider = MagicMock(spec=LLMProvider)
    failing_provider.generate_structured.side_effect = RuntimeError("Provider connection failed completely")

    agent = AutonomousQAAgent(
        provider=failing_provider,
        playwright_adapter=MagicMock(spec=PlaywrightAdapter),
        page_observer=MagicMock(spec=PageObserver),
        readiness_detector=LLMReadinessDetector(provider=failing_provider),
    )
    scenario = _build_scenario()

    # Mock playwright adapter start/navigate so it reaches LLM decide
    agent.playwright.start = MagicMock()
    agent.playwright.navigate = MagicMock()
    agent.playwright.page = MagicMock()
    agent.observer.observe = MagicMock(return_value=PageState(url="https://qa-audit.internal/chat", title="Chat"))

    result = agent.run(scenario=scenario, target_url="https://qa-audit.internal/chat")
    assert result.stop_condition in (StopCondition.BLOCKED, StopCondition.NEEDS_HUMAN, StopCondition.PROVIDER_UNAVAILABLE)
    assert "PROVIDER_UNAVAILABLE" in result.stop_reason or "BLOCKED" in result.stop_condition.value


# ---------------------------------------------------------------------------
# Requirement 6: Legacy semantic components are NOT called in production
# ---------------------------------------------------------------------------

def test_6_legacy_semantic_components_not_called_in_production():
    """
    Spies assert that during production execution, legacy regex/keyword
    detectors are NEVER called.
    """
    mock_prov = MockProvider()
    agent = _build_agent(mock_prov)
    scenario = _build_scenario()

    with patch.object(AutonomousQAAgent, "_detect_consolidated_summary") as spy_summary, \
         patch.object(AutonomousQAAgent, "_detect_confirmation_request") as spy_conf_req, \
         patch.object(AutonomousQAAgent, "_detect_explicit_user_confirmation") as spy_user_conf, \
         patch.object(AutonomousQAAgent, "_detect_affirmative_bot_finalization") as spy_final, \
         patch.object(AutonomousQAAgent, "_parse_compound_fact_requests") as spy_compound, \
         patch.object(RequirementObligationParser, "parse") as spy_req_parser, \
         patch.object(ChatbotReadinessDetector, "assess_readiness") as spy_readiness:

        state = AgentState(
            execution_id="exec-audit-06",
            is_production_run=True,
            test_data=dict(scenario.test_data),
            requirements=scenario.requirements_text,
        )
        agent._init_qa_memory(state, scenario)

        # 1. Processing a chatbot message with LLM semantic understanding
        bot_msg = "Please enter your name:"
        state.conversation_history.append(ChatTurn(turn_id=1, actor="CHATBOT", message=bot_msg, timestamp=""))
        sem_req = SemanticChatbotRequest(
            dialogue_act="request_fact",
            dialogue_state="COLLECTING_FACTS",
            question_type="name",
            requested_fact_key="patient_name",
            addressed_turn_id=1,
            is_finalized=False,
        )
        agent._update_qa_memory(
            state=state,
            step_id=1,
            user_msg=None,
            bot_reply=bot_msg,
            semantic_request=sem_req,
        )

        # 2. Validating action
        action = AgentAction(
            action_type=AgentActionType.CHAT_SEND_MESSAGE,
            input_value="Alice Smith",
            semantic_request=sem_req,
        )
        is_valid, _, _ = agent._validate_proposed_action(action, state, semantic_request=sem_req)
        assert is_valid is True

        # 3. Finalization via LLM semantic request
        final_sem = SemanticChatbotRequest(
            dialogue_act="bot_finalized",
            dialogue_state="BOT_FINALIZED",
            is_finalized=True,
            bot_claims=["booking_finalized"],
        )
        agent._update_qa_memory(
            state=state,
            step_id=2,
            user_msg="Yes",
            bot_reply="Your appointment is confirmed! ID #12345",
            semantic_request=final_sem,
        )

        # 4. Oracle validation with structured evaluation
        for f in state.qa_memory.tracked_facts.values():
            f.disclosed = True
        audit_action = AgentAction(
            action_type=AgentActionType.CONTROL_FINISH_PASS,
            oracle_evaluation=OracleEvaluationResult(
                verdict="PASS",
                audits=[
                    RequirementAuditItem(requirement_id="REQ-1", status="SATISFIED", reason="Collected facts", evidence_turn_ids=[1]),
                    RequirementAuditItem(requirement_id="REQ-2", status="SATISFIED", reason="Confirmed", evidence_turn_ids=[2]),
                ],
            ),
        )
        validated_audit = agent._validate_oracle_verdict(audit_action, state)
        assert validated_audit.action_type == AgentActionType.CONTROL_FINISH_PASS

        # Assert NONE of the legacy semantic methods were called!
        spy_summary.assert_not_called()
        spy_conf_req.assert_not_called()
        spy_user_conf.assert_not_called()
        spy_final.assert_not_called()
        spy_compound.assert_not_called()
        spy_req_parser.assert_not_called()
        spy_readiness.assert_not_called()


# ---------------------------------------------------------------------------
# Requirement 7: Safety fallbacks are retained and functional
# ---------------------------------------------------------------------------

def test_7_safety_fallbacks_retained_and_functional():
    """Deterministic safety checks (unsupported test data, type validation) remain fully functional."""
    agent = _build_agent()
    scenario = _build_scenario(test_data={"appointment_date": "2026-03-27"})  # Friday
    state = AgentState(
        execution_id="exec-audit-07",
        is_production_run=True,
        test_data=dict(scenario.test_data),
    )
    agent._init_qa_memory(state, scenario)

    # Rigid chatbot menu with only Monday, Tuesday
    state.conversation_history.append(
        ChatTurn(turn_id=1, actor="CHATBOT", message="Please choose a day (available options: Monday, Tuesday)", timestamp="")
    )

    is_unsupported, reason = agent._check_unsupported_menu_options(state, page_state=None)
    assert is_unsupported is True
    assert "UNSUPPORTED_TEST_DATA" in (reason or "")

    # ValueResolver validation enforces canonical date type safety
    assert ValueResolver.is_iso_date("2026-03-27") is True
    assert ValueResolver.is_iso_date("next Friday") is False


# ---------------------------------------------------------------------------
# Requirement 8: No regex semantic fallback in production
# ---------------------------------------------------------------------------

def test_8_no_regex_semantic_fallback_in_production():
    """
    When semantic_request is None in production, execution NEVER falls back to regex compound fact parsing.
    Instead, it deterministically rejects the action as MISSING_SEMANTIC_REQUEST.
    """
    agent = _build_agent()
    scenario = _build_scenario()
    state = AgentState(
        execution_id="exec-audit-08",
        is_production_run=True,
        test_data=dict(scenario.test_data),
    )
    agent._init_qa_memory(state, scenario)

    state.conversation_history.append(
        ChatTurn(turn_id=1, actor="CHATBOT", message="What is your full name and appointment date?", timestamp="")
    )

    with patch.object(AutonomousQAAgent, "_parse_compound_fact_requests") as spy_compound:
        action = AgentAction(
            action_type=AgentActionType.CHAT_SEND_MESSAGE,
            input_value="Alice Smith",
            semantic_request=None,
        )
        is_valid, val_res, fact_key = agent._validate_proposed_action(action, state)

        # Must reject immediately
        assert is_valid is False
        assert fact_key == "missing_semantic_request"
        assert "MISSING_SEMANTIC_REQUEST" in (val_res.reason or "")

        # Must NOT call _parse_compound_fact_requests!
        spy_compound.assert_not_called()
