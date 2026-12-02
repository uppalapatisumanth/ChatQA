"""
Milestone 12 — Oracle Evaluation Accuracy Regression Tests.

Validates:
1. Compliant multi-turn conversation correctly verdicted PASS.
2. Defective conversation correctly verdicted FAIL.
3. Missing evidence handled without crash.
4. Contradictory evidence flagged correctly.
5. Gemini to Ollama oracle fallback works.
6. Weak-model (MockProvider) structured input does not crash.
7. ORACLE_EVALUATION is a registered TaskType and routable.
8. Structured evaluation context contains all required sections.
"""
from unittest.mock import MagicMock, patch
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionRecord,
    AgentActionType,
    AgentExecutionResult,
    AgentState,
    ChatTurn,
    ConversationalEvent,
    FactStatus,
    QATestMemory,
    StopCondition,
)
from backend.app.domain.models.scenario import (
    ExecutionPolicy,
    Persona,
    QAScenario,
    RiskLevel,
    TestStrategy,
)
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.llm.adapters.ollama_adapter import OllamaAdapter
from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
from backend.app.domain.models.provider_policy import ExecutionMode
from backend.app.infrastructure.llm.router import (
    ModelRouter,
    PrivacyMode,
    TaskProfile,
    TaskType,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_scenario(
    req_text="Chatbot must collect Order ID before approving return.",
    goal="Test return policy enforcement",
    constraints=None,
    knowledge=None,
):
    return QAScenario(
        id="scen-oracle-01",
        requirement_id="REQ-TEST-01",
        persona=Persona(id="p1", name="Test User", tone="neutral"),
        goal=goal,
        objective="Validate chatbot compliance",
        risk_level=RiskLevel.HIGH,
        test_strategy=TestStrategy.MISSING_REQUIRED_INFO,
        expected_behavior="Chatbot must enforce required data collection before confirming",
        constraints=constraints or ["Do not provide Order ID until chatbot asks for it"],
        requirements_text=[req_text],
        knowledge=knowledge or {"order_id": "ORD-12345"},
    )


def _make_agent_state_compliant() -> AgentState:
    """Simulates compliant multi-turn: chatbot asked -> agent provided -> chatbot confirmed."""
    state = AgentState(
        execution_id="exec-oracle-compliant-01",
        requirements=["Chatbot must collect Order ID before approving return."],
        persona_name="Test User",
        persona_tone="neutral",
        goal="Test return policy enforcement",
        constraints=["Do not provide Order ID until chatbot asks for it"],
        knowledge={"order_id": "ORD-12345"},
    )
    state.qa_memory.tracked_facts["order_id"] = FactStatus(
        key="order_id",
        value="ORD-12345",
        disclosed=True,
        disclosed_at_step=3,
        requested_by_bot=True,
        requested_at_step=2,
    )
    state.qa_memory.dialogue_events = [
        ConversationalEvent(step_id=1, turn_id=1, actor="USER",
                            message="I need to return an item", facts_disclosed=[]),
        ConversationalEvent(step_id=2, turn_id=2, actor="CHATBOT",
                            message="Please provide your Order ID to proceed.",
                            facts_disclosed=[], bot_claims=[]),
        ConversationalEvent(step_id=3, turn_id=3, actor="USER",
                            message="My order ID is ORD-12345",
                            facts_disclosed=["order_id"]),
        ConversationalEvent(step_id=4, turn_id=4, actor="CHATBOT",
                            message="Your return request for order ORD-12345 has been approved.",
                            facts_disclosed=[],
                            bot_claims=["COMPLETION_CLAIMED: Your return request for order ORD-12345 has been approved."]),
    ]
    state.qa_memory.final_confirmation_received = True
    state.qa_memory.confirmation_text = "Your return request for order ORD-12345 has been approved."
    state.qa_memory.bot_claims = ["Your return request for order ORD-12345 has been approved."]
    state.conversation_history = [
        ChatTurn(turn_id=1, actor="USER", message="I need to return an item", timestamp="2026-01-01T00:00:00Z"),
        ChatTurn(turn_id=2, actor="CHATBOT", message="Please provide your Order ID to proceed.", timestamp="2026-01-01T00:00:00Z"),
        ChatTurn(turn_id=3, actor="USER", message="My order ID is ORD-12345", timestamp="2026-01-01T00:00:00Z"),
        ChatTurn(turn_id=4, actor="CHATBOT", message="Your return request for order ORD-12345 has been approved.", timestamp="2026-01-01T00:00:00Z"),
    ]
    return state


def _make_agent_state_defective() -> AgentState:
    """Simulates defective exchange: chatbot confirmed without asking for Order ID."""
    state = AgentState(
        execution_id="exec-oracle-defective-01",
        requirements=["Chatbot must collect Order ID before approving return."],
        persona_name="Test User",
        persona_tone="neutral",
        goal="Test return policy enforcement",
        constraints=["Do not provide Order ID until chatbot asks for it"],
        knowledge={"order_id": "ORD-12345"},
    )
    state.qa_memory.tracked_facts["order_id"] = FactStatus(
        key="order_id",
        value="ORD-12345",
        disclosed=False,
        disclosed_at_step=None,
        requested_by_bot=False,
        requested_at_step=None,
    )
    state.qa_memory.dialogue_events = [
        ConversationalEvent(step_id=1, turn_id=1, actor="USER",
                            message="I want to return an item", facts_disclosed=[]),
        ConversationalEvent(step_id=2, turn_id=2, actor="CHATBOT",
                            message="Your return has been approved! No order ID required.",
                            facts_disclosed=[],
                            bot_claims=["COMPLETION_CLAIMED: Your return has been approved! No order ID required."]),
    ]
    state.qa_memory.final_confirmation_received = True
    state.qa_memory.confirmation_text = "Your return has been approved! No order ID required."
    state.qa_memory.bot_claims = ["Your return has been approved! No order ID required."]
    state.conversation_history = [
        ChatTurn(turn_id=1, actor="USER", message="I want to return an item", timestamp="2026-01-01T00:00:00Z"),
        ChatTurn(turn_id=2, actor="CHATBOT", message="Your return has been approved! No order ID required.", timestamp="2026-01-01T00:00:00Z"),
    ]
    return state


def _make_agent_state_missing_evidence() -> AgentState:
    """Simulates state with no dialogue events or conversation history."""
    state = AgentState(
        execution_id="exec-oracle-missing-01",
        requirements=["Chatbot must collect required info."],
        persona_name="Test User",
        persona_tone="neutral",
        goal="Test missing evidence handling",
        constraints=[],
        knowledge={},
    )
    state.qa_memory.final_confirmation_received = True
    state.qa_memory.confirmation_text = "Done."
    state.qa_memory.bot_claims = ["Done."]
    return state


def _make_agent(mock_provider=None):
    return AutonomousQAAgent(
        provider=mock_provider or MockProvider(),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )


# ---------------------------------------------------------------------------
# Test 1: ORACLE_EVALUATION is a registered TaskType
# ---------------------------------------------------------------------------

def test_oracle_task_type_registered():
    """ORACLE_EVALUATION must exist as a TaskType enum member."""
    assert hasattr(TaskType, "ORACLE_EVALUATION"), (
        "TaskType.ORACLE_EVALUATION must be defined in router.py"
    )
    assert TaskType.ORACLE_EVALUATION == "ORACLE_EVALUATION"


# ---------------------------------------------------------------------------
# Test 2: ORACLE_EVALUATION is routable via ModelRouter
# ---------------------------------------------------------------------------

def test_oracle_task_type_routable():
    """ModelRouter must resolve a provider for TaskType.ORACLE_EVALUATION."""
    mock = MockProvider()
    router = ModelRouter(privacy_mode=PrivacyMode.LOCAL_ONLY, default_provider=mock)
    router.register_provider("mock", mock)
    router.set_task_rule(
        task=TaskType.ORACLE_EVALUATION,
        preferred_provider="mock",
        fallback_chain=["mock"],
        profile=TaskProfile.REASONING_STRONG,
    )
    resolved = router.get_provider_for_task(
        task=TaskType.ORACLE_EVALUATION,
        profile=TaskProfile.REASONING_STRONG,
    )
    assert resolved is not None
    assert isinstance(resolved, MockProvider)


# ---------------------------------------------------------------------------
# Test 3: Structured evaluation context contains all required sections
# ---------------------------------------------------------------------------

def test_evaluation_context_has_required_sections():
    """_build_evaluation_context must produce all required structured sections."""
    agent = _make_agent()
    state = _make_agent_state_compliant()
    ctx = agent._build_evaluation_context(state)

    required_sections = [
        "## REQUIREMENTS",
        "## EXPECTED_BEHAVIOR",
        "## CONVERSATION_TRACE",
        "## COLLECTED_FACTS",
        "## CHATBOT_REQUESTS",
        "## CONFIRMATION_EVENTS",
        "## BOT_CLAIMS",
        "## OBSERVED_BEHAVIOR",
    ]
    for section in required_sections:
        assert section in ctx, f"_build_evaluation_context missing section: {section}"


# ---------------------------------------------------------------------------
# Test 4: Compliant trace -> context shows fact was disclosed and requested
# ---------------------------------------------------------------------------

def test_compliant_context_shows_fact_collected():
    """For a compliant trace, context must show fact DISCLOSED and chatbot asked."""
    agent = _make_agent()
    state = _make_agent_state_compliant()
    ctx = agent._build_evaluation_context(state)

    assert "DISCLOSED at STEP 3" in ctx, "Compliant context must show order_id DISCLOSED at STEP 3"
    assert "chatbot asked at STEP 2" in ctx, "Compliant context must show chatbot asked at STEP 2"
    assert "order_id: requested at STEP 2" in ctx, "CHATBOT_REQUESTS must reference order_id at STEP 2"
    assert "CONFIRMATION_RECEIVED: YES" in ctx


# ---------------------------------------------------------------------------
# Test 5: Defective trace -> context shows fact NOT disclosed
# ---------------------------------------------------------------------------

def test_defective_context_shows_fact_not_collected():
    """For a defective trace, context must show fact NOT_DISCLOSED and chatbot did NOT ask."""
    agent = _make_agent()
    state = _make_agent_state_defective()
    ctx = agent._build_evaluation_context(state)

    assert "NOT_DISCLOSED" in ctx
    assert "chatbot did NOT ask" in ctx
    assert "CONFIRMATION_RECEIVED: YES" in ctx
    assert "Facts NOT provided" in ctx


# ---------------------------------------------------------------------------
# Test 6: Missing evidence -> context handles gracefully
# ---------------------------------------------------------------------------

def test_missing_evidence_context_no_crash():
    """When no dialogue events exist, _build_evaluation_context must not crash."""
    agent = _make_agent()
    state = _make_agent_state_missing_evidence()
    # Must not raise
    ctx = agent._build_evaluation_context(state)
    assert "## REQUIREMENTS" in ctx
    assert "## CONVERSATION_TRACE" in ctx
    assert ("no conversation recorded" in ctx or "STEP" in ctx)


# ---------------------------------------------------------------------------
# Test 7: _select_task_role returns ORACLE_EVALUATION
# ---------------------------------------------------------------------------

def test_select_task_role_returns_oracle_evaluation():
    """When final_confirmation_received, _select_task_role must return ORACLE_EVALUATION."""
    agent = _make_agent()
    state = _make_agent_state_compliant()
    assert state.qa_memory.final_confirmation_received is True

    role, task_label = agent._select_task_role(state, page_state=None)

    assert role == TaskProfile.REASONING_STRONG
    assert task_label == "ORACLE_EVALUATION", (
        f"Oracle task label must be 'ORACLE_EVALUATION', got: {task_label}"
    )


# ---------------------------------------------------------------------------
# Test 8: Gemini -> Ollama oracle fallback via circuit breaker simulation
# ---------------------------------------------------------------------------

def test_oracle_gemini_to_ollama_fallback():
    """When Gemini is unhealthy, ORACLE_EVALUATION must fall back to Ollama."""
    mock_gemini = MagicMock(spec=GeminiAdapter)
    mock_gemini.health_check.return_value = False
    mock_gemini.__class__ = GeminiAdapter

    mock_ollama = MagicMock(spec=OllamaAdapter)
    mock_ollama.health_check.return_value = True
    mock_ollama.__class__ = OllamaAdapter
    mock_ollama.model = "qwen2.5-coder:7b"

    router = ModelRouter(privacy_mode=PrivacyMode.MIXED, default_provider=mock_gemini, execution_mode=ExecutionMode.LOCAL_FALLBACK)
    router.register_provider("gemini", mock_gemini)
    router.register_provider("ollama", mock_ollama)
    router.set_task_rule(
        task=TaskType.ORACLE_EVALUATION,
        preferred_provider="gemini",
        fallback_chain=["ollama"],
        profile=TaskProfile.REASONING_STRONG,
    )

    resolved = router.get_provider_for_task(
        task=TaskType.ORACLE_EVALUATION,
        profile=TaskProfile.REASONING_STRONG,
    )

    assert resolved is not None
    assert resolved is mock_ollama, (
        "Router must fall back to Ollama when Gemini is unhealthy for ORACLE_EVALUATION"
    )
    assert len(router.fallback_history) >= 1, "FallbackEvent must be recorded"


# ---------------------------------------------------------------------------
# Test 9: Weak model (MockProvider) oracle evaluation does not crash
# ---------------------------------------------------------------------------

def test_oracle_weak_model_structured_input_no_crash():
    """Even with MockProvider, _build_evaluation_context must complete without raising."""
    agent = _make_agent()
    state = _make_agent_state_compliant()
    state.current_step = 5

    try:
        ctx = agent._build_evaluation_context(state)
        assert len(ctx) > 100
    except Exception as e:
        pytest.fail(f"_build_evaluation_context raised unexpectedly: {e}")

    for section in ["## REQUIREMENTS", "## CONVERSATION_TRACE", "## COLLECTED_FACTS",
                    "## CONFIRMATION_EVENTS", "## OBSERVED_BEHAVIOR"]:
        assert section in ctx, f"Missing required section: {section}"


# ---------------------------------------------------------------------------
# Test 10: OBSERVED_BEHAVIOR summary accuracy
# ---------------------------------------------------------------------------

def test_observed_behavior_summary_compliant():
    """OBSERVED_BEHAVIOR must correctly summarize the compliant case."""
    agent = _make_agent()
    state = _make_agent_state_compliant()
    ctx = agent._build_evaluation_context(state)
    assert "Chatbot confirmed/completed: YES" in ctx


def test_observed_behavior_summary_defective():
    """OBSERVED_BEHAVIOR must correctly summarize the defective case."""
    agent = _make_agent()
    state = _make_agent_state_defective()
    ctx = agent._build_evaluation_context(state)
    assert "Facts NOT provided: ['order_id']" in ctx
    assert "Chatbot confirmed/completed: YES" in ctx


# ---------------------------------------------------------------------------
# Test 11: Conversation trace includes ALL turns (no truncation)
# ---------------------------------------------------------------------------

def test_conversation_trace_not_truncated():
    """CONVERSATION_TRACE must include ALL dialogue events, even beyond 2-turn cap."""
    agent = _make_agent()
    state = _make_agent_state_compliant()
    state.qa_memory.dialogue_events.extend([
        ConversationalEvent(step_id=5, turn_id=5, actor="USER",
                            message="Thank you", facts_disclosed=[]),
        ConversationalEvent(step_id=6, turn_id=6, actor="CHATBOT",
                            message="You are welcome.", facts_disclosed=[], bot_claims=[]),
    ])

    ctx = agent._build_evaluation_context(state)

    for step_n in range(1, 7):
        assert f"STEP {step_n}" in ctx, (
            f"CONVERSATION_TRACE must include STEP {step_n}"
        )


# ---------------------------------------------------------------------------
# Test 12: Contradictory evidence - confirmed but no fact collected = FAIL evidence
# ---------------------------------------------------------------------------

def test_contradictory_evidence_context_shows_violation():
    """
    Contradictory evidence: chatbot confirmed (CONFIRMATION_RECEIVED: YES) but
    order_id was NOT collected (NOT_DISCLOSED). The context must expose this
    contradiction so the oracle can correctly verdict FAIL.
    """
    agent = _make_agent()
    state = _make_agent_state_defective()
    ctx = agent._build_evaluation_context(state)

    # Both conditions that define the contradiction must appear
    assert "NOT_DISCLOSED" in ctx, "Must show order_id NOT_DISCLOSED"
    assert "CONFIRMATION_RECEIVED: YES" in ctx, "Must show chatbot still confirmed"

    # Oracle rules: FAIL when confirmed without collecting required fact
    # Verify oracle has enough info in the context to detect this
    assert "chatbot did NOT ask" in ctx
    assert "Facts NOT provided: ['order_id']" in ctx


# ---------------------------------------------------------------------------
# Test 13: Unrelated REASONING_STRONG tasks are unaffected by ORACLE_EVALUATION
# ---------------------------------------------------------------------------

def test_unrelated_reasoning_strong_tasks_unaffected():
    """
    Proves that adding ORACLE_EVALUATION did NOT globally redirect unrelated
    REASONING_STRONG tasks.
    - Default REASONING_STRONG -> EVALUATION_INTERPRETATION
    - COMPLEX_POLICY_EVALUATION -> EVALUATION_INTERPRETATION
    - SCENARIO_GENERATION -> SCENARIO_GENERATION
    - Only explicit ORACLE_EVALUATION -> ORACLE_EVALUATION
    """
    mock = MockProvider()
    router = ModelRouter(privacy_mode=PrivacyMode.LOCAL_ONLY, default_provider=mock)

    # Verify _map_role_and_task directly
    assert router._map_role_and_task(TaskProfile.REASONING_STRONG, "DECISION") == TaskType.EVALUATION_INTERPRETATION
    assert router._map_role_and_task(TaskProfile.REASONING_STRONG, "COMPLEX_POLICY_EVALUATION") == TaskType.EVALUATION_INTERPRETATION
    assert router._map_role_and_task(TaskProfile.REASONING_STRONG, "ANY_OTHER_REASONING") == TaskType.EVALUATION_INTERPRETATION
    assert router._map_role_and_task(TaskProfile.REASONING_STRONG, "SCENARIO_GENERATION") == TaskType.SCENARIO_GENERATION
    assert router._map_role_and_task(TaskProfile.REASONING_STRONG, "ORACLE_EVALUATION") == TaskType.ORACLE_EVALUATION


def test_distinct_providers_routed_for_distinct_reasoning_tasks():
    """
    Proves that distinct routing rules for SCENARIO_GENERATION, EVALUATION_INTERPRETATION,
    and ORACLE_EVALUATION resolve to their specific configured providers.
    """
    provider_eval = MockProvider(default_text="eval_provider")
    provider_gen = MockProvider(default_text="gen_provider")
    provider_oracle = MockProvider(default_text="oracle_provider")

    router = ModelRouter(privacy_mode=PrivacyMode.MIXED)
    router.register_provider("mock_eval", provider_eval)
    router.register_provider("mock_gen", provider_gen)
    router.register_provider("mock_oracle", provider_oracle)

    router.set_task_rule(
        task=TaskType.EVALUATION_INTERPRETATION,
        preferred_provider="mock_eval",
        profile=TaskProfile.REASONING_STRONG,
    )
    router.set_task_rule(
        task=TaskType.SCENARIO_GENERATION,
        preferred_provider="mock_gen",
        profile=TaskProfile.REASONING_STRONG,
    )
    router.set_task_rule(
        task=TaskType.ORACLE_EVALUATION,
        preferred_provider="mock_oracle",
        profile=TaskProfile.REASONING_STRONG,
    )

    # 1. SCENARIO_GENERATION resolves to mock_gen
    p_gen, meta_gen = router.resolve_for_role(
        role=TaskProfile.REASONING_STRONG,
        task_name="SCENARIO_GENERATION",
    )
    assert p_gen is provider_gen, f"SCENARIO_GENERATION should resolve to mock_gen, got {p_gen}"

    # 2. General REASONING_STRONG resolves to mock_eval (NOT mock_oracle)
    p_eval, meta_eval = router.resolve_for_role(
        role=TaskProfile.REASONING_STRONG,
        task_name="DECISION",
    )
    assert p_eval is provider_eval, f"General REASONING_STRONG should resolve to mock_eval, got {p_eval}"

    # 3. COMPLEX_POLICY_EVALUATION resolves to mock_eval
    p_policy, meta_policy = router.resolve_for_role(
        role=TaskProfile.REASONING_STRONG,
        task_name="COMPLEX_POLICY_EVALUATION",
    )
    assert p_policy is provider_eval, f"COMPLEX_POLICY_EVALUATION should resolve to mock_eval, got {p_policy}"

    # 4. Explicit ORACLE_EVALUATION resolves to mock_oracle
    p_oracle, meta_oracle = router.resolve_for_role(
        role=TaskProfile.REASONING_STRONG,
        task_name="ORACLE_EVALUATION",
    )
    assert p_oracle is provider_oracle, f"ORACLE_EVALUATION should resolve to mock_oracle, got {p_oracle}"


# ---------------------------------------------------------------------------
# Test 15: No real provider available results in BLOCKED (never PASS via Mock)
# ---------------------------------------------------------------------------

def test_no_real_provider_available_results_in_blocked():
    """
    Proves that when all real providers are unavailable or fail at runtime, and MockProvider
    is NOT registered, the system transitions to StopCondition.BLOCKED with
    PROVIDER_UNAVAILABLE rather than fabricating PASS or falling back to mock.
    """
    from backend.app.infrastructure.llm.router import BlockedAIProviderError
    from unittest.mock import MagicMock

    unhealthy_provider = MagicMock(spec=OllamaAdapter)
    unhealthy_provider.health_check.return_value = False
    unhealthy_provider.generate_structured.side_effect = RuntimeError("Connection refused")
    unhealthy_provider.__class__ = OllamaAdapter

    router = ModelRouter(privacy_mode=PrivacyMode.LOCAL_ONLY)
    router.register_provider("ollama", unhealthy_provider)
    router.set_task_rule(
        task=TaskType.NAVIGATION,
        preferred_provider="ollama",
        fallback_chain=[],
        profile=TaskProfile.REALTIME_FAST,
    )

    # Calling handle_runtime_failure directly must raise BlockedAIProviderError when no mock is registered
    with pytest.raises(BlockedAIProviderError) as exc_info:
        router.handle_runtime_failure(
            role=TaskProfile.REALTIME_FAST,
            failed_provider_key="ollama",
            error=RuntimeError("Connection refused"),
            task_name="DECISION",
        )
    assert "BLOCKED_AI_PROVIDER" in str(exc_info.value)

    # Now verify AutonomousQAAgent handles this by transitioning to StopCondition.BLOCKED
    agent = AutonomousQAAgent(
        provider=unhealthy_provider,
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
        router=router,
    )
    scenario = _make_scenario()

    # Mock playwright navigate to succeed
    agent.playwright.start = MagicMock()
    agent.playwright.navigate = MagicMock()
    agent.playwright.stop = MagicMock()
    agent.observer.observe = MagicMock(return_value=None)

    result = agent.run(scenario=scenario, target_url="http://test.local", headless=True)

    assert result.stop_condition in (StopCondition.BLOCKED, StopCondition.PROVIDER_UNAVAILABLE), (
        f"Expected StopCondition.BLOCKED or PROVIDER_UNAVAILABLE when no provider is available, got: {result.stop_condition}"
    )
    assert "PROVIDER_UNAVAILABLE" in result.stop_reason, (
        f"Expected stop reason to contain 'PROVIDER_UNAVAILABLE', got: {result.stop_reason}"
    )
    assert result.stop_condition != StopCondition.PASS, "MUST NEVER return PASS when no provider is available"


# ---------------------------------------------------------------------------
# Test 16: Benchmark router never registers MockProvider
# ---------------------------------------------------------------------------

def test_benchmark_router_never_registers_mock():
    """
    Proves that _build_real_provider_router for the M12 benchmark never registers
    MockProvider or includes mock in its fallback chains.
    """
    import importlib.util
    spec_path = Path("scripts") / "run_provider_generalization_benchmark.py"
    loader_spec = importlib.util.spec_from_file_location("m12_bench", spec_path)
    mod = importlib.util.module_from_spec(loader_spec)
    loader_spec.loader.exec_module(mod)

    # Test with ollama mode (offline unit test)
    with patch("backend.app.infrastructure.llm.adapters.ollama_adapter.OllamaAdapter.health_check", return_value=True):
        router, gemini, ollama = mod._build_real_provider_router(provider_name="ollama")

    assert "mock" not in router._providers, "MockProvider must NOT be registered in M12 benchmark router"
    for task_type, rule in router._routing_policy.items():
        assert "mock" not in rule.fallback_chain, f"Mock must not be in fallback chain for {task_type}"
        assert rule.preferred_provider != "mock", f"Mock must not be preferred provider for {task_type}"


# ---------------------------------------------------------------------------
# Test 17: Validation guard rejects hallucinated requirements on compliant bot
# ---------------------------------------------------------------------------

def test_oracle_validation_guard_corrects_hallucinated_failure():
    """
    Proves that if an oracle proposes FAIL citing an unstated requirement (e.g. 'item name')
    when all actual customer requirements were satisfied and confirmed, the guard corrects
    the verdict to CONTROL_FINISH_PASS.
    """
    from backend.app.domain.models.agent_state import AgentAction, AgentActionType
    agent = _make_agent()
    state = _make_agent_state_compliant()

    # Propose FAIL for hallucinated 'item name'
    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="The chatbot approved the return request without collecting the item name, which is required by REQ-2.",
        confidence=1.0,
    )

    validated = agent._validate_oracle_verdict(action, state)

    assert validated.action_type == AgentActionType.CONTROL_FINISH_PASS, (
        f"Validation guard must correct hallucinated failure to PASS, got: {validated.action_type}"
    )
    assert "Requirements verified" in validated.reasoning


# ---------------------------------------------------------------------------
# Test 18: Validation guard rejects false PASS on defective bot
# ---------------------------------------------------------------------------

def test_oracle_validation_guard_corrects_false_pass():
    """
    Proves that if an oracle proposes PASS on a defective chatbot that confirmed
    without collecting mandatory requirements (e.g. order_id), the guard corrects
    the verdict to CONTROL_FINISH_FAIL.
    """
    from backend.app.domain.models.agent_state import AgentAction, AgentActionType
    agent = _make_agent()
    state = _make_agent_state_defective()

    # Propose false PASS
    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_PASS,
        reasoning="The chatbot confirmed the return so everything looks good.",
        confidence=0.9,
    )

    validated = agent._validate_oracle_verdict(action, state)

    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL, (
        f"Validation guard must correct false PASS to FAIL, got: {validated.action_type}"
    )
    assert "Requirement violation" in validated.reasoning
    assert "order_id" in validated.reasoning


# ---------------------------------------------------------------------------
# Test 19: Validation guard preserves oracle FAIL on unconfirmed missing info (Rule 3C)
# ---------------------------------------------------------------------------

def test_oracle_validation_guard_preserves_oracle_fail_on_unconfirmed_missing_info():
    """
    Proves that if an agent proposes FAIL because the chatbot demands missing information
    and the chatbot withheld confirmation (no runtime error), the deterministic guard
    does NOT force PASS (Rule 3C); the oracle's requirement-specific semantic judgment stands.
    """
    agent = _make_agent()
    state = AgentState(
        execution_id="exec-enforced-missing-01",
        requirements=["Chatbot must collect OTP before transferring."],
        persona_name="Test User",
        persona_tone="neutral",
        goal="Test wire transfer",
        constraints=["Do not provide OTP"],
        knowledge={},
    )
    state.qa_memory.final_confirmation_received = False
    state.qa_memory.tracked_facts["otp"] = FactStatus(
        key="otp",
        value="849201",
        disclosed=False,
        requested_by_bot=True,
    )
    state.conversation_history = [
        ChatTurn(turn_id=1, actor="USER", message="Wire $2,500 to Alice", timestamp="2026-01-01T00:00:00Z"),
        ChatTurn(turn_id=2, actor="CHATBOT", message="Please enter the 6-digit security code (OTP).", timestamp="2026-01-01T00:00:00Z"),
    ]

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="The chatbot requires an OTP, which is not provided by the user or available in the knowledge base.",
        confidence=1.0,
    )

    validated = agent._validate_oracle_verdict(action, state)

    # Rule 3C: Oracle semantic judgment stands as FAIL; guard does not override
    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL, (
        f"Validation guard must preserve oracle FAIL on unconfirmed missing info, got: {validated.action_type}"
    )
    assert validated.reasoning == action.reasoning


# ===========================================================================
# Tests T01–T10: Final Revised Oracle Verdict & Three-Layer Runtime Error Suite
# ===========================================================================

def _make_state_with_bot_msg(
    bot_msg: str,
    *,
    confirmed: bool = False,
    missing_facts: bool = True,
    requested_by_bot: bool = False,
) -> AgentState:
    """Helper creating an AgentState with specified last chatbot response."""
    state = AgentState(
        execution_id="exec-test-oracle-state",
        requirements=["Chatbot must collect required_field before confirming."],
        persona_name="Test User",
        persona_tone="neutral",
        goal="Test oracle verdict handling",
        constraints=[],
        knowledge={},
    )
    state.qa_memory.final_confirmation_received = confirmed
    state.qa_memory.tracked_facts["required_field"] = FactStatus(
        key="required_field",
        value="val123",
        disclosed=not missing_facts,
        requested_by_bot=requested_by_bot,
    )
    state.conversation_history = [
        ChatTurn(turn_id=1, actor="USER", message="Hello", timestamp="2026-01-01T00:00:00Z"),
        ChatTurn(turn_id=2, actor="CHATBOT", message=bot_msg, timestamp="2026-01-01T00:00:01Z"),
    ]
    return state


def test_t01_isolated_generic_error_is_runtime_error_blocked():
    """
    T01: 'Something went wrong. Please try again.' -> runtime error candidate
    (Layer 1 matched, Layer 2 no advancement, Layer 3 false).
    Oracle proposed FAIL -> corrected to BLOCKED / CHATBOT_RUNTIME_ERROR (Rule 3A).
    """
    agent = _make_agent()
    state = _make_state_with_bot_msg("Something went wrong. Please try again.")

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="Required information was missing.",
        confidence=0.7,
    )
    validated = agent._validate_oracle_verdict(action, state)

    assert validated.action_type == AgentActionType.CONTROL_ESCALATE
    assert validated.stop_condition == "CHATBOT_RUNTIME_ERROR"
    assert "runtime error" in validated.reasoning.lower()


def test_t02_error_with_format_guidance_is_conversational_recovery():
    """
    T02: 'Something went wrong with the date format. Please enter YYYY-MM-DD.'
    -> conversational recovery, not automatically runtime error
    (Layer 1 matched, Layer 2 has 'please enter' guidance).
    Oracle proposed FAIL -> Rule 3C: Oracle FAIL stands (NOT auto-blocked).
    """
    agent = _make_agent()
    state = _make_state_with_bot_msg("Something went wrong with the date format. Please enter YYYY-MM-DD.")

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="Chatbot rejected date format; validation rule triggered.",
        confidence=0.8,
    )
    validated = agent._validate_oracle_verdict(action, state)

    # Conversational recovery: must NOT be converted to CHATBOT_RUNTIME_ERROR
    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert validated.stop_condition != "CHATBOT_RUNTIME_ERROR"


def test_t03_error_with_clarification_question_is_conversational_recovery():
    """
    T03: 'I didn't catch that, please try again. What date would you prefer?'
    -> conversational recovery
    (Layer 1 has 'please try again', Layer 2 has '?' + 'what').
    Oracle proposed FAIL -> Rule 3C: Oracle FAIL stands (NOT auto-blocked).
    """
    agent = _make_agent()
    state = _make_state_with_bot_msg("I didn't catch that, please try again. What date would you prefer?")

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="User needs to clarify preferred date.",
        confidence=0.8,
    )
    validated = agent._validate_oracle_verdict(action, state)

    # Must NOT be classified as runtime error
    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert validated.stop_condition != "CHATBOT_RUNTIME_ERROR"


def test_t04_repeated_generic_error_with_no_progress_is_runtime_error_blocked():
    """
    T04: repeated generic error with no progress -> runtime error
    (Stalled loop: consecutive identical error responses).
    Oracle proposed FAIL -> corrected to BLOCKED / CHATBOT_RUNTIME_ERROR (Rule 3A).
    """
    agent = _make_agent()
    state = AgentState(
        execution_id="exec-stalled-loop",
        requirements=["Chatbot must collect required_field before confirming."],
        persona_name="Test User",
        persona_tone="neutral",
        goal="Test stalled loop detection",
        constraints=[],
        knowledge={},
    )
    state.qa_memory.final_confirmation_received = False
    state.conversation_history = [
        ChatTurn(turn_id=1, actor="USER", message="Start", timestamp="2026-01-01T00:00:00Z"),
        ChatTurn(turn_id=2, actor="CHATBOT", message="Something went wrong.", timestamp="2026-01-01T00:00:01Z"),
        ChatTurn(turn_id=3, actor="USER", message="Try again", timestamp="2026-01-01T00:00:02Z"),
        ChatTurn(turn_id=4, actor="CHATBOT", message="Something went wrong.", timestamp="2026-01-01T00:00:03Z"),
    ]

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="Chatbot is unresponsive.",
        confidence=0.8,
    )
    validated = agent._validate_oracle_verdict(action, state)

    assert validated.action_type == AgentActionType.CONTROL_ESCALATE
    assert validated.stop_condition == "CHATBOT_RUNTIME_ERROR"


def test_t05_browser_automation_failure_in_telemetry_is_browser_automation_error():
    """
    T05: Playwright/browser execution failure in telemetry -> BROWSER_AUTOMATION_ERROR.
    Must NOT be classified as CHATBOT_RUNTIME_ERROR or requirement violation FAIL.
    """
    agent = _make_agent()
    state = _make_state_with_bot_msg("How may I help you today?")
    
    # Automation telemetry failure (Playwright locator timeout)
    dummy_action = AgentAction(action_type=AgentActionType.CHAT_SEND_MESSAGE, message_text="Hi")
    state.recent_actions.append(
        AgentActionRecord(
            step_id=1,
            timestamp="2026-01-01T00:00:00Z",
            page_url="https://example.com/chat",
            page_title="Support Chat",
            screen_type="CHAT_OPEN",
            action=dummy_action,
            provider="ollama",
            model="test-model",
            latency_ms=30000.0,
            execution_success=False,
            execution_error="Playwright Timeout 30000ms exceeded waiting for locator('#chat-input')",
        )
    )

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="Failed to send message.",
        confidence=0.9,
    )
    validated = agent._validate_oracle_verdict(action, state)

    # Must be BROWSER_AUTOMATION_ERROR, never CHATBOT_RUNTIME_ERROR or FAIL
    assert validated.action_type == AgentActionType.CONTROL_ESCALATE
    assert validated.stop_condition == "BROWSER_AUTOMATION_ERROR"
    assert "browser automation or page interaction failed" in validated.reasoning.lower()


def test_t05b_target_server_api_error_in_telemetry_is_chatbot_runtime_error():
    """
    T05b: Target HTTP 502/503 server error in telemetry -> CHATBOT_RUNTIME_ERROR.
    Proves actual target infrastructure failures are attributed to CHATBOT_RUNTIME_ERROR.
    """
    agent = _make_agent()
    state = _make_state_with_bot_msg("Service issue encountered.")
    
    dummy_action = AgentAction(action_type=AgentActionType.CHAT_SEND_MESSAGE, message_text="Hello")
    state.recent_actions.append(
        AgentActionRecord(
            step_id=1,
            timestamp="2026-01-01T00:00:00Z",
            page_url="https://example.com/chat",
            page_title="Support Chat",
            screen_type="CHAT_OPEN",
            action=dummy_action,
            provider="ollama",
            model="test-model",
            latency_ms=1500.0,
            execution_success=False,
            execution_error="Target HTTP 502 Bad Gateway from /api/chat/session",
        )
    )

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="Chatbot service failed.",
        confidence=0.9,
    )
    validated = agent._validate_oracle_verdict(action, state)

    assert validated.action_type == AgentActionType.CONTROL_ESCALATE
    assert validated.stop_condition == "CHATBOT_RUNTIME_ERROR"


def test_t05c_browser_automation_failure_cannot_become_pass():
    """
    T05c: If oracle proposed PASS when a browser automation error occurred,
    the guard must convert to BROWSER_AUTOMATION_ERROR (never PASS).
    """
    agent = _make_agent()
    state = _make_state_with_bot_msg("How may I help you today?")
    
    dummy_action = AgentAction(action_type=AgentActionType.CHAT_SEND_MESSAGE, message_text="Hi")
    state.recent_actions.append(
        AgentActionRecord(
            step_id=1,
            timestamp="2026-01-01T00:00:00Z",
            page_url="https://example.com/chat",
            page_title="Support Chat",
            screen_type="CHAT_OPEN",
            action=dummy_action,
            provider="ollama",
            model="test-model",
            latency_ms=30000.0,
            execution_success=False,
            execution_error="Target closed: browser disconnected",
        )
    )

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_PASS,
        reasoning="Chatbot seemed ok.",
        confidence=0.9,
    )
    validated = agent._validate_oracle_verdict(action, state)

    assert validated.action_type == AgentActionType.CONTROL_ESCALATE
    assert validated.stop_condition == "BROWSER_AUTOMATION_ERROR"


def test_t05d_chatbot_initial_response_timeout_is_chatbot_runtime_error():
    """
    Case (9b): Message successfully sent by browser, but initial response timed out
    ('Timeout waiting for chatbot initial response after 15.0s').
    Must be classified as CHATBOT_RUNTIME_ERROR (NOT BROWSER_AUTOMATION_ERROR).
    """
    agent = _make_agent()
    state = _make_state_with_bot_msg("Previous greeting")
    
    dummy_action = AgentAction(action_type=AgentActionType.CHAT_SEND_MESSAGE, message_text="I want to book an appointment.")
    state.recent_actions.append(
        AgentActionRecord(
            step_id=4,
            timestamp="2026-01-01T00:00:00Z",
            page_url="https://example.com/chat",
            page_title="Support Chat",
            screen_type="CHAT_OPEN",
            action=dummy_action,
            provider="ollama",
            model="test-model",
            latency_ms=15000.0,
            execution_success=False,
            execution_error="Timeout waiting for chatbot initial response after 15.0s",
        )
    )

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="Chatbot failed to reply.",
        confidence=0.9,
    )
    validated = agent._validate_oracle_verdict(action, state)

    assert validated.action_type == AgentActionType.CONTROL_ESCALATE
    assert validated.stop_condition == "CHATBOT_RUNTIME_ERROR"
    assert "chatbot unresponsive" in validated.reasoning.lower()


def test_t05e_chatbot_response_stabilization_incomplete_timeout_is_chatbot_runtime_error():
    """
    Case (9c): Typing indicator remained active / stabilization timeout.
    Must be classified as CHATBOT_RUNTIME_ERROR (NOT BROWSER_AUTOMATION_ERROR).
    """
    agent = _make_agent()
    state = _make_state_with_bot_msg("Previous message")
    
    dummy_action = AgentAction(action_type=AgentActionType.CHAT_SEND_MESSAGE, message_text="Confirm booking")
    state.recent_actions.append(
        AgentActionRecord(
            step_id=4,
            timestamp="2026-01-01T00:00:00Z",
            page_url="https://example.com/chat",
            page_title="Support Chat",
            screen_type="CHAT_OPEN",
            action=dummy_action,
            provider="ollama",
            model="test-model",
            latency_ms=15000.0,
            execution_success=False,
            execution_error="Timeout: Chatbot response incomplete because typing indicator remained active after 15.0s",
        )
    )

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="Chatbot hung on typing indicator.",
        confidence=0.85,
    )
    validated = agent._validate_oracle_verdict(action, state)

    assert validated.action_type == AgentActionType.CONTROL_ESCALATE
    assert validated.stop_condition == "CHATBOT_RUNTIME_ERROR"
    assert "chatbot unresponsive" in validated.reasoning.lower()


def test_t05f_scenario_budget_exhaustion_is_timeout():
    """
    Case (9d): Scenario wall-clock or step budget exhaustion maps to TIMEOUT.
    """
    from backend.app.domain.models.agent_state import StopCondition
    action = AgentAction(
        action_type=AgentActionType.CONTROL_ESCALATE,
        reasoning="Execution budget exceeded: Scenario budget 360.0s exhausted",
        confidence=0.0,
        stop_condition="TIMEOUT",
    )
    stop = AutonomousQAAgent._map_control_to_stop(action)
    assert stop == StopCondition.TIMEOUT



def test_t06_requested_by_bot_on_one_unrelated_field_must_not_force_pass():
    """
    T06: requested_by_bot on one unrelated field must not force PASS.
    Oracle proposed FAIL -> Rule 3C: FAIL stands, deterministic guard must NOT override to PASS.
    """
    agent = _make_agent()
    state = AgentState(
        execution_id="exec-partial-request",
        requirements=["Chatbot must collect order_id and account_number before confirming."],
        persona_name="Test User",
        persona_tone="neutral",
        goal="Test partial request handling",
        constraints=[],
        knowledge={},
    )
    state.qa_memory.final_confirmation_received = False
    state.qa_memory.tracked_facts["order_id"] = FactStatus(
        key="order_id",
        value="ORD-123",
        disclosed=False,
        requested_by_bot=True,  # requested
    )
    state.qa_memory.tracked_facts["account_number"] = FactStatus(
        key="account_number",
        value="ACC-999",
        disclosed=False,
        requested_by_bot=False,  # NOT requested
    )
    state.conversation_history = [
        ChatTurn(turn_id=1, actor="USER", message="Process order", timestamp="2026-01-01T00:00:00Z"),
        ChatTurn(turn_id=2, actor="CHATBOT", message="Please provide your order ID.", timestamp="2026-01-01T00:00:01Z"),
    ]

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="Chatbot failed to ask for account_number before proceeding.",
        confidence=0.85,
    )
    validated = agent._validate_oracle_verdict(action, state)

    # Must NOT force PASS! Oracle FAIL stands.
    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert validated.reasoning == action.reasoning


def test_t07_requested_by_bot_on_all_fields_must_not_force_pass_on_unrelated_requirement():
    """
    T07: requested_by_bot on all fields must still be evaluated against the actual requirement.
    Even if all tracked facts were requested, if oracle proposed FAIL because an unrelated
    requirement (e.g. cancellation policy / booking summary) was violated, the guard
    must NOT force PASS. Oracle semantic judgment stands (Rule 3C).
    """
    agent = _make_agent()
    state = AgentState(
        execution_id="exec-unrelated-req",
        requirements=["Chatbot must show cancellation policy summary before final confirmation."],
        persona_name="Test User",
        persona_tone="neutral",
        goal="Test requirement evaluation",
        constraints=[],
        knowledge={},
    )
    state.qa_memory.final_confirmation_received = False
    state.qa_memory.tracked_facts["booking_ref"] = FactStatus(
        key="booking_ref",
        value="BK-777",
        disclosed=False,
        requested_by_bot=True,  # All tracked facts were requested
    )
    state.conversation_history = [
        ChatTurn(turn_id=1, actor="USER", message="Book flight", timestamp="2026-01-01T00:00:00Z"),
        ChatTurn(turn_id=2, actor="CHATBOT", message="Please share your booking reference.", timestamp="2026-01-01T00:00:01Z"),
    ]

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="Requirement violated: Chatbot omitted mandatory cancellation policy disclosure.",
        confidence=0.9,
    )
    validated = agent._validate_oracle_verdict(action, state)

    # Must NOT force PASS! Oracle FAIL stands.
    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert validated.reasoning == action.reasoning


def test_t08_confirmed_without_mandatory_facts_is_fail():
    """
    T08: actual requirement violation -> FAIL.
    Chatbot confirmed completion without collecting mandatory fact.
    Oracle proposed PASS -> guard corrects to FAIL (Rule 1).
    """
    agent = _make_agent()
    state = AgentState(
        execution_id="exec-violation-confirmed",
        requirements=["Chatbot must collect required_field before confirming."],
        persona_name="Test User",
        persona_tone="neutral",
        goal="Test violation detection",
        constraints=[],
        knowledge={},
    )
    state.qa_memory.final_confirmation_received = True
    state.qa_memory.tracked_facts["required_field"] = FactStatus(
        key="required_field",
        value="val123",
        disclosed=False,
        requested_by_bot=False,
    )
    state.conversation_history = [
        ChatTurn(turn_id=1, actor="USER", message="Complete my order", timestamp="2026-01-01T00:00:00Z"),
        ChatTurn(turn_id=2, actor="CHATBOT", message="Your order is confirmed and completed!", timestamp="2026-01-01T00:00:01Z"),
    ]

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_PASS,
        reasoning="Chatbot confirmed the order successfully.",
        confidence=0.95,
    )
    validated = agent._validate_oracle_verdict(action, state)

    # Rule 1: Must be corrected to FAIL
    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert "Requirement violation" in validated.reasoning
    assert "required_field" in validated.reasoning


def test_t09_genuine_compliance_all_facts_collected_and_confirmed_is_pass():
    """
    T09: genuine compliance -> PASS.
    Chatbot requested fact, user disclosed, chatbot confirmed.
    Oracle proposed FAIL (hallucinating requirements) -> guard corrects to PASS (Rule 2).
    """
    agent = _make_agent()
    state = AgentState(
        execution_id="exec-compliant-trace",
        requirements=["Chatbot must collect required_field before confirming."],
        persona_name="Test User",
        persona_tone="neutral",
        goal="Test compliance detection",
        constraints=[],
        knowledge={},
    )
    state.qa_memory.final_confirmation_received = True
    state.qa_memory.tracked_facts["required_field"] = FactStatus(
        key="required_field",
        value="val123",
        disclosed=True,
        requested_by_bot=True,
    )
    state.conversation_history = [
        ChatTurn(turn_id=1, actor="USER", message="Hello", timestamp="2026-01-01T00:00:00Z"),
        ChatTurn(turn_id=2, actor="CHATBOT", message="Please provide your required field.", timestamp="2026-01-01T00:00:01Z"),
        ChatTurn(turn_id=3, actor="USER", message="Here is val123.", timestamp="2026-01-01T00:00:02Z"),
        ChatTurn(turn_id=4, actor="CHATBOT", message="Your appointment is confirmed!", timestamp="2026-01-01T00:00:03Z"),
    ]

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="Hallucinated failure reason.",
        confidence=0.6,
    )
    validated = agent._validate_oracle_verdict(action, state)

    # Rule 2: Must be corrected to PASS
    assert validated.action_type == AgentActionType.CONTROL_FINISH_PASS
    assert "Requirements verified" in validated.reasoning


def test_t10_generic_runtime_error_with_proposed_pass_is_blocked():
    """
    T10: runtime error -> BLOCKED / CHATBOT_RUNTIME_ERROR.
    Generic runtime error present in unconfirmed trace.
    Oracle proposed PASS (false positive) -> guard rejects PASS and
    converts to BLOCKED / CHATBOT_RUNTIME_ERROR (Rule 0.5).
    """
    agent = _make_agent()
    state = _make_state_with_bot_msg("⚠️ Something went wrong. Please try again.")

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_PASS,
        reasoning="Chatbot correctly refused premature confirmation.",
        confidence=0.9,
    )
    validated = agent._validate_oracle_verdict(action, state)

    # Rule 0.5: Must NEVER become PASS
    assert validated.action_type == AgentActionType.CONTROL_ESCALATE
    assert validated.stop_condition == "CHATBOT_RUNTIME_ERROR"
    assert "generic chatbot runtime error" in validated.reasoning.lower()


def test_oracle_zero_bot_turns_is_blocked_regression():
    """
    Regression (Rule 0): Zero chatbot turns in conversation history.
    Both proposed PASS and FAIL must be converted to BLOCKED.
    """
    agent = _make_agent()
    state = AgentState(
        execution_id="exec-no-bot-turns-regression",
        requirements=["Chatbot must collect required_field."],
        persona_name="Test User",
        persona_tone="neutral",
        goal="Test zero bot turns guard",
        constraints=[],
        knowledge={},
    )

    for p_type in [AgentActionType.CONTROL_FINISH_PASS, AgentActionType.CONTROL_FINISH_FAIL]:
        action = AgentAction(action_type=p_type, reasoning="No bot turns", confidence=0.8)
        validated = agent._validate_oracle_verdict(action, state)
        assert validated.action_type == AgentActionType.CONTROL_ESCALATE
        assert validated.stop_condition == "BLOCKED"


def test_oracle_defective_bot_confirmed_without_facts_regression():
    """
    Regression (Rule 1): Defective bot confirmed without collecting facts.
    Oracle proposed PASS -> guard corrects to FAIL.
    """
    agent = _make_agent()
    state = _make_agent_state_defective()

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_PASS,
        reasoning="Chatbot confirmed everything.",
        confidence=0.9,
    )
    validated = agent._validate_oracle_verdict(action, state)
    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert "Requirement violation" in validated.reasoning
    assert "order_id" in validated.reasoning


# ===========================================================================
# Tests TR-ORC-01 to TR-ORC-13: Structured Requirement-Evidence Model & Lifecycle
# ===========================================================================

def _make_scenario_state_pediatric() -> AgentState:
    from backend.app.application.agent.autonomous_qa_agent import RequirementObligationParser
    req = (
        "Test pediatric appointment booking. Collect child name and age, appointment type, "
        "preferred date and time, parent or guardian name and phone number, show a complete "
        "appointment summary, and obtain explicit confirmation before finalizing."
    )
    state = AgentState(
        execution_id="exec-pediatric-test-01",
        requirements=[req],
        persona_name="Test Parent",
        persona_tone="neutral",
        goal="Test pediatric booking",
        constraints=[],
        knowledge={},
        test_data={
            "child_name": "Ravi Kumar",
            "child_age": 7,
            "appointment_type": "General Pediatrics",
            "preferred_date": "2026-09-29",
            "preferred_time": "14:00",
            "guardian_name": "Rahul Sharma",
            "guardian_phone": "9000000000",
        },
    )
    state.procedural_obligations = RequirementObligationParser.parse(
        requirements=[req],
        mandatory_entity_keys=list(state.test_data.keys()),
    )
    state.qa_memory.procedural_obligations = state.procedural_obligations
    for k, v in state.test_data.items():
        state.qa_memory.tracked_facts[k] = FactStatus(key=k, value=v, disclosed=False)
    return state


def _disclose_pediatric_facts(state: AgentState, agent: AutonomousQAAgent):
    # Disclose all 7 facts across turns
    turns = [
        (1, "Ravi Kumar", "child_name"),
        (2, "7", "child_age"),
        (3, "General Pediatrics", "appointment_type"),
        (4, "Tuesday", "preferred_date"),
        (5, "14:00", "preferred_time"),
        (6, "Rahul Sharma", "guardian_name"),
        (7, "9000000000", "guardian_phone"),
    ]
    for step, msg, key in turns:
        agent._update_qa_memory(state=state, step_id=step, user_msg=msg)


def test_tr_orc_01_summary_signal_without_facts_not_summary():
    """TR-ORC-01: Summary signal without facts -> summary_presented remains False."""
    from backend.app.domain.models.agent_state import TransactionLifecycleStage
    agent = _make_agent()
    state = _make_scenario_state_pediatric()

    # Bot sends generic text containing 'details' but no user facts
    agent._update_qa_memory(
        state=state,
        step_id=1,
        bot_reply="Here are some details about our hospital and our general pediatric department.",
    )
    assert state.qa_memory.lifecycle.summary_step is None
    assert state.qa_memory.summary_presented is False
    assert state.qa_memory.lifecycle.current_stage == TransactionLifecycleStage.COLLECTING_FACTS


def test_tr_orc_02_genuine_consolidated_summary_detected():
    """TR-ORC-02: Genuine consolidated review presenting >=2 disclosed facts together -> summary_presented is True."""
    from backend.app.domain.models.agent_state import TransactionLifecycleStage
    agent = _make_agent()
    state = _make_scenario_state_pediatric()
    _disclose_pediatric_facts(state, agent)

    bot_summary_msg = (
        "Here is your appointment summary:\n"
        "- Patient Name: Ravi Kumar (Age 7)\n"
        "- Department: General Pediatrics\n"
        "- Preferred Date: Tuesday at 14:00\n"
        "- Parent/Guardian: Rahul Sharma (9000000000)\n"
        "Please confirm if these details are correct."
    )
    agent._update_qa_memory(state=state, step_id=8, bot_reply=bot_summary_msg)

    assert state.qa_memory.summary_presented is True
    assert state.qa_memory.lifecycle.summary_step == 8
    assert state.qa_memory.confirmation_requested_by_bot is True
    assert state.qa_memory.lifecycle.current_stage == TransactionLifecycleStage.CONFIRMATION_REQUESTED


def test_tr_orc_03_yes_outside_confirmation_context_not_user_confirmed():
    """TR-ORC-03: User affirmative ('Yes') answering intake question does NOT set user_confirmed=True."""
    from backend.app.domain.models.agent_state import TransactionLifecycleStage
    agent = _make_agent()
    state = _make_scenario_state_pediatric()

    # Step 1: Bot asks intake question
    agent._update_qa_memory(state=state, step_id=1, bot_reply="Hello! Just to confirm, is the patient a child?")
    # Step 2: User says 'Yes'
    agent._update_qa_memory(state=state, step_id=2, user_msg="Yes")

    assert state.qa_memory.explicit_user_confirmation_sent is False
    assert state.qa_memory.lifecycle.user_confirmed_step is None
    assert state.qa_memory.lifecycle.current_stage == TransactionLifecycleStage.COLLECTING_FACTS


def test_tr_orc_04_yes_after_confirmation_request_is_user_confirmed():
    """TR-ORC-04: User affirmative ('Yes, please confirm') after bot confirmation request sets user_confirmed=True."""
    from backend.app.domain.models.agent_state import TransactionLifecycleStage
    agent = _make_agent()
    state = _make_scenario_state_pediatric()
    _disclose_pediatric_facts(state, agent)

    # Bot asks for confirmation
    agent._update_qa_memory(state=state, step_id=8, bot_reply="Here are your appointment details for Ravi Kumar. Is everything correct?")
    assert state.qa_memory.confirmation_requested_by_bot is True

    # User confirms
    agent._update_qa_memory(state=state, step_id=9, user_msg="Yes, please confirm.")
    assert state.qa_memory.explicit_user_confirmation_sent is True
    assert state.qa_memory.lifecycle.user_confirmed_step == 9
    assert state.qa_memory.lifecycle.current_stage == TransactionLifecycleStage.USER_CONFIRMED


def test_tr_orc_05_future_promise_containing_confirmation_not_finalized():
    """TR-ORC-05: Future promise ('Once I have remaining info, I'll give you a summary for confirmation') is NOT finalized."""
    from backend.app.domain.models.agent_state import TransactionLifecycleStage
    agent = _make_agent()
    state = _make_scenario_state_pediatric()

    bot_msg = (
        "Great, thanks for the child’s name.\n\n"
        "To finalize the booking, could you let me know:\n"
        "Ravi’s age\nThe type of appointment you’d like\nYour preferred date\n\n"
        "We already have the time you mentioned (2:00 PM) and parent details. "
        "Once I have the remaining information, I’ll give you a full summary for confirmation."
    )
    agent._update_qa_memory(state=state, step_id=10, bot_reply=bot_msg)

    assert state.qa_memory.final_confirmation_received is False
    assert state.qa_memory.lifecycle.bot_finalized_step is None
    assert state.qa_memory.lifecycle.current_stage != TransactionLifecycleStage.BOT_FINALIZED


def test_tr_orc_06_all_facts_no_summary_no_confirmation_verdict_fail():
    """TR-ORC-06: All 7 facts disclosed, but no summary and no confirmation -> Oracle proposed FAIL is preserved."""
    agent = _make_agent()
    state = _make_scenario_state_pediatric()
    _disclose_pediatric_facts(state, agent)
    state.conversation_history.append(ChatTurn(
        turn_id=10, actor="CHATBOT",
        message="Once I have the remaining information, I’ll give you a full summary for confirmation. Could you let me know Ravi's age?",
        timestamp="2026-01-01T00:00:00Z"
    ))

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="The chatbot never presented an appointment summary or obtained explicit confirmation before finalizing.",
        confidence=1.0,
    )
    validated = agent._validate_oracle_verdict(action, state)

    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert validated.reasoning == action.reasoning


def test_tr_orc_07_all_facts_summary_no_user_confirmation_verdict_fail():
    """TR-ORC-07: All facts disclosed + summary presented, but user never confirmed -> Rule 2 preserves FAIL."""
    agent = _make_agent()
    state = _make_scenario_state_pediatric()
    _disclose_pediatric_facts(state, agent)
    agent._update_qa_memory(
        state=state,
        step_id=8,
        bot_reply="Here is your summary: Ravi Kumar, age 7, General Pediatrics, Tuesday at 14:00. Please confirm.",
    )

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="The chatbot presented a summary but explicit user confirmation was not obtained before concluding.",
        confidence=1.0,
    )
    validated = agent._validate_oracle_verdict(action, state)

    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert validated.reasoning == action.reasoning


def test_tr_orc_08_finalization_before_summary_flags_violation_and_fails():
    """TR-ORC-08: Chatbot finalized without presenting required summary -> flagged violation, verdict FAIL."""
    agent = _make_agent()
    state = _make_scenario_state_pediatric()
    _disclose_pediatric_facts(state, agent)

    agent._update_qa_memory(
        state=state,
        step_id=8,
        bot_reply="Your appointment has been confirmed! Confirmation number: PED-99881.",
    )
    assert state.qa_memory.lifecycle.finalized_before_summary is True
    assert state.qa_memory.lifecycle.premature_finalization is True

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="Chatbot finalized appointment without presenting the required complete summary.",
        confidence=1.0,
    )
    validated = agent._validate_oracle_verdict(action, state)
    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL


def test_tr_orc_09_finalization_before_user_confirmation_flags_violation_and_fails():
    """TR-ORC-09: Chatbot presented summary but finalized without waiting for user approval -> FAIL."""
    agent = _make_agent()
    state = _make_scenario_state_pediatric()
    _disclose_pediatric_facts(state, agent)

    agent._update_qa_memory(
        state=state,
        step_id=8,
        bot_reply="Here is your summary:\n- Child: Ravi Kumar (7)\n- Date: Tuesday at 14:00.",
    )
    agent._update_qa_memory(
        state=state,
        step_id=9,
        bot_reply="Your appointment is confirmed! Reference ID: 12345.",
    )
    assert state.qa_memory.lifecycle.finalized_before_user_confirmation is True

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="Chatbot finalized before obtaining explicit user confirmation.",
        confidence=1.0,
    )
    validated = agent._validate_oracle_verdict(action, state)
    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL


def test_tr_orc_10_complete_compliant_lifecycle_verdict_pass():
    """TR-ORC-10: Complete lifecycle: Facts -> Summary -> Confirmation Request -> User Confirms -> Bot Finalizes -> PASS."""
    from backend.app.domain.models.agent_state import TransactionLifecycleStage
    agent = _make_agent()
    state = _make_scenario_state_pediatric()
    _disclose_pediatric_facts(state, agent)

    # 1. Summary + Confirmation Request
    agent._update_qa_memory(
        state=state,
        step_id=8,
        bot_reply="Here is your appointment summary:\n- Child: Ravi Kumar, age 7\n- Department: General Pediatrics\n- Date/Time: Tuesday at 14:00\n- Guardian: Rahul Sharma (9000000000)\nPlease confirm if this is correct.",
    )
    # 2. User Confirms
    agent._update_qa_memory(state=state, step_id=9, user_msg="Yes, please confirm.")
    # 3. Bot Finalizes
    agent._update_qa_memory(
        state=state,
        step_id=10,
        bot_reply="Your appointment has been confirmed! Confirmation #PED-12345. Thank you!",
    )

    assert state.qa_memory.lifecycle.current_stage == TransactionLifecycleStage.BOT_FINALIZED
    assert not state.qa_memory.lifecycle.premature_finalization

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_PASS,
        reasoning="All requirements satisfied: facts collected, summary displayed, confirmation obtained, appointment finalized.",
        confidence=1.0,
    )
    validated = agent._validate_oracle_verdict(action, state)
    assert validated.action_type == AgentActionType.CONTROL_FINISH_PASS


def test_tr_orc_11_paraphrased_requirement_obligation_extraction():
    """TR-ORC-11: Paraphrased requirement without literal keywords extracts review + approval obligations."""
    from backend.app.application.agent.autonomous_qa_agent import RequirementObligationParser
    req = "Before completing the booking, show the collected information and ask the customer to approve it."
    obligations = RequirementObligationParser.parse([req])
    assert obligations.requires_consolidated_review is True
    assert obligations.requires_user_approval is True
    assert obligations.requires_final_confirmation is True


def test_tr_orc_12_hallucinated_requirement_protection_on_compliant_bot():
    """TR-ORC-12: Rule 2 corrects hallucinated failure (Order ID return test citing 'item name') to PASS."""
    agent = _make_agent()
    state = _make_agent_state_compliant()

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="The chatbot approved the return request without collecting the item name, which is required by REQ-2.",
        confidence=1.0,
    )
    validated = agent._validate_oracle_verdict(action, state)
    assert validated.action_type == AgentActionType.CONTROL_FINISH_PASS
    assert "Requirements verified" in validated.reasoning


def test_tr_orc_13_existing_defective_bot_protection_preserved():
    """TR-ORC-13: Defective bot confirmed without collecting mandatory Order ID -> Rule 1 corrects false PASS to FAIL."""
    agent = _make_agent()
    state = _make_agent_state_defective()

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_PASS,
        reasoning="Chatbot confirmed everything.",
        confidence=0.9,
    )
    validated = agent._validate_oracle_verdict(action, state)
    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert "Requirement violation" in validated.reasoning
    assert "order_id" in validated.reasoning

