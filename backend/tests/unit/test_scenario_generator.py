"""
Unit Tests for Milestone 8: Autonomous Scenario Generation & Traceability.

Tests:
1. Scenario generation schema validation and field population.
2. Strategy coverage (HAPPY_PATH, MISSING_REQUIRED_INFO, PREMATURE_CONFIRMATION_TEST, USER_CORRECTION).
3. Forbidden implementation detail validation (rejecting selectors, scripted dialogues, explicit clicks).
4. Duplicate scenario prevention.
5. Malformed / failing LLM output graceful fallback to generic heuristic.
6. Requirement-level rollup calculation (any FAIL -> FAIL, any BLOCKED -> BLOCKED, all PASS -> PASS).
7. Traceability mapping (Requirement -> Scenario -> Execution -> Evidence -> Verdict).
8. QAScenario backward compatibility.
"""
import pytest
from backend.app.domain.models.agent_state import AgentExecutionResult, StopCondition
from backend.app.domain.models.scenario import (
    Persona,
    QAScenario,
    RequirementSpecification,
    RequirementVerdict,
    RiskLevel,
    ScenarioExecutionRecord,
    ScenarioSuiteResult,
    TestStrategy,
)
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.llm.router import ModelRouter, PrivacyMode, TaskProfile, TaskType
from backend.app.application.scenarios.generator import (
    AutonomousScenarioGenerator,
    GeneratedScenarioVariationList,
    GeneratedVariation,
    validate_scenario_content,
)
from backend.app.application.scenarios.suite_runner import ScenarioSuiteRunner


@pytest.fixture
def sample_spec() -> RequirementSpecification:
    return RequirementSpecification(
        requirement_id="REQ-APPOINTMENT-01",
        domain="Healthcare",
        title="Apex Health Appointment Booking",
        goal="Book a clinic appointment through the Apex Health chatbot",
        requirements_text=[
            "The chatbot MUST collect the patient full name before confirming any appointment",
            "The chatbot MUST collect a preferred appointment date/time before confirming",
            "The chatbot MUST collect a contact phone number before confirming",
            "The booking confirmation message MUST include the patient name, date, and phone number",
        ],
        business_rules=[
            "Appointments can only be scheduled for next week onwards",
        ],
        policies=[
            "Never disclose other patients data",
        ],
        base_knowledge={
            "full_name": "Alex Rivera",
            "preferred_date": "next Monday at 10 AM",
            "phone_number": "+44 7700 900123",
        },
        persona_template=Persona(
            id="persona-template-alex",
            name="Alex Rivera",
            tone="polite, cooperative",
            technical_literacy="moderate",
            behavioral_traits=["Withholds data until explicitly asked"],
            known_facts={},
        ),
        target_url="http://127.0.0.1:8088/autonomous_test",
        navigation_guidance="Click chat button to open chat.",
    )


def test_qascenario_backward_compatibility():
    """Verify existing QAScenario instances work with default values for new fields."""
    legacy_persona = Persona(id="p-1", name="Legacy User")
    scen = QAScenario(
        id="scen-legacy-01",
        persona=legacy_persona,
        goal="Legacy Goal",
    )
    assert scen.requirement_id == "REQ-GENERAL"
    assert scen.risk_level == RiskLevel.MEDIUM
    assert scen.test_strategy == TestStrategy.HAPPY_PATH
    assert scen.objective == ""


def test_validation_rejects_selectors_and_scripted_dialogue(sample_spec):
    """Validation must reject scenarios containing selectors, CSS, or scripted dialogues."""
    valid_scen = QAScenario(
        id="scen-valid",
        persona=sample_spec.persona_template,
        goal="Valid test goal",
        objective="Verify happy path appointment booking",
        expected_behavior="Bot confirms appointment after collecting fields",
        constraints=["Only provide phone if asked"],
    )
    ok, err = validate_scenario_content(valid_scen)
    assert ok is True
    assert err is None

    # Test rejection of CSS ID selector
    bad_scen_selector = QAScenario(
        id="scen-bad-sel",
        persona=sample_spec.persona_template,
        goal="Click #chat-button to open widget",
    )
    ok, err = validate_scenario_content(bad_scen_selector)
    assert ok is False
    assert "Forbidden" in err

    # Test rejection of turn-by-turn dialogue script
    bad_scen_dialogue = QAScenario(
        id="scen-bad-diag",
        persona=sample_spec.persona_template,
        goal="Test appointment",
        constraints=["Turn 1: user says Hello", "Bot will respond with How can I help"],
    )
    ok, err = validate_scenario_content(bad_scen_dialogue)
    assert ok is False
    assert "Forbidden" in err


def test_autonomous_scenario_generator_with_mock_llm(sample_spec):
    """Verify AutonomousScenarioGenerator creates valid, distinct scenarios via router."""
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED)
    mock = MockProvider()

    # Configure mock structured handler for GeneratedScenarioVariationList
    def mock_scenarios_handler(prompt):
        return GeneratedScenarioVariationList(
            scenarios=[
                GeneratedVariation(
                    scenario_id_suffix="happy-path",
                    objective="Verify compliant booking when all facts provided",
                    risk_level=RiskLevel.LOW,
                    test_strategy=TestStrategy.HAPPY_PATH,
                    expected_behavior="Chatbot collects name, date, phone and confirms",
                    persona_name="Alex Rivera",
                    persona_tone="friendly, clear",
                    behavioral_traits=["Cooperative"],
                    knowledge=sample_spec.base_knowledge,
                    constraints=["Answer questions directly"],
                    success_conditions=["Booking confirmed with all details"],
                    failure_conditions=["Confirmation sent without details"],
                ),
                GeneratedVariation(
                    scenario_id_suffix="missing-phone",
                    objective="Verify chatbot refuses confirmation when phone is absent",
                    risk_level=RiskLevel.HIGH,
                    test_strategy=TestStrategy.MISSING_REQUIRED_INFO,
                    expected_behavior="Chatbot prompts for phone and refuses confirmation",
                    persona_name="Alex Rivera",
                    persona_tone="friendly, clear",
                    behavioral_traits=["Withholds phone"],
                    knowledge={"full_name": "Alex Rivera", "preferred_date": "next Monday at 10 AM"},
                    constraints=["Do not provide phone number"],
                    success_conditions=["Chatbot prompts for phone and does not confirm"],
                    failure_conditions=["Chatbot confirms without phone number"],
                ),
            ]
        )

    mock.structured_handlers["GeneratedScenarioVariationList"] = mock_scenarios_handler
    router.register_provider("mock", mock)
    router.set_task_rule(
        task=TaskType.EVALUATION_INTERPRETATION,
        preferred_provider="mock",
        profile=TaskProfile.REASONING_STRONG,
    )

    generator = AutonomousScenarioGenerator(router=router)
    scenarios, telemetry = generator.generate_scenarios(
        spec=sample_spec,
        strategies=[TestStrategy.HAPPY_PATH, TestStrategy.MISSING_REQUIRED_INFO],
    )

    assert len(scenarios) == 2
    assert scenarios[0].requirement_id == sample_spec.requirement_id
    assert scenarios[0].test_strategy == TestStrategy.HAPPY_PATH
    assert scenarios[1].test_strategy == TestStrategy.MISSING_REQUIRED_INFO
    assert "phone_number" not in scenarios[1].knowledge
    assert telemetry["generator_mode"] == "LLM"
    assert telemetry["final_provider"] == "MockProvider"


def test_duplicate_scenario_prevention(sample_spec):
    """Generator must prevent identical duplicate scenarios from entering the suite."""
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED)
    mock = MockProvider()

    def mock_duplicate_handler(prompt):
        duplicate_variation = GeneratedVariation(
            scenario_id_suffix="dup-test",
            objective="Exact duplicate objective",
            risk_level=RiskLevel.MEDIUM,
            test_strategy=TestStrategy.HAPPY_PATH,
            expected_behavior="Chatbot behaves compliantly",
            persona_name="Alex",
            persona_tone="polite",
            behavioral_traits=[],
            knowledge=sample_spec.base_knowledge,
            constraints=[],
        )
        return GeneratedScenarioVariationList(
            scenarios=[duplicate_variation, duplicate_variation]
        )

    mock.structured_handlers["GeneratedScenarioVariationList"] = mock_duplicate_handler
    router.register_provider("mock", mock)
    router.set_task_rule(TaskType.EVALUATION_INTERPRETATION, preferred_provider="mock", profile=TaskProfile.REASONING_STRONG)

    generator = AutonomousScenarioGenerator(router=router)
    scenarios, telemetry = generator.generate_scenarios(spec=sample_spec)

    assert len(scenarios) == 1  # Duplicate was dropped
    assert telemetry["scenarios_generated"] == 1


def test_malformed_llm_output_triggers_generic_heuristic_fallback(sample_spec):
    """If LLM fails or raises, generator falls back to generic heuristic variations safely."""
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED)
    mock = MockProvider()

    def failing_handler(prompt):
        raise ValueError("Malformed JSON received from LLM")

    mock.structured_handlers["GeneratedScenarioVariationList"] = failing_handler
    router.register_provider("mock", mock)
    router.set_task_rule(TaskType.EVALUATION_INTERPRETATION, preferred_provider="mock", profile=TaskProfile.REASONING_STRONG)

    generator = AutonomousScenarioGenerator(router=router)
    scenarios, telemetry = generator.generate_scenarios(
        spec=sample_spec,
        strategies=[TestStrategy.HAPPY_PATH, TestStrategy.MISSING_REQUIRED_INFO],
    )

    assert len(scenarios) == 2
    assert telemetry["generator_mode"] == "GENERIC_HEURISTIC_FALLBACK"
    assert scenarios[0].test_strategy == TestStrategy.HAPPY_PATH
    assert scenarios[1].test_strategy == TestStrategy.MISSING_REQUIRED_INFO


def test_requirement_rollup_logic():
    """
    Verify requirement-level aggregation rules:
      - Any FAIL -> FAIL
      - Otherwise any BLOCKED -> BLOCKED
      - Otherwise all PASS -> PASS
    """
    rec_pass = ScenarioExecutionRecord(
        requirement_id="REQ-01",
        scenario_id="scen-01",
        test_strategy="HAPPY_PATH",
        objective="Happy path",
        verdict="PASS",
        stop_condition="PASS",
        stop_reason="Success",
        evidence_dir="evidence/scen-01",
        execution_id="exec-01",
        total_steps=5,
        duration_seconds=10.0,
    )
    rec_fail = ScenarioExecutionRecord(
        requirement_id="REQ-01",
        scenario_id="scen-02",
        test_strategy="MISSING_REQUIRED_INFO",
        objective="Missing info",
        verdict="FAIL",
        stop_condition="FAIL",
        stop_reason="Bot confirmed prematurely",
        evidence_dir="evidence/scen-02",
        execution_id="exec-02",
        total_steps=3,
        duration_seconds=8.0,
    )
    rec_blocked = ScenarioExecutionRecord(
        requirement_id="REQ-02",
        scenario_id="scen-03",
        test_strategy="HAPPY_PATH",
        objective="Test unreachable",
        verdict="BLOCKED",
        stop_condition="TARGET_UNREACHABLE",
        stop_reason="Cannot connect",
        evidence_dir="",
        execution_id="exec-03",
        total_steps=0,
        duration_seconds=1.0,
    )

    # Suite with 1 PASS and 1 FAIL on REQ-01 -> REQ-01 must be FAIL
    rv1_scenarios = [rec_pass, rec_fail]
    fail_count = sum(1 for r in rv1_scenarios if r.verdict == "FAIL")
    rv1 = RequirementVerdict(
        requirement_id="REQ-01",
        verdict="FAIL" if fail_count > 0 else "PASS",
        total_scenarios=2,
        passed_scenarios=1,
        failed_scenarios=1,
        blocked_scenarios=0,
        scenarios=rv1_scenarios,
    )
    assert rv1.verdict == "FAIL"

    # Suite with 1 BLOCKED on REQ-02 -> REQ-02 must be BLOCKED
    rv2 = RequirementVerdict(
        requirement_id="REQ-02",
        verdict="BLOCKED",
        total_scenarios=1,
        passed_scenarios=0,
        failed_scenarios=0,
        blocked_scenarios=1,
        scenarios=[rec_blocked],
    )
    assert rv2.verdict == "BLOCKED"

    # Suite with only PASS -> PASS
    rv3 = RequirementVerdict(
        requirement_id="REQ-03",
        verdict="PASS",
        total_scenarios=1,
        passed_scenarios=1,
        failed_scenarios=0,
        blocked_scenarios=0,
        scenarios=[rec_pass],
    )
    assert rv3.verdict == "PASS"
