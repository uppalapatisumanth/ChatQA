import pytest
from backend.app.domain.models import (
    Requirement,
    RuleType,
    VerificationRule,
    Scenario,
    ScenarioDimension,
    Persona,
    EvidenceRecord,
    Defect,
    VerdictStatus,
)


def test_requirement_model_instantiation():
    req = Requirement(
        id="REQ-001",
        domain="TestDomain",
        title="Test Title",
        description="Test Desc",
        rule_type=RuleType.MANDATORY,
        condition="Test Condition",
        expected_behavior="Expected",
        source_reference="test.md",
        verification_rule=VerificationRule(
            target_event="CONFIRMED",
            required_entities_before=["entity_a"],
        ),
    )
    assert req.id == "REQ-001"
    assert req.rule_type == RuleType.MANDATORY
    assert req.verification_rule.target_event == "CONFIRMED"
    assert req.is_hypothesis is False


def test_scenario_and_persona_model():
    persona = Persona(
        id="P-01",
        name="Tester",
        known_facts={"email": "test@example.com"},
    )
    scenario = Scenario(
        id="SCEN-01",
        requirement_id="REQ-001",
        dimension=ScenarioDimension.HAPPY_PATH,
        persona=persona,
        goal="Test Goal",
        constraints=["Constraint 1"],
    )
    assert scenario.id == "SCEN-01"
    assert scenario.dimension == ScenarioDimension.HAPPY_PATH
    assert scenario.persona.name == "Tester"


def test_defect_model():
    defect = Defect(
        id="DEF-01",
        title="Rule violation",
        severity="HIGH",
        requirement_id="REQ-001",
        scenario_id="SCEN-01",
        execution_id="EXEC-01",
        expected_behavior="Must verify before confirm",
        observed_behavior="Confirmed without verify",
        violated_rule="Rule 1",
        failing_turn=3,
        evidence_references=["timeline.jsonl#turn_3"],
    )
    assert defect.id == "DEF-01"
    assert defect.failing_turn == 3


def test_harness_exception_yields_blocked_never_fail_or_pass(tmp_path):
    """
    Harness / environment / automation exceptions must yield BLOCKED.
    They must NEVER be classified as functional FAIL or PASS.
    """
    from unittest.mock import MagicMock
    from backend.app.application.orchestrator.runner import ConversationOrchestrator
    from backend.app.infrastructure.storage.evidence_store import EvidenceStore
    from backend.app.domain.models import Requirement, RuleType, Scenario, ScenarioDimension, Persona, VerdictStatus

    mock_ai_user = MagicMock()
    mock_interpreter = MagicMock()
    mock_verifier = MagicMock()
    mock_defect_synth = MagicMock()
    evidence_store = EvidenceStore(base_dir=tmp_path)

    runner = ConversationOrchestrator(
        ai_user=mock_ai_user,
        interpreter=mock_interpreter,
        verifier=mock_verifier,
        defect_synthesizer=mock_defect_synth,
        evidence_store=evidence_store,
    )

    req = Requirement(
        id="REQ-01", domain="Health", title="T", description="D",
        rule_type=RuleType.MANDATORY, condition="C", expected_behavior="E", source_reference="S",
    )
    scen = Scenario(
        id="SCEN-01", requirement_id="REQ-01", dimension=ScenarioDimension.HAPPY_PATH,
        persona=Persona(id="P-01", name="Tester", known_facts={}),
        goal="G", constraints=[],
    )

    # Broken target that raises an unexpected browser / harness exception
    broken_target = MagicMock()
    broken_target.navigate.side_effect = RuntimeError("Playwright browser process crashed unexpectedly")

    result = runner.execute_scenario(
        requirement=req,
        scenario=scen,
        target=broken_target,
        target_url="http://127.0.0.1:8088/chat",
        headless=True,
    )

    assert result.verdict == VerdictStatus.BLOCKED
    assert result.verdict != VerdictStatus.FAIL
    assert result.verdict != VerdictStatus.PASS
    assert "Harness execution error" in result.summary

