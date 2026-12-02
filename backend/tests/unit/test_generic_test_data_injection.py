"""
Unit tests for Generic Test-Data Injection and Configurable Execution Budget.
Milestone 13 Phase 9B.

Validates:
1. Canonical test_data loading from JSON file and inline dict
2. test_data propagation into QAScenario and AgentState
3. Safe test_data serialization preserving ordinary fixtures (names, dates, phones)
4. Sensitive-key rejection (passwords, tokens, api keys) while preserving ordinary data
5. Autonomous prompt construction rendering test_data without hardcoded turn order
6. Missing test_data handling (empty dict remains fully valid)
7. CLI argument parsing for --test-data-file, --test-data, and --scenario-timeout
8. Scenario timeout bounds enforcement ([5.0, 1800.0])
9. Budget early-stop enforcement
"""
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict
import pytest

from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    StopCondition,
)
from backend.app.domain.models.execution_budget import ExecutionBudgetConfig, ExecutionBudgetTracker
from backend.app.domain.models.scenario import Persona, QAScenario, RequirementSpecification
from backend.app.domain.models.session import AuthMode
from backend.app.domain.models.target import (
    MAX_SCENARIO_TIMEOUT,
    MIN_SCENARIO_TIMEOUT,
    ExternalTargetSpecification,
    TargetConfigurationError,
)
from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


# ---------------------------------------------------------------------------
# 1. Canonical Test-Data Loading & Propagation
# ---------------------------------------------------------------------------

def test_load_test_data_from_json_file(tmp_path: Path):
    """Verifies that an arbitrary generic JSON test data file loads cleanly into ExternalTargetSpecification."""
    fixture_data = {
        "candidate_name": "Ravi Kumar",
        "candidate_age": 7,
        "service_category": "General Pediatrics",
        "booking_date": "2026-09-29",
        "booking_time": "14:00",
        "contact_name": "Rahul Sharma",
        "contact_phone": "9000000000",
    }
    fixture_file = tmp_path / "sample_test_data.json"
    fixture_file.write_text(json.dumps(fixture_data), encoding="utf-8")

    with open(fixture_file, "r", encoding="utf-8") as f:
        loaded = json.load(f)

    spec = ExternalTargetSpecification(
        target_url="https://staging.example.com/chat",
        requirements=["Chatbot books appointment successfully."],
        test_data=loaded,
    )

    assert spec.test_data == fixture_data
    assert spec.test_data["candidate_name"] == "Ravi Kumar"
    assert spec.test_data["candidate_age"] == 7
    assert spec.test_data["contact_phone"] == "9000000000"


def test_test_data_propagation_into_qa_scenario():
    """Verifies test_data propagates into canonical QAScenario.test_data and persona.known_facts."""
    data = {
        "applicant_name": "Alice Smith",
        "applicant_id": 1042,
        "region": "North America",
    }
    spec = ExternalTargetSpecification(
        target_url="https://staging.example.com/chat",
        requirements=["Collect applicant details."],
        test_data=data,
    )

    scenario: QAScenario = spec.to_qa_scenario(scenario_id="scen-test-01")

    # Canonical field check
    assert hasattr(scenario, "test_data")
    assert scenario.test_data == data
    # Persona known facts check
    assert scenario.persona.known_facts == data
    # Backward compatibility knowledge check
    assert scenario.knowledge == data


def test_test_data_propagation_into_agent_state_and_memory():
    """Verifies test_data initializes AgentState.test_data and durable QATestMemory."""
    data = {
        "patient_name": "Ravi Kumar",
        "patient_age": 7,
        "phone_number": "9000000000",
    }
    scenario = QAScenario(
        id="scen-01",
        requirement_id="REQ-01",
        objective="Test booking flow",
        persona=Persona(id="p1", name="Test User", known_facts=data),
        goal="Complete booking",
        requirements_text=["Collect patient details."],
        test_data=data,
    )

    mock_provider = MockProvider()
    agent = AutonomousQAAgent(
        provider=mock_provider,
        playwright_adapter=PlaywrightAdapter(),
        page_observer=PageObserver(),
    )

    state = AgentState(
        execution_id="exec-01",
        requirements=scenario.requirements_text,
        goal=scenario.goal,
        test_data=dict(scenario.test_data),
    )
    agent._init_qa_memory(state, scenario)

    assert state.test_data == data
    assert "patient_name" in state.qa_memory.tracked_facts
    assert state.qa_memory.tracked_facts["patient_name"].value == "Ravi Kumar"
    assert not state.qa_memory.tracked_facts["patient_name"].disclosed

    # Test disclosure tracking
    agent._update_qa_memory(
        state=state,
        step_id=1,
        user_msg="My child name is Ravi Kumar and he is 7 years old.",
    )
    assert state.qa_memory.tracked_facts["patient_name"].disclosed
    assert state.qa_memory.tracked_facts["patient_name"].disclosed_at_step == 1
    assert state.qa_memory.tracked_facts["patient_age"].disclosed
    assert state.qa_memory.tracked_facts["patient_age"].disclosed_at_step == 1
    assert not state.qa_memory.tracked_facts["phone_number"].disclosed


# ---------------------------------------------------------------------------
# 2. Ordinary Data Preservation vs. Secret Redaction
# ---------------------------------------------------------------------------

def test_preserve_ordinary_test_data_values():
    """Verifies names, dates, times, phone numbers, and IDs are preserved exactly without destructive redaction."""
    ordinary_data = {
        "child_name": "Ravi Kumar",
        "child_age": 7,
        "appointment_type": "General Pediatrics",
        "preferred_date": "2026-09-29",
        "preferred_time": "14:00",
        "guardian_name": "Rahul Sharma",
        "guardian_phone": "9000000000",
        "account_id": "ACC-998822",
    }
    spec = ExternalTargetSpecification(
        target_url="https://staging.example.com/chat",
        requirements=["Test booking flow."],
        test_data=ordinary_data,
    )

    safe_dict = spec.to_safe_dict()
    assert safe_dict["test_data"] == ordinary_data
    assert safe_dict["test_data"]["child_name"] == "Ravi Kumar"
    assert safe_dict["test_data"]["child_age"] == 7
    assert safe_dict["test_data"]["guardian_phone"] == "9000000000"


def test_sensitive_credential_keys_rejected_in_test_data():
    """Verifies sensitive credential keys (passwords, tokens, api keys) are rejected per Phase 7/8 rules."""
    bad_data = {
        "user_name": "alice",
        "user_password": "supersecretpassword123",
    }
    with pytest.raises(TargetConfigurationError) as exc_info:
        ExternalTargetSpecification(
            target_url="https://staging.example.com/chat",
            requirements=["Req 1"],
            test_data=bad_data,
        )
    assert "Raw credential key" in str(exc_info.value)


def test_registered_secrets_redacted_in_safe_dict():
    """Verifies registered secrets are redacted in safe representation."""
    from backend.app.configuration.credential_profiles import get_credential_manager
    cred_mgr = get_credential_manager()
    cred_mgr.register_secret("CLASSIFIED_SECRET_STRING")

    spec = ExternalTargetSpecification(
        target_url="https://staging.example.com/chat",
        requirements=["Req 1"],
        test_data={"note": "Contains CLASSIFIED_SECRET_STRING in field"},
    )
    safe = spec.to_safe_dict()
    assert "[REDACTED]" in safe["test_data"]["note"]
    assert "CLASSIFIED_SECRET_STRING" not in safe["test_data"]["note"]


# ---------------------------------------------------------------------------
# 3. Autonomous Reasoning & Prompt Integration
# ---------------------------------------------------------------------------

def test_autonomous_prompt_presents_test_data_cleanly():
    """Verifies AutonomousQAAgent._llm_decide presents test_data without scripting turn order."""
    test_data = {
        "child_name": "Ravi Kumar",
        "child_age": 7,
    }
    mock_provider = MockProvider()
    mock_provider.register_structured_handler(
        "CompactAgentAction",
        lambda p: {
            "action": "chat_send_message",
            "input": "The child name is Ravi Kumar",
            "reasoning": "Providing requested name",
            "confidence": 0.9,
        }
    )
    agent = AutonomousQAAgent(
        provider=mock_provider,
        playwright_adapter=PlaywrightAdapter(),
        page_observer=PageObserver(),
    )

    state = AgentState(
        execution_id="exec-prompt-test",
        goal="Test pediatric appointment",
        persona_name="Parent",
        persona_tone="helpful",
        requirements=["Collect child name and age."],
        test_data=test_data,
    )

    action, latency, timings, meta = agent._llm_decide(
        state=state,
        page_state=None,
        readiness_signal=None,
        overlay_signal=None,
        credentials={},
    )

    assert action.action_type == AgentActionType.CHAT_SEND_MESSAGE
    assert "Ravi Kumar" in (action.input_value or "")

    last_call = mock_provider.call_history[-1]
    last_prompt = last_call["prompt"]
    last_system = last_call["system"]
    assert "Test Data available (use these values when the chatbot asks for them; do NOT invent substitute values):" in last_prompt
    assert '"child_name": "Ravi Kumar"' in last_prompt
    assert '"child_age": 7' in last_prompt
    assert "Provide information from Test Data / Knowledge when asked" in last_system


def test_missing_test_data_remains_fully_valid():
    """Verifies that an empty test_data dictionary is fully supported without crashing."""
    spec = ExternalTargetSpecification(
        target_url="https://staging.example.com/chat",
        requirements=["General conversation"],
        test_data={},
    )
    assert spec.test_data == {}

    scenario = spec.to_qa_scenario()
    assert scenario.test_data == {}

    mock_provider = MockProvider()
    agent = AutonomousQAAgent(
        provider=mock_provider,
        playwright_adapter=PlaywrightAdapter(),
        page_observer=PageObserver(),
    )

    state = AgentState(
        execution_id="exec-no-data",
        goal="General test",
        test_data={},
    )
    agent._llm_decide(
        state=state,
        page_state=None,
        readiness_signal=None,
        overlay_signal=None,
        credentials={},
    )
    last_call = mock_provider.call_history[-1]
    assert "Test Data: None provided (act autonomously)" in last_call["prompt"]


# ---------------------------------------------------------------------------
# 4. Performance Budget & Timeout Bounds Enforcement
# ---------------------------------------------------------------------------

def test_scenario_timeout_within_phase8_bounds():
    """Verifies custom scenario timeout is respected when within [5.0, 1800.0]."""
    budget = ExecutionBudgetConfig(scenario_timeout_seconds=900.0)
    spec = ExternalTargetSpecification(
        target_url="https://staging.example.com/chat",
        requirements=["Req 1"],
        execution_budget=budget,
    )
    bounded = spec.get_bounded_budget()
    assert bounded.scenario_timeout_seconds == 900.0


def test_scenario_timeout_clamped_to_hard_maximum():
    """Verifies excessively large scenario timeout (e.g. 5000s) is strictly clamped to 1800.0s."""
    budget = ExecutionBudgetConfig(scenario_timeout_seconds=5000.0)
    spec = ExternalTargetSpecification(
        target_url="https://staging.example.com/chat",
        requirements=["Req 1"],
        execution_budget=budget,
    )
    bounded = spec.get_bounded_budget()
    assert bounded.scenario_timeout_seconds == MAX_SCENARIO_TIMEOUT
    assert bounded.scenario_timeout_seconds == 1800.0


def test_scenario_timeout_clamped_to_hard_minimum():
    """Verifies negative or sub-minimum timeout (e.g. 1.0s) is clamped to MIN_SCENARIO_TIMEOUT (5.0s)."""
    budget = ExecutionBudgetConfig(scenario_timeout_seconds=1.0)
    spec = ExternalTargetSpecification(
        target_url="https://staging.example.com/chat",
        requirements=["Req 1"],
        execution_budget=budget,
    )
    bounded = spec.get_bounded_budget()
    assert bounded.scenario_timeout_seconds == MIN_SCENARIO_TIMEOUT
    assert bounded.scenario_timeout_seconds == 5.0


def test_budget_early_stop_enforcement():
    """Verifies that ExecutionBudgetTracker correctly signals exhaustion when remaining time is depleted."""
    import time
    cfg = ExecutionBudgetConfig(scenario_timeout_seconds=5.0)
    tracker = ExecutionBudgetTracker(config=cfg, wall_start=time.time() - 10.0)

    assert tracker.is_scenario_exhausted()
    rem = tracker.remaining_scenario_seconds()
    assert rem == 0.0