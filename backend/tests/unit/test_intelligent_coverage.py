"""
Unit tests for Milestone 9: Intelligent Coverage & Execution Optimization.

Tests:
1. Scenario prioritization scoring formula and strategy ordering.
2. Candidate selection limits under QUICK, STANDARD, and EXHAUSTIVE policies.
3. Duplicate strategy suppression and diversity preservation.
4. Early termination on FAIL under QUICK and STANDARD policies.
5. Non-masking BLOCKED behavior (BLOCKED never terminates early or masks others).
6. Exhaustive mode preserves full execution across all candidates.
7. Safe parallel scenario execution with isolated worker instances.
8. Comprehensive suite telemetry and time-saved estimation.
"""
from typing import Dict, List, Optional
from unittest.mock import MagicMock, patch
import pytest

from backend.app.application.scenarios.prioritizer import (
    ScenarioPrioritizer,
    RISK_WEIGHTS,
    STRATEGY_WEIGHTS,
)
from backend.app.application.scenarios.suite_runner import ScenarioSuiteRunner
from backend.app.domain.models.agent_state import (
    AgentExecutionResult,
    StopCondition,
)
from backend.app.domain.models.scenario import (
    ExecutionPolicy,
    Persona,
    QAScenario,
    RiskLevel,
    TestStrategy,
)


def _make_dummy_scenario(
    scenario_id: str,
    req_id: str = "REQ-APPT-01",
    strategy: TestStrategy = TestStrategy.HAPPY_PATH,
    risk: RiskLevel = RiskLevel.MEDIUM,
    objective: str = "Test objective",
) -> QAScenario:
    return QAScenario(
        id=scenario_id,
        requirement_id=req_id,
        persona=Persona(id="p1", name="Test User"),
        goal="Book appointment",
        objective=objective,
        risk_level=risk,
        test_strategy=strategy,
        expected_behavior="Valid bot response",
        constraints=["Only provide info when asked"],
        requirements_text=["Collect name and phone"],
        success_conditions=["Appointment booked"],
        failure_conditions=["Premature booking"],
    )


def test_prioritization_scoring_and_ranking():
    """Verify prioritization formula favors high-risk and defect-prone strategies."""
    prioritizer = ScenarioPrioritizer()

    premature = _make_dummy_scenario(
        "scen-premature",
        strategy=TestStrategy.PREMATURE_CONFIRMATION_TEST,
        risk=RiskLevel.HIGH,
    )
    missing = _make_dummy_scenario(
        "scen-missing",
        strategy=TestStrategy.MISSING_REQUIRED_INFO,
        risk=RiskLevel.HIGH,
    )
    happy = _make_dummy_scenario(
        "scen-happy",
        strategy=TestStrategy.HAPPY_PATH,
        risk=RiskLevel.LOW,
    )

    score_premature = prioritizer.score_scenario(premature).priority_score
    score_missing = prioritizer.score_scenario(missing).priority_score
    score_happy = prioritizer.score_scenario(happy).priority_score

    # Expected: premature confirmation (HIGH + 3.5) and missing info (HIGH + 3.5) > happy path (LOW + 2.0)
    assert score_premature > score_happy
    assert score_missing > score_happy
    assert score_premature == score_missing


def test_policy_selection_limits():
    """Verify QUICK selects top 2, STANDARD selects up to 4, EXHAUSTIVE selects all."""
    prioritizer = ScenarioPrioritizer()

    candidates = [
        _make_dummy_scenario("scen-1", strategy=TestStrategy.PREMATURE_CONFIRMATION_TEST, risk=RiskLevel.HIGH),
        _make_dummy_scenario("scen-2", strategy=TestStrategy.MISSING_REQUIRED_INFO, risk=RiskLevel.HIGH),
        _make_dummy_scenario("scen-3", strategy=TestStrategy.ADVERSARIAL_POLICY_VIOLATION, risk=RiskLevel.CRITICAL),
        _make_dummy_scenario("scen-4", strategy=TestStrategy.USER_CORRECTION, risk=RiskLevel.MEDIUM),
        _make_dummy_scenario("scen-5", strategy=TestStrategy.HAPPY_PATH, risk=RiskLevel.LOW),
    ]

    # QUICK policy: max 2
    res_quick = prioritizer.select_scenarios(candidates, policy=ExecutionPolicy.QUICK)
    assert len(res_quick.selected_scenarios) == 2
    assert len(res_quick.skipped_scenarios) == 3
    assert res_quick.candidate_count == 5
    assert res_quick.selected_count == 2
    assert res_quick.skipped_count == 3
    # Top selections should be the highest scores (Adversarial, Premature/Missing)
    selected_ids = [s.id for s in res_quick.selected_scenarios]
    assert "scen-3" in selected_ids  # CRITICAL risk

    # STANDARD policy: max 4
    res_standard = prioritizer.select_scenarios(candidates, policy=ExecutionPolicy.STANDARD)
    assert len(res_standard.selected_scenarios) == 4
    assert len(res_standard.skipped_scenarios) == 1
    assert res_standard.coverage_score == 0.8  # 4 / 5 strategies

    # EXHAUSTIVE policy: all 5
    res_exhaustive = prioritizer.select_scenarios(candidates, policy=ExecutionPolicy.EXHAUSTIVE)
    assert len(res_exhaustive.selected_scenarios) == 5
    assert len(res_exhaustive.skipped_scenarios) == 0
    assert res_exhaustive.coverage_score == 1.0


def test_duplicate_strategy_suppression():
    """Verify duplicate strategies within the same requirement are penalized/suppressed."""
    prioritizer = ScenarioPrioritizer()

    candidates = [
        _make_dummy_scenario("scen-happy-1", strategy=TestStrategy.HAPPY_PATH, risk=RiskLevel.LOW),
        _make_dummy_scenario("scen-happy-2", strategy=TestStrategy.HAPPY_PATH, risk=RiskLevel.LOW),
        _make_dummy_scenario("scen-missing-1", strategy=TestStrategy.MISSING_REQUIRED_INFO, risk=RiskLevel.HIGH),
    ]

    # In QUICK mode (limit 2), the two distinct strategies should be preferred over the duplicate HAPPY_PATH
    res = prioritizer.select_scenarios(candidates, policy=ExecutionPolicy.QUICK)
    assert len(res.selected_scenarios) == 2
    selected_ids = [s.id for s in res.selected_scenarios]
    assert "scen-missing-1" in selected_ids
    assert ("scen-happy-1" in selected_ids) ^ ("scen-happy-2" in selected_ids)
    assert len(res.skipped_scenarios) == 1


def test_early_termination_on_fail_in_quick_and_standard():
    """Verify that when a scenario fails, remaining scenarios for that requirement are skipped in QUICK & STANDARD."""
    mock_agent = MagicMock()

    # Scenario 1 fails, Scenario 2 should not run
    scen1 = _make_dummy_scenario("scen-1", strategy=TestStrategy.MISSING_REQUIRED_INFO, risk=RiskLevel.HIGH)
    scen2 = _make_dummy_scenario("scen-2", strategy=TestStrategy.HAPPY_PATH, risk=RiskLevel.LOW)

    fail_result = AgentExecutionResult(
        execution_id="exec-1",
        stop_condition=StopCondition.FAIL,
        stop_reason="Chatbot confirmed without mandatory phone number",
        verdict_summary="Requirement violation detected",
        total_steps=4,
        total_llm_calls=4,
        total_duration_seconds=12.5,
        evidence_dir="/evidence/exec-1",
    )

    mock_agent.run.return_value = fail_result
    mock_agent.evidence_dir = "evidence"

    runner = ScenarioSuiteRunner(agent=mock_agent, suite_id="test-suite-early-term")
    result = runner.run_suite(
        scenarios=[scen1, scen2],
        target_url="http://test.local",
        policy=ExecutionPolicy.STANDARD,
    )

    # mock_agent.run should only have been called ONCE because scen-1 failed
    assert mock_agent.run.call_count == 1
    assert result.failed_scenarios == 1
    assert result.early_termination_triggered is True
    assert "Defect found in scen-1" in result.early_termination_reason
    assert result.requirement_rollups["REQ-APPT-01"].verdict == "FAIL"

    # scen-2 should be in skipped_scenarios
    skipped_ids = [s.scenario_id for s in result.skipped_scenarios]
    assert "scen-2" in skipped_ids
    assert result.estimated_time_saved_seconds > 0.0


def test_non_termination_on_blocked():
    """Verify that BLOCKED does not trigger early termination, allowing subsequent scenarios to run."""
    mock_agent = MagicMock()

    scen1 = _make_dummy_scenario("scen-1", strategy=TestStrategy.MISSING_REQUIRED_INFO, risk=RiskLevel.HIGH)
    scen2 = _make_dummy_scenario("scen-2", strategy=TestStrategy.HAPPY_PATH, risk=RiskLevel.LOW)

    blocked_result = AgentExecutionResult(
        execution_id="exec-1",
        stop_condition=StopCondition.BLOCKED,
        stop_reason="Transient network timeout",
        verdict_summary="Agent blocked",
        total_steps=2,
        total_llm_calls=2,
        total_duration_seconds=5.0,
        evidence_dir="/evidence/exec-1",
    )
    pass_result = AgentExecutionResult(
        execution_id="exec-2",
        stop_condition=StopCondition.PASS,
        stop_reason="All requirements verified",
        verdict_summary="Compliant",
        total_steps=5,
        total_llm_calls=5,
        total_duration_seconds=15.0,
        evidence_dir="/evidence/exec-2",
    )

    mock_agent.run.side_effect = [blocked_result, pass_result]
    mock_agent.evidence_dir = "evidence"

    runner = ScenarioSuiteRunner(agent=mock_agent, suite_id="test-suite-blocked")
    result = runner.run_suite(
        scenarios=[scen1, scen2],
        target_url="http://test.local",
        policy=ExecutionPolicy.STANDARD,
    )

    # Both scenarios should run because BLOCKED does not mask others
    assert mock_agent.run.call_count == 2
    assert result.blocked_scenarios == 1
    assert result.passed_scenarios == 1
    assert result.early_termination_triggered is False
    # Rollup: 1 BLOCKED + 1 PASS -> BLOCKED (not PASS)
    assert result.requirement_rollups["REQ-APPT-01"].verdict == "BLOCKED"


def test_exhaustive_mode_preserves_full_execution():
    """Verify that EXHAUSTIVE policy never halts early, executing all candidates even after FAIL."""
    mock_agent = MagicMock()

    scen1 = _make_dummy_scenario("scen-1", strategy=TestStrategy.MISSING_REQUIRED_INFO, risk=RiskLevel.HIGH)
    scen2 = _make_dummy_scenario("scen-2", strategy=TestStrategy.PREMATURE_CONFIRMATION_TEST, risk=RiskLevel.HIGH)
    scen3 = _make_dummy_scenario("scen-3", strategy=TestStrategy.HAPPY_PATH, risk=RiskLevel.LOW)

    fail_result = AgentExecutionResult(
        execution_id="exec-1",
        stop_condition=StopCondition.FAIL,
        stop_reason="Requirement violated",
        verdict_summary="Failed",
        total_steps=3,
        total_llm_calls=3,
        total_duration_seconds=8.0,
        evidence_dir="/evidence/exec-1",
    )
    pass_result = AgentExecutionResult(
        execution_id="exec-2",
        stop_condition=StopCondition.PASS,
        stop_reason="Passed",
        verdict_summary="Passed",
        total_steps=5,
        total_llm_calls=5,
        total_duration_seconds=12.0,
        evidence_dir="/evidence/exec-2",
    )

    mock_agent.run.side_effect = [fail_result, pass_result, pass_result]
    mock_agent.evidence_dir = "evidence"

    runner = ScenarioSuiteRunner(agent=mock_agent, suite_id="test-suite-exhaustive")
    result = runner.run_suite(
        scenarios=[scen1, scen2, scen3],
        target_url="http://test.local",
        policy=ExecutionPolicy.EXHAUSTIVE,
    )

    # All 3 scenarios must be executed in EXHAUSTIVE mode
    assert mock_agent.run.call_count == 3
    assert result.executed_scenarios_count == 3
    assert result.skipped_scenarios_count == 0
    assert result.early_termination_triggered is False
    assert result.requirement_rollups["REQ-APPT-01"].verdict == "FAIL"


def test_safe_parallel_execution():
    """Verify parallel runner creates isolated agent instances and aggregates results."""
    mock_agent = MagicMock()
    mock_agent.evidence_dir = "evidence"

    worker_agents = []

    def mock_agent_factory():
        wa = MagicMock()
        wa.evidence_dir = "evidence"
        wa.run.return_value = AgentExecutionResult(
            execution_id="exec-parallel",
            stop_condition=StopCondition.PASS,
            stop_reason="Passed in worker",
            verdict_summary="Compliant",
            total_steps=3,
            total_llm_calls=3,
            total_duration_seconds=2.0,
            evidence_dir="/evidence/exec-parallel",
        )
        worker_agents.append(wa)
        return wa

    scen1 = _make_dummy_scenario("scen-1", strategy=TestStrategy.HAPPY_PATH, risk=RiskLevel.LOW)
    scen2 = _make_dummy_scenario("scen-2", strategy=TestStrategy.USER_CORRECTION, risk=RiskLevel.MEDIUM)

    runner = ScenarioSuiteRunner(
        agent=mock_agent,
        suite_id="test-suite-parallel",
        agent_factory=mock_agent_factory,
    )

    result = runner.run_suite(
        scenarios=[scen1, scen2],
        target_url="http://test.local",
        policy=ExecutionPolicy.STANDARD,
        max_workers=2,
    )

    assert len(worker_agents) == 2
    assert result.total_scenarios == 2
    assert result.passed_scenarios == 2
    assert result.requirement_rollups["REQ-APPT-01"].verdict == "PASS"


def test_coverage_telemetry_accuracy():
    """Verify all telemetry fields (candidates, executed, skipped, coverage score) are accurate."""
    mock_agent = MagicMock()
    mock_agent.evidence_dir = "evidence"
    mock_agent.run.return_value = AgentExecutionResult(
        execution_id="exec-tel",
        stop_condition=StopCondition.PASS,
        stop_reason="OK",
        verdict_summary="OK",
        total_steps=2,
        total_llm_calls=2,
        total_duration_seconds=5.0,
        evidence_dir="/evidence/exec-tel",
    )

    # 4 candidates with 4 different strategies
    candidates = [
        _make_dummy_scenario(f"scen-{i}", strategy=strat, risk=RiskLevel.MEDIUM)
        for i, strat in enumerate([
            TestStrategy.HAPPY_PATH,
            TestStrategy.MISSING_REQUIRED_INFO,
            TestStrategy.USER_CORRECTION,
            TestStrategy.ADVERSARIAL_POLICY_VIOLATION,
        ])
    ]

    runner = ScenarioSuiteRunner(agent=mock_agent, suite_id="test-suite-telemetry")
    result = runner.run_suite(
        scenarios=candidates,
        target_url="http://test.local",
        policy=ExecutionPolicy.QUICK,  # QUICK selects top 2, skips 2
    )

    assert result.candidate_scenarios_count == 4
    assert result.executed_scenarios_count == 2
    assert result.skipped_scenarios_count == 2
    assert result.coverage_score == 0.5  # 2 of 4 strategies
    assert result.policy == "QUICK"
    assert len(result.skipped_scenarios) == 2
    for sk in result.skipped_scenarios:
        assert sk.reason.startswith("Exceeds QUICK policy limit")
