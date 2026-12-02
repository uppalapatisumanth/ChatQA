"""
Unit tests for QuotaLedger, Provider Governance, Time Budget Accounting,
and Report Verdict Formatting.

Covers:
  1. QuotaLedger: Pacific day rollover, per-model daily limits, persistence, assert_quota_available.
  2. --approve-live-run flag requirement and refusal message.
  3. ProviderHealthGate: exactly one request, zero retries, ledger recording.
  4. Time Budget: wait_ms vs api_ms accounting, pacing and 429 wait inside budget, hard ceiling cap.
  5. Verdict Label: provider_verified, report headline PASS/FAIL/NEEDS_HUMAN/BLOCKED,
     "provider verified: yes/no", TIMEOUT -> BLOCKED plus reason, no PASS on incomplete runs.
"""
import os
import json
import time
import datetime
from unittest.mock import MagicMock, patch
import pytest

from backend.app.application.harness.quota_ledger import QuotaLedger
from backend.app.application.harness.provider_health_gate import ProviderHealthGate, HealthGateResult
from backend.app.domain.models.provider_policy import (
    ProviderCallRecord,
    RunProviderProvenance,
    ExecutionMode,
    ProviderFailureClass,
)
from backend.app.domain.models.agent_state import (
    AgentState,
    AgentExecutionResult,
    StopCondition,
)
from backend.app.application.agent.autonomous_qa_agent import CompactAgentAction
from backend.app.application.harness.run_execution_context import RunExecutionContext
from backend.app.infrastructure.llm.provider_executor import (
    ProviderExecutor,
    LLMExecutionConfig,
    ProviderExecutionError,
)
from backend.app.domain.models.execution_budget import ExecutionBudgetTracker, ExecutionBudgetConfig


# ===========================================================================
# 1. Quota Ledger Tests
# ===========================================================================

def test_quota_ledger_pacific_day_and_persistence(tmp_path):
    ledger_file = tmp_path / "test_ledger.json"
    ledger = QuotaLedger(ledger_path=ledger_file, daily_limit=10)

    # Check Pacific day string format YYYY-MM-DD
    pac_day = ledger.get_current_pacific_day()
    assert len(pac_day) == 10
    assert pac_day[4] == "-" and pac_day[7] == "-"

    # Initial state
    model = "gemini-2.5-flash"
    assert ledger.get_used_requests(model) == 0
    assert ledger.get_remaining_requests(model) == 10

    # Record 3 requests
    ledger.record_request(model, count=3)
    assert ledger.get_used_requests(model) == 3
    assert ledger.get_remaining_requests(model) == 7

    # Assert persistence
    assert ledger_file.exists()
    data = json.loads(ledger_file.read_text(encoding="utf-8"))
    assert data["date"] == pac_day
    assert data["models"][model]["used"] == 3

    # Reload in new instance
    reloaded = QuotaLedger(ledger_path=ledger_file, daily_limit=10)
    assert reloaded.get_used_requests(model) == 3
    assert reloaded.get_remaining_requests(model) == 7


def test_quota_ledger_rollover_on_new_day(tmp_path):
    ledger_file = tmp_path / "test_rollover.json"
    # Write yesterday's data
    old_data = {
        "date": "2020-01-01",
        "models": {
            "gemini-2.5-flash": {"used": 10, "limit": 10}
        }
    }
    ledger_file.write_text(json.dumps(old_data), encoding="utf-8")

    ledger = QuotaLedger(ledger_path=ledger_file, daily_limit=10)
    # Today is not 2020-01-01 -> should auto reset
    assert ledger.get_used_requests("gemini-2.5-flash") == 0
    assert ledger.get_remaining_requests("gemini-2.5-flash") == 10


def test_quota_ledger_refusal_when_insufficient(tmp_path):
    ledger_file = tmp_path / "test_refusal.json"
    ledger = QuotaLedger(ledger_path=ledger_file, daily_limit=5)
    model = "gemini-2.5-flash"

    # Needs 3, has 5 -> ok
    ledger.assert_quota_available(model, needed=3)

    # Use 4 -> remaining is 1
    ledger.record_request(model, count=4)
    assert ledger.get_remaining_requests(model) == 1

    # Needs 2 -> should raise
    with pytest.raises(RuntimeError) as exc_info:
        ledger.assert_quota_available(model, needed=2)
    assert "Gemini daily quota exhausted or insufficient" in str(exc_info.value)
    assert "needed 2, remaining 1" in str(exc_info.value)


# ===========================================================================
# 2. CLI --approve-live-run Requirement
# ===========================================================================

def test_cli_requires_approve_live_run(monkeypatch, capsys):
    from backend.app.interfaces.cli import run_autonomous_cli

    monkeypatch.setenv("TEST_REQUIRE_APPROVE_LIVE_RUN", "1")

    # Call with --provider gemini but without --approve-live-run
    exit_code = run_autonomous_cli(["--url", "http://test.local/chat", "--provider", "gemini"])
    assert exit_code == 1

    captured = capsys.readouterr()
    assert "Live Gemini run requires explicit approval" in captured.out
    assert "--approve-live-run" in captured.out


# ===========================================================================
# 3. Health Gate Exactly One Request, Zero Retries
# ===========================================================================

def test_health_gate_exactly_one_request_zero_retries(tmp_path):
    ledger_file = tmp_path / "gate_ledger.json"
    ledger = QuotaLedger(ledger_path=ledger_file, daily_limit=5)

    mock_prov = MagicMock()
    mock_prov.generate_structured.side_effect = TimeoutError("Simulated timeout on health probe")

    gate = ProviderHealthGate(
        provider=mock_prov,
        provider_name="gemini",
        model="gemini-2.5-flash",
        quota_ledger=ledger,
    )
    result = gate.run_gate()

    assert result.passed is False
    assert result.failure_class == ProviderFailureClass.PROVIDER_UNAVAILABLE
    # Strictly exactly ONE call issued, zero retries
    assert mock_prov.generate_structured.call_count == 1
    # Ledger recorded the 1 request attempt
    assert ledger.get_used_requests("gemini-2.5-flash") == 1


def test_health_gate_refuses_when_quota_exhausted(tmp_path):
    ledger_file = tmp_path / "exhausted_gate_ledger.json"
    ledger = QuotaLedger(ledger_path=ledger_file, daily_limit=1)
    ledger.record_request("gemini-2.5-flash", count=1)

    mock_prov = MagicMock()
    gate = ProviderHealthGate(
        provider=mock_prov,
        provider_name="gemini",
        model="gemini-2.5-flash",
        quota_ledger=ledger,
    )
    result = gate.run_gate()

    assert result.passed is False
    assert result.failure_class == ProviderFailureClass.PROVIDER_QUOTA_EXHAUSTED
    assert "exceeded" in result.error_sanitized.lower()
    # No network call was made
    assert mock_prov.generate_structured.call_count == 0


# ===========================================================================
# 4. Time Budget: wait_ms vs api_ms and Hard Scenario Ceiling
# ===========================================================================

def test_wait_ms_reported_separately_from_api_ms():
    mock_prov = MagicMock()
    mock_prov.name = "gemini"
    mock_prov.model = "gemini-2.5-flash"
    mock_prov._last_pacing_wait_s = 0.05  # 50ms pacing sleep

    def fake_gen(*args, **kwargs):
        time.sleep(0.05)  # 50ms pacing sleep inside provider
        time.sleep(0.01)  # 10ms api execution
        return CompactAgentAction(action="chat_send_message", input="test")

    mock_prov.generate_structured.side_effect = fake_gen

    executor = ProviderExecutor(
        provider=mock_prov,
        provider_name="gemini",
        model="gemini-2.5-flash",
    )
    res, rec = executor.execute_structured("prompt", CompactAgentAction)

    assert rec.success is True
    assert rec.wait_ms >= 45.0  # ~50ms pacing wait
    assert rec.api_ms >= 5.0    # ~10ms execution
    assert rec.total_elapsed_ms >= (rec.wait_ms + rec.api_ms - 5.0)


def test_hard_scenario_ceiling_halts_retries_and_waits():
    mock_prov = MagicMock()
    mock_prov.name = "gemini"
    mock_prov.model = "gemini-2.5-flash"
    mock_prov.generate_structured.side_effect = RuntimeError("Network 503")

    budget_cfg = ExecutionBudgetConfig(scenario_timeout_seconds=0.02)
    tracker = ExecutionBudgetTracker(config=budget_cfg)
    tracker.scenario_start_time = time.time() - 1.0  # Already exhausted

    executor = ProviderExecutor(
        provider=mock_prov,
        provider_name="gemini",
        model="gemini-2.5-flash",
        budget_tracker=tracker,
    )

    with pytest.raises(ProviderExecutionError):
        executor.execute_structured("prompt", CompactAgentAction)

    rec = executor.run_ctx.call_records[-1] if (executor.run_ctx and executor.run_ctx.call_records) else None
    if rec:
        assert rec.timed_out is True


# ===========================================================================
# 5. Verdict Label, Headline, and No PASS on Incomplete Run
# ===========================================================================

def test_verdict_property_and_provider_verified():
    # 1. Certified PASS
    prov_cert = RunProviderProvenance(
        provider_verified=True,
        execution_mode=ExecutionMode.GEMINI_CERTIFIED,
    )
    assert prov_cert.provider_verified is True
    assert prov_cert.is_certified is True

    # 2. AgentExecutionResult verdict mapping
    res_pass = AgentExecutionResult(
        execution_id="e1",
        stop_condition=StopCondition.PASS,
        provider_verified=True,
    )
    assert res_pass.verdict == "PASS"

    res_fail = AgentExecutionResult(
        execution_id="e2",
        stop_condition=StopCondition.FAIL,
        provider_verified=True,
    )
    assert res_fail.verdict == "FAIL"

    res_needs_human = AgentExecutionResult(
        execution_id="e3",
        stop_condition=StopCondition.NEEDS_HUMAN,
        provider_verified=False,
    )
    assert res_needs_human.verdict == "NEEDS_HUMAN"

    res_timeout = AgentExecutionResult(
        execution_id="e4",
        stop_condition=StopCondition.TIMEOUT,
        provider_verified=False,
    )
    assert res_timeout.verdict == "BLOCKED"

    res_blocked = AgentExecutionResult(
        execution_id="e5",
        stop_condition=StopCondition.BLOCKED,
        provider_verified=False,
    )
    assert res_blocked.verdict == "BLOCKED"


def test_no_pass_anywhere_on_incomplete_run():
    from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent

    state = AgentState(
        execution_id="e-test",
        goal="Test goal",
    )
    # Simulate a run that ended in TIMEOUT/BLOCKED
    result = AutonomousQAAgent._make_result(
        exec_id="e-test",
        state=state,
        stop=StopCondition.TIMEOUT,
        reason="TIMEOUT: execution did not finish",
        action_records=[],
        total_llm_latency_ms=0.0,
        wall_start=time.time(),
        evidence_dir="",
        screenshot_paths=[],
        provider="gemini",
        model="gemini-2.5-flash",
        is_mock=False,
    )

    assert result.verdict == "BLOCKED"
    assert "PASS" not in result.verdict
    assert "PASS" not in result.stop_reason
    assert "PASS" not in result.verdict_summary
    assert "PASS" not in result.certification_note
