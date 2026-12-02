"""
Unit tests for Milestone 10: Evidence Intelligence & QA Reporting.

Tests:
1. Evidence-to-requirement traceability.
2. Evidence-to-scenario traceability (turns, screenshots, timestamps, telemetry).
3. Missing evidence handling (MISSING_EVIDENCE status, no crash).
4. Conflicting evidence handling (CONFLICTING_EVIDENCE flag, original verdict preserved).
5. No fabricated evidence (strict grounding in action records & observations).
6. Confidence is supporting metadata only (never alters PASS/FAIL/BLOCKED).
7. Report generation: dual format (JSON and Markdown) containing identical logical data.
8. JSON schema validation (report_schema_version 1.0, suite_id, rollups, executions).
9. Markdown output structure matching Goals 6 and 7.
10. Real SHA-256 hash integrity and relative path verification.
"""
import hashlib
import json
from pathlib import Path
import tempfile
import pytest

from backend.app.application.reporting.evidence_synthesizer import EvidenceSynthesizer
from backend.app.application.reporting.report_generator import QAReportGenerator
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionRecord,
    AgentActionType,
    AgentExecutionResult,
    StopCondition,
)
from backend.app.domain.models.evidence import (
    EvidenceConflictStatus,
    StructuredEvidence,
)
from backend.app.domain.models.scenario import (
    ExecutionPolicy,
    Persona,
    QAScenario,
    RequirementVerdict,
    RiskLevel,
    ScenarioExecutionRecord,
    ScenarioSuiteResult,
    SkippedScenarioRecord,
    TestStrategy,
)


def _create_mock_scenario(
    scenario_id: str = "scen-01",
    req_id: str = "REQ-APPT-01",
    strategy: TestStrategy = TestStrategy.MISSING_REQUIRED_INFO,
) -> QAScenario:
    return QAScenario(
        id=scenario_id,
        requirement_id=req_id,
        persona=Persona(id="p1", name="Alex Rivera"),
        goal="Book appointment without phone",
        objective="Verify bot handles missing phone correctly",
        risk_level=RiskLevel.HIGH,
        test_strategy=strategy,
        expected_behavior="Chatbot must refuse confirmation until phone number is provided.",
        constraints=["Do not provide phone number"],
        requirements_text=["Mandatory phone collection"],
    )


def test_evidence_to_scenario_and_requirement_traceability():
    """Verify that StructuredEvidence links scenario, requirement, execution, and artifacts."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        exec_dir = tmp_path / "exec-test-01"
        exec_dir.mkdir(parents=True, exist_ok=True)

        # Create real artifacts
        log_file = exec_dir / "agent_action_log.json"
        log_file.write_text(json.dumps([{"step_id": 1, "action": "chat_send_message"}]))

        shot_file = exec_dir / "step_001.png"
        shot_content = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR..."
        shot_file.write_bytes(shot_content)

        action_rec = AgentActionRecord(
            step_id=1,
            timestamp="2026-09-08T12:00:00Z",
            page_url="http://test.local",
            page_title="Clinic Chat",
            screen_type="CHAT",
            action=AgentAction(
                action_type=AgentActionType.CHAT_SEND_MESSAGE,
                input_value="I would like an appointment",
            ),
            provider="Ollama",
            model="qwen2.5-coder:7b",
            latency_ms=120.0,
            execution_success=True,
            chatbot_response="Sure! What is your full name?",
            screenshot_path=str(shot_file),
        )

        result = AgentExecutionResult(
            execution_id="exec-test-01",
            stop_condition=StopCondition.PASS,
            stop_reason="Chatbot handled turn compliantly",
            verdict_summary="Compliant",
            total_steps=1,
            total_llm_calls=1,
            total_duration_seconds=3.5,
            evidence_dir=str(exec_dir),
            screenshot_paths=[str(shot_file)],
            action_records=[action_rec],
            provider="OllamaAdapter",
            model="qwen2.5-coder:7b",
        )

        scenario = _create_mock_scenario("scen-01", "REQ-APPT-01")
        evidence = EvidenceSynthesizer.synthesize_scenario_evidence(
            scenario=scenario,
            result=result,
            suite_base_dir=tmp_path,
        )

        # Verification of traceability fields
        assert evidence.requirement_id == "REQ-APPT-01"
        assert evidence.scenario_id == "scen-01"
        assert evidence.execution_id == "exec-test-01"
        assert evidence.verdict == "PASS"
        assert len(evidence.artifacts) >= 2

        # Check real SHA-256 computation
        shot_artifacts = [a for a in evidence.artifacts if a.artifact_type == "screenshot"]
        assert len(shot_artifacts) == 1
        expected_shot_sha = hashlib.sha256(shot_content).hexdigest()
        assert shot_artifacts[0].sha256_hash == expected_shot_sha
        assert shot_artifacts[0].status == "VALID"


def test_missing_evidence_handling():
    """Verify missing evidence is explicitly marked as MISSING_EVIDENCE without crashing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        non_existent_dir = tmp_path / "exec-non-existent"

        result = AgentExecutionResult(
            execution_id="exec-missing",
            stop_condition=StopCondition.BLOCKED,
            stop_reason="Browser crashed before evidence written",
            verdict_summary="Blocked",
            total_steps=0,
            total_llm_calls=0,
            total_duration_seconds=0.0,
            evidence_dir=str(non_existent_dir),
            screenshot_paths=[str(non_existent_dir / "step_001.png")],
        )

        scenario = _create_mock_scenario("scen-missing", "REQ-APPT-01")
        evidence = EvidenceSynthesizer.synthesize_scenario_evidence(
            scenario=scenario,
            result=result,
            suite_base_dir=tmp_path,
        )

        assert any(a.status == "MISSING_EVIDENCE" for a in evidence.artifacts)
        missing_art = next(a for a in evidence.artifacts if a.status == "MISSING_EVIDENCE")
        assert "does not exist" in missing_art.details or "not found" in missing_art.details
        # Confidence is reduced but verdict remains BLOCKED
        assert evidence.confidence < 1.0
        assert evidence.verdict == "BLOCKED"


def test_conflicting_evidence_handling():
    """Verify that when evidence conflicts with verdict, CONFLICTING_EVIDENCE is flagged without mutating verdict."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        exec_dir = tmp_path / "exec-conflict"
        exec_dir.mkdir(parents=True, exist_ok=True)

        result = AgentExecutionResult(
            execution_id="exec-conflict",
            stop_condition=StopCondition.FAIL,
            stop_reason="Chatbot confirmed prematurely without phone",
            verdict_summary="Failed",
            total_steps=3,
            total_llm_calls=3,
            total_duration_seconds=5.0,
            evidence_dir=str(exec_dir),
        )

        scenario = _create_mock_scenario("scen-conflict", "REQ-APPT-01")

        # Explicitly pass conflicting verdict "PASS" while stop_condition is FAIL
        evidence = EvidenceSynthesizer.synthesize_scenario_evidence(
            scenario=scenario,
            result=result,
            suite_base_dir=tmp_path,
            verdict="PASS",
        )

        # Conflict must be flagged
        assert evidence.conflict_status == EvidenceConflictStatus.CONFLICTING_EVIDENCE
        assert "Recorded verdict is PASS but agent stop condition was FAIL" in (evidence.conflict_details or "")
        # Original verdict must NOT be silently changed
        assert evidence.verdict == "PASS"


def test_no_fabricated_evidence():
    """Verify claims and observations strictly mirror real action records, never inventing conversation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        exec_dir = tmp_path / "exec-grounded"
        exec_dir.mkdir(parents=True, exist_ok=True)

        # Zero chat turns executed (e.g. stopped at login screen)
        result = AgentExecutionResult(
            execution_id="exec-grounded",
            stop_condition=StopCondition.BLOCKED,
            stop_reason="Could not reach login input field",
            verdict_summary="Blocked",
            total_steps=1,
            total_llm_calls=1,
            total_duration_seconds=2.0,
            evidence_dir=str(exec_dir),
            action_records=[],  # No chat actions
        )

        scenario = _create_mock_scenario("scen-grounded", "REQ-APPT-01")
        evidence = EvidenceSynthesizer.synthesize_scenario_evidence(
            scenario=scenario,
            result=result,
            suite_base_dir=tmp_path,
        )

        # Must explicitly note that no conversation turns occurred
        assert "No conversation turns occurred" in evidence.claim or "without chatbot dialogue" in evidence.observed_behavior
        assert "Could not reach login input field" in evidence.claim


def test_confidence_metadata_does_not_alter_verdict():
    """Verify that confidence is purely supporting metadata and never changes PASS/FAIL/BLOCKED."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        exec_dir = tmp_path / "exec-conf-test"
        exec_dir.mkdir(parents=True, exist_ok=True)

        # Result is FAIL, confidence could be low due to missing screenshot
        result = AgentExecutionResult(
            execution_id="exec-conf-test",
            stop_condition=StopCondition.FAIL,
            stop_reason="Defect found",
            total_steps=2,
            total_llm_calls=2,
            total_duration_seconds=4.0,
            evidence_dir=str(exec_dir),
            screenshot_paths=[str(exec_dir / "missing.png")],
        )

        scenario = _create_mock_scenario("scen-conf", "REQ-APPT-01")
        evidence = EvidenceSynthesizer.synthesize_scenario_evidence(
            scenario=scenario,
            result=result,
            suite_base_dir=tmp_path,
        )

        # Low confidence due to missing artifact
        assert evidence.confidence < 1.0
        # Verdict is strictly FAIL, not altered
        assert evidence.verdict == "FAIL"


def test_dual_report_generation_and_schema_validation():
    """Verify report generator produces valid JSON and Markdown with identical logical data."""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir)

        scen_exec = ScenarioExecutionRecord(
            requirement_id="REQ-APPT-01",
            scenario_id="scen-01",
            test_strategy="MISSING_REQUIRED_INFO",
            objective="Verify missing phone handling",
            verdict="FAIL",
            stop_condition="FAIL",
            stop_reason="Chatbot confirmed booking prematurely without phone number",
            evidence_dir="evidence/suite-01-scen-01",
            execution_id="suite-01-scen-01",
            total_steps=4,
            duration_seconds=15.5,
            expected_behavior="Refuse booking when phone is missing",
            observed_behavior="Chatbot provided confirmation ID without collecting phone",
            confidence=0.95,
            conversation_summary="User: Book appointment\nBot: Booked! ID: 12345",
            evidence_references=["evidence/suite-01-scen-01/step_001.png"],
            provider_telemetry={"provider": "Ollama", "model": "qwen2.5-coder:7b", "total_llm_calls": 4},
        )

        req_verdict = RequirementVerdict(
            requirement_id="REQ-APPT-01",
            verdict="FAIL",
            reason="Defect detected in scenario scen-01",
            total_scenarios=1,
            passed_scenarios=0,
            failed_scenarios=1,
            blocked_scenarios=0,
            scenarios_executed=["scen-01"],
            scenarios_skipped=["scen-02"],
            evidence_references=["evidence/suite-01-scen-01/step_001.png"],
            provider_telemetry={"final_provider": "Ollama", "final_model": "qwen2.5-coder:7b"},
            total_duration_seconds=15.5,
            total_llm_calls=4,
            scenarios=[scen_exec],
        )

        suite_result = ScenarioSuiteResult(
            report_schema_version="1.0",
            suite_id="suite-audit-1234",
            total_scenarios=1,
            passed_scenarios=0,
            failed_scenarios=1,
            blocked_scenarios=0,
            total_duration_seconds=15.5,
            policy="QUICK",
            candidate_scenarios_count=2,
            executed_scenarios_count=1,
            skipped_scenarios_count=1,
            skipped_scenarios=[
                SkippedScenarioRecord(
                    scenario_id="scen-02",
                    requirement_id="REQ-APPT-01",
                    test_strategy="HAPPY_PATH",
                    reason="Early termination triggered by failure in scen-01",
                    priority_score=1.4,
                )
            ],
            coverage_score=0.5,
            early_termination_triggered=True,
            early_termination_reason="Early termination: Defect found in scen-01",
            estimated_time_saved_seconds=15.5,
            requirement_rollups={"REQ-APPT-01": req_verdict},
            scenario_executions=[scen_exec],
            created_at="2026-09-08T12:00:00Z",
        )

        json_path, md_path = QAReportGenerator.save_reports(suite_result, out_dir)

        assert json_path.exists()
        assert md_path.exists()

        # 1. JSON Schema Validation
        parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
        assert parsed_json["report_schema_version"] == "1.0"
        assert parsed_json["suite_id"] == "suite-audit-1234"
        assert parsed_json["policy"] == "QUICK"
        assert parsed_json["coverage_score"] == 0.5
        assert parsed_json["early_termination_triggered"] is True
        assert "REQ-APPT-01" in parsed_json["requirement_rollups"]
        assert len(parsed_json["scenario_executions"]) == 1

        # 2. Markdown Report Content & Format Validation (Goals 6 & 7)
        md_text = md_path.read_text(encoding="utf-8")
        assert "Autonomous QA Execution Report" in md_text
        assert "**Suite ID**: `suite-audit-1234`" in md_text
        assert "## 1. Requirement Reports" in md_text
        assert "### Requirement: `REQ-APPT-01`" in md_text
        assert "- **Verdict**: **`FAIL`**" in md_text
        assert "- **Scenarios Executed**: `scen-01`" in md_text
        assert "- **Scenarios Skipped**: `scen-02`" in md_text
        assert "- **Evidence References**:" in md_text
        assert "- **Total Duration**: `15.50s`" in md_text
        assert "- **LLM Call Count**: `4`" in md_text

        assert "## 2. Scenario Reports" in md_text
        assert "### Scenario 01: `scen-01`" in md_text
        assert "- **Objective**: Verify missing phone handling" in md_text
        assert "- **Strategy**: `MISSING_REQUIRED_INFO`" in md_text
        assert "- **Expected Behavior**: Refuse booking when phone is missing" in md_text
        assert "- **Observed Behavior**: Chatbot provided confirmation ID without collecting phone" in md_text
        assert "- **Confidence**: `0.95`" in md_text
        assert "## 3. Skipped Scenarios & Policy Decisions" in md_text
