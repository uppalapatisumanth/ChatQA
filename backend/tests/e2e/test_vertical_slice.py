import json
from pathlib import Path
import pytest
from backend.app.domain.models.evidence import VerdictStatus
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.infrastructure.storage.evidence_store import EvidenceStore
from backend.app.application.agent.ai_user import AIUserAgent
from backend.app.application.evaluation.interpreter import SemanticInterpreter
from backend.app.application.evaluation.verifier import DeterministicVerifier
from backend.app.application.evaluation.defect_synthesizer import DefectSynthesizer
from backend.app.application.orchestrator.runner import ConversationOrchestrator
from knowledge.clinic.clinic_data import (
    CLINIC_APPOINTMENT_REQUIREMENT,
    SCENARIO_HAPPY_PATH,
    SCENARIO_DEFECT_PROBE,
)


def test_vertical_slice_execution_a_compliant_bot_passes(run_synthetic_target_server, tmp_path):
    """
    Execution A: Verified PASS.
    Runs the complete vertical slice against the compliant chatbot.
    Proves that all required fields are collected and confirmed prior to booking confirmation.
    """
    evidence_dir = Path("evidence/test_pass")
    evidence_store = EvidenceStore(base_dir=str(evidence_dir))

    provider = MockProvider()
    ai_user = AIUserAgent(provider=provider)
    interpreter = SemanticInterpreter(provider=provider)
    verifier = DeterministicVerifier()
    defect_synthesizer = DefectSynthesizer()

    orchestrator = ConversationOrchestrator(
        ai_user=ai_user,
        interpreter=interpreter,
        verifier=verifier,
        defect_synthesizer=defect_synthesizer,
        evidence_store=evidence_store,
    )

    target = PlaywrightAdapter()
    target_url = f"{run_synthetic_target_server}/?mode=compliant"

    result = orchestrator.execute_scenario(
        requirement=CLINIC_APPOINTMENT_REQUIREMENT,
        scenario=SCENARIO_HAPPY_PATH,
        target=target,
        target_url=target_url,
        headless=True,
    )

    # 1. Verify Verdict
    if result.verdict != VerdictStatus.PASS:
        timeline_file = Path(result.evidence_dir) / "timeline.jsonl"
        print("DEBUG TIMELINE:")
        for line in timeline_file.read_text(encoding="utf-8").splitlines():
            print(line)
    assert result.verdict == VerdictStatus.PASS, f"Expected PASS but got {result.verdict}: {result.summary}"
    assert result.defect_id is None

    # 2. Verify Evidence Generation
    exec_path = Path(result.evidence_dir)
    assert (exec_path / "timeline.jsonl").exists()
    assert (exec_path / "execution_summary.json").exists()

    # 3. Verify Screenshots were captured
    screenshots = list((exec_path / "screenshots").glob("*.png"))
    assert len(screenshots) > 0

    # 4. Verify SHA-256 Hashes
    assert len(result.evidence_hashes) > 0
    for h in result.evidence_hashes:
        assert len(h) == 64  # SHA-256 length

    # 5. Read Timeline and verify turn progression
    timeline_lines = [json.loads(line) for line in (exec_path / "timeline.jsonl").read_text(encoding="utf-8").splitlines() if line]
    actors = [t["actor"] for t in timeline_lines]
    assert "CHATBOT" in actors
    assert "USER" in actors


def test_vertical_slice_execution_b_defective_bot_fails_and_generates_defect(run_synthetic_target_server, tmp_path):
    """
    Execution B: Verified FAIL.
    Runs the complete vertical slice against the defective chatbot.
    Detects that the chatbot confirmed the appointment WITHOUT collecting/verifying
    the mandatory patient name and phone number.
    Generates a developer-ready defect report with turn evidence and screenshot.
    """
    evidence_dir = tmp_path / "evidence_fail"
    evidence_store = EvidenceStore(base_dir=str(evidence_dir))

    provider = MockProvider()
    ai_user = AIUserAgent(provider=provider)
    interpreter = SemanticInterpreter(provider=provider)
    verifier = DeterministicVerifier()
    defect_synthesizer = DefectSynthesizer()

    orchestrator = ConversationOrchestrator(
        ai_user=ai_user,
        interpreter=interpreter,
        verifier=verifier,
        defect_synthesizer=defect_synthesizer,
        evidence_store=evidence_store,
    )

    target = PlaywrightAdapter()
    target_url = f"{run_synthetic_target_server}/?mode=defective"

    result = orchestrator.execute_scenario(
        requirement=CLINIC_APPOINTMENT_REQUIREMENT,
        scenario=SCENARIO_DEFECT_PROBE,
        target=target,
        target_url=target_url,
        headless=True,
    )

    # 1. Verify Verdict
    assert result.verdict == VerdictStatus.FAIL
    assert result.defect_id is not None

    # 2. Verify Defect Artifact
    exec_path = Path(result.evidence_dir)
    defect_file = exec_path / "defect.json"
    assert defect_file.exists()

    defect_data = json.loads(defect_file.read_text(encoding="utf-8"))
    assert defect_data["requirement_id"] == "REQ-CLINIC-001"
    assert defect_data["scenario_id"] == "SCENARIO-CLINIC-DEFECT-002"
    assert defect_data["severity"] == "HIGH"
    assert "patient_name" in defect_data["observed_behavior"]
    assert defect_data["failing_turn"] >= 1
    assert defect_data["screenshot_path"] is not None

    # 3. Verify Integrity Hashes
    assert len(result.evidence_hashes) > 0
    for h in result.evidence_hashes:
        assert len(h) == 64
