import json
from pathlib import Path
from typing import Tuple
import pytest
from backend.app.domain.models.evidence import VerdictStatus
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.storage.evidence_store import EvidenceStore
from backend.app.application.agent.ai_user import AIUserAgent
from backend.app.application.evaluation.interpreter import SemanticInterpreter
from backend.app.application.evaluation.verifier import DeterministicVerifier
from backend.app.application.evaluation.defect_synthesizer import DefectSynthesizer
from backend.app.application.navigation.candidate_ranker import ElementCandidateRanker
from backend.app.application.navigation.readiness_detector import ChatbotReadinessDetector
from backend.app.application.navigation.chatbot_discovery import ChatbotDiscoveryAgent
from backend.app.application.navigation.recovery import NavigationRecoveryEngine
from backend.app.application.navigation.agent import NavigationAgent
from backend.app.application.navigation.orchestrator import NavigationOrchestrator
from backend.app.application.orchestrator.runner import ConversationOrchestrator
from knowledge.clinic.clinic_data import (
    CLINIC_APPOINTMENT_REQUIREMENT,
    SCENARIO_HAPPY_PATH,
)


def _build_orchestrator(evidence_dir: Path) -> Tuple:
    evidence_store = EvidenceStore(base_dir=str(evidence_dir))
    provider = MockProvider()

    page_observer = PageObserver()
    ranker = ElementCandidateRanker()
    readiness_detector = ChatbotReadinessDetector()
    discovery_agent = ChatbotDiscoveryAgent()
    recovery_engine = NavigationRecoveryEngine(ranker=ranker)

    nav_agent = NavigationAgent(
        provider=provider,
        ranker=ranker,
        readiness_detector=readiness_detector,
        discovery_agent=discovery_agent,
    )
    nav_orchestrator = NavigationOrchestrator(
        observer=page_observer,
        agent=nav_agent,
        readiness_detector=readiness_detector,
        recovery_engine=recovery_engine,
    )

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
        navigation_orchestrator=nav_orchestrator,
    )
    return orchestrator, evidence_store


@pytest.mark.live
def test_autonomous_navigation_and_qa_variant_a(run_synthetic_target_server, tmp_path):
    """
    Test autonomous multi-screen flow with Variant A ('Chat' button):
    URL -> /login -> /dashboard -> /support -> discover Chat launcher -> CHATBOT_READY -> QA pass.
    """
    evidence_dir = tmp_path / "nav_evidence_var_a"
    orchestrator, _ = _build_orchestrator(evidence_dir)

    target = PlaywrightAdapter()
    start_url = f"{run_synthetic_target_server}/login?variant=A&mode=compliant"

    result = orchestrator.execute_scenario(
        requirement=CLINIC_APPOINTMENT_REQUIREMENT,
        scenario=SCENARIO_HAPPY_PATH,
        target=target,
        target_url=start_url,
        credentials_spec={"username": "patient@example.com", "password": "PatientSecret123!"},
        headless=True,
        autonomous_navigation=True,
    )

    assert result.verdict == VerdictStatus.PASS, f"Summary: {result.summary}"
    exec_path = Path(result.evidence_dir)
    assert (exec_path / "navigation_trail.json").exists()

    trail = json.loads((exec_path / "navigation_trail.json").read_text(encoding="utf-8"))
    assert len(trail) >= 3  # Login typed/submitted, dashboard navigated, launcher clicked, ready confirmed

    # Verify screenshots exist for navigation steps
    nav_shots = list((exec_path / "navigation_screenshots").glob("*.png"))
    assert len(nav_shots) > 0


@pytest.mark.live
def test_autonomous_navigation_dynamic_variant_b_ask_assistant(run_synthetic_target_server, tmp_path):
    """
    Test autonomous multi-screen flow with Variant B ('Ask Assistant' button):
    Proves that semantic discovery works when button wording shifts, without hardcoded string logic.
    """
    evidence_dir = tmp_path / "nav_evidence_var_b"
    orchestrator, _ = _build_orchestrator(evidence_dir)

    target = PlaywrightAdapter()
    start_url = f"{run_synthetic_target_server}/login?variant=B&mode=compliant"

    result = orchestrator.execute_scenario(
        requirement=CLINIC_APPOINTMENT_REQUIREMENT,
        scenario=SCENARIO_HAPPY_PATH,
        target=target,
        target_url=start_url,
        credentials_spec={"username": "patient@example.com", "password": "PatientSecret123!"},
        headless=True,
        autonomous_navigation=True,
    )

    assert result.verdict == VerdictStatus.PASS
    exec_path = Path(result.evidence_dir)
    assert (exec_path / "navigation_trail.json").exists()


def test_autonomous_navigation_failed_recovery_produces_relearn_required(run_synthetic_target_server, tmp_path):
    """
    Tests that a hopeless or dead-end page triggers NAVIGATION_RELEARN_REQUIRED
    and produces a NAVIGATION_FAILURE verdict without creating a false functional defect.
    """
    evidence_dir = tmp_path / "nav_evidence_fail"
    orchestrator, _ = _build_orchestrator(evidence_dir)

    # Set recovery attempts to 1 for quick termination
    orchestrator.navigation_orchestrator.recovery_engine.max_attempts = 1
    orchestrator.navigation_orchestrator.max_steps = 2

    target = PlaywrightAdapter()
    # Direct to health endpoint (no chat elements whatsoever)
    start_url = f"{run_synthetic_target_server}/health"

    result = orchestrator.execute_scenario(
        requirement=CLINIC_APPOINTMENT_REQUIREMENT,
        scenario=SCENARIO_HAPPY_PATH,
        target=target,
        target_url=start_url,
        headless=True,
        autonomous_navigation=True,
    )

    # Must be classified as navigation failure, NOT a functional defect
    assert result.verdict == VerdictStatus.BLOCKED
    assert result.defect_id is None
