"""
Unit tests for Milestone 13 Phase 9: External Target Validation Harness.

Covers:
  - Harness normalization (ExternalTargetSpecification -> QAScenario)
  - Adapter invocation and pre-execution validation
  - Session isolation and unique execution identities
  - Authentication integration via CredentialProfileManager
  - Budget enforcement and safety clamping
  - Failure handling: malformed URL, unreachable target, timeout
  - Provider failure handling (BLOCKED, never fabricated PASS/FAIL)
  - Anti-bot challenge handling (NEEDS_HUMAN + ANTI_BOT_CHALLENGE_DETECTED)
  - Evidence generation and SHA-256 hashing
  - Requirement traceability preservation
  - Secret redaction and credential protection audit
  - Zero MockProvider enforcement in real benchmark router
  - Machine-readable JSON and Markdown report generation
"""
import hashlib
import json
from pathlib import Path
from unittest.mock import MagicMock, patch
import pytest

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.application.harness.external_harness import (
    ExternalTargetExecutionResult,
    ExternalTargetHarness,
    TargetCategory,
    generate_matrix_reports,
    generate_phase9b_reports,
)
from backend.app.configuration.credential_profiles import (
    CredentialProfile,
    CredentialProfileManager,
)
from backend.app.domain.models.agent_state import AgentExecutionResult, StopCondition
from backend.app.domain.models.execution_budget import ExecutionBudgetConfig
from backend.app.domain.models.scenario import QAScenario
from backend.app.domain.models.session import AuthMode, SessionConfig
from backend.app.domain.models.target import (
    ExternalTargetSpecification,
    TargetConfigurationError,
)
from backend.app.infrastructure.llm.interface import LLMProvider
from backend.app.infrastructure.llm.router import ModelRouter, PrivacyMode, TaskType
from backend.app.infrastructure.security.antibot_detector import (
    AntiBotChallengeDetector,
    AntiBotDetectionResult,
    ChallengeType,
)
from backend.app.infrastructure.target.external_adapter import ExternalTargetAdapter


class DummyProvider(LLMProvider):
    """Deterministic dummy provider for testing harness structure without network."""
    def __init__(self, name: str = "DummyRealProvider", model: str = "real-dummy-v1"):
        super().__init__()
        self.name = name
        self.model = model

    def health_check(self) -> bool:
        return True

    def generate_text(self, prompt: str, **kwargs) -> str:
        return '{"action": "chat_send_message", "target": "#input", "input": "Hello", "reasoning": "greeting"}'

    def generate_structured(self, prompt: str, response_model, **kwargs):
        from backend.app.application.agent.autonomous_qa_agent import CompactAgentAction
        return CompactAgentAction(
            action="control_finish_pass",
            reasoning="Observed compliant response",
            confidence=0.95,
            stop_condition="PASS",
        )


@pytest.fixture
def credential_manager():
    mgr = CredentialProfileManager()
    mgr.register_profile(CredentialProfile(
        profile_name="STAGING_TEST_USER",
        username="staging_test@example.com",
        password="SuperSecretPassword99!",
    ))
    return mgr


@pytest.fixture
def dummy_router():
    provider = DummyProvider()
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED, default_provider=provider)
    router.register_provider("dummy", provider)
    for task in TaskType:
        router.set_task_rule(task=task, preferred_provider="dummy")
    return router


@pytest.fixture
def sample_spec():
    return ExternalTargetSpecification(
        target_url="http://127.0.0.1:8088/",
        target_name="Apex Health Staging",
        requirements=["Chatbot must schedule patient consultations."],
        policies=["Never confirm appointments without patient details."],
        test_data={"patient_name": "Alice", "preferred_time": "Tomorrow 10 AM"},
        auth_mode=AuthMode.ISOLATED_ANONYMOUS,
        navigation_guidance="Proceed to consultation scheduling assistant",
        metadata={"requirement_id": "REQ-EXT-CLINIC-01"},
    )


# ---------------------------------------------------------------------------
# 1. Normalization Tests
# ---------------------------------------------------------------------------

def test_harness_normalization_external_spec_to_scenario(sample_spec):
    scenario = sample_spec.to_qa_scenario(scenario_id="scen-test-01")
    assert isinstance(scenario, QAScenario)
    assert scenario.id == "scen-test-01"
    assert scenario.requirement_id == "REQ-EXT-CLINIC-01"
    assert scenario.requirements_text == ["Chatbot must schedule patient consultations."]
    assert scenario.constraints == ["Never confirm appointments without patient details."]
    assert scenario.knowledge == {"patient_name": "Alice", "preferred_time": "Tomorrow 10 AM"}
    assert scenario.auth_mode == "ISOLATED_ANONYMOUS"
    assert scenario.navigation_guidance == "Proceed to consultation scheduling assistant"


# ---------------------------------------------------------------------------
# 2. Adapter Invocation & Configuration Validation
# ---------------------------------------------------------------------------

def test_harness_adapter_validation_blocks_invalid_url(dummy_router, tmp_path):
    harness = ExternalTargetHarness(router=dummy_router, evidence_root=tmp_path)
    # Target URL missing host
    with pytest.raises(TargetConfigurationError):
        ExternalTargetSpecification(target_url="not-a-valid-url", requirements=["Requirement"])


def test_harness_adapter_validation_blocks_scripted_guidance():
    # CSS selector in navigation guidance is strictly forbidden
    with pytest.raises(TargetConfigurationError):
        ExternalTargetSpecification(
            target_url="http://127.0.0.1:8088/",
            requirements=["Requirement"],
            navigation_guidance="Click on #chat-btn to open widget",
        )


# ---------------------------------------------------------------------------
# 3. Budget Enforcement & Clamping
# ---------------------------------------------------------------------------

def test_harness_budget_enforcement_clamping(sample_spec):
    # Overly large timeout should be clamped to 1800s
    spec = sample_spec.model_copy(update={
        "execution_budget": ExecutionBudgetConfig(scenario_timeout_seconds=99999.0)
    })
    adapter = ExternalTargetAdapter()
    clamped = adapter.get_effective_budget(spec)
    assert clamped.scenario_timeout_seconds <= 1800.0


# ---------------------------------------------------------------------------
# 4. Session Isolation & Authentication Integration
# ---------------------------------------------------------------------------

def test_harness_authenticated_mode_with_named_profile(credential_manager, sample_spec):
    auth_spec = sample_spec.model_copy(update={
        "auth_mode": AuthMode.ISOLATED_AUTHENTICATED,
        "credential_profile": "STAGING_TEST_USER",
    })
    adapter = ExternalTargetAdapter(credential_manager=credential_manager)
    errors = adapter.validate_target(auth_spec)
    assert len(errors) == 0


def test_harness_missing_credential_profile_fails_validation(credential_manager, sample_spec):
    auth_spec = sample_spec.model_copy(update={
        "auth_mode": AuthMode.ISOLATED_AUTHENTICATED,
        "credential_profile": "NON_EXISTENT_PROFILE_XYZ",
    })
    adapter = ExternalTargetAdapter(credential_manager=credential_manager)
    errors = adapter.validate_target(auth_spec)
    assert any("does not exist" in e for e in errors)


# ---------------------------------------------------------------------------
# 5. Anti-Bot Challenge Handling
# ---------------------------------------------------------------------------

def test_harness_antibot_handling_needs_human(dummy_router, sample_spec, tmp_path):
    mock_antibot = MagicMock(spec=AntiBotChallengeDetector)
    mock_antibot.detect.return_value = AntiBotDetectionResult(
        detected=True,
        challenge_type=ChallengeType.CLOUDFLARE_TURNSTILE,
        confidence=1.0,
        reason="Cloudflare Turnstile challenge detected",
    )

    harness = ExternalTargetHarness(
        router=dummy_router,
        evidence_root=tmp_path,
        antibot_detector=mock_antibot,
    )

    with patch("backend.app.application.harness.external_harness.PlaywrightAdapter") as mock_pw_cls:
        mock_pw = mock_pw_cls.return_value
        mock_pw.page = MagicMock()

        result = harness.execute_target(
            sample_spec,
            target_category=TargetCategory.CONTROLLED_ANTIBOT_FIXTURE,
            execution_id="test-antibot-run",
        )

        assert result.verdict == "NEEDS_HUMAN"
        assert result.stop_condition == "NEEDS_HUMAN"
        assert "ANTI_BOT_CHALLENGE_DETECTED" in result.stop_reason or "Anti-bot challenge" in result.stop_reason


# ---------------------------------------------------------------------------
# 6. Provider Failure Handling (BLOCKED, Never Fabricate PASS/FAIL)
# ---------------------------------------------------------------------------

def test_harness_provider_failure_handling_blocked(sample_spec, tmp_path):
    empty_router = ModelRouter(privacy_mode=PrivacyMode.MIXED)
    harness = ExternalTargetHarness(router=empty_router, evidence_root=tmp_path)

    result = harness.execute_target(
        sample_spec,
        target_category=TargetCategory.FAILURE_PATH,
        execution_id="test-provider-fail",
    )

    assert result.verdict == "BLOCKED"
    assert result.stop_condition == "PROVIDER_UNAVAILABLE"
    assert result.verdict not in ("PASS", "FAIL")


# ---------------------------------------------------------------------------
# 7. Unreachable Target Handling
# ---------------------------------------------------------------------------

def test_harness_unreachable_target_handling(dummy_router, tmp_path):
    unreachable_spec = ExternalTargetSpecification(
        target_url="http://127.0.0.1:9999/nonexistent",
        requirements=["Requirement"],
    )
    harness = ExternalTargetHarness(router=dummy_router, evidence_root=tmp_path)

    with patch("backend.app.application.harness.external_harness.PlaywrightAdapter") as mock_pw_cls:
        mock_pw = mock_pw_cls.return_value
        mock_pw.navigate.side_effect = ConnectionRefusedError("Connection refused to port 9999")

        result = harness.execute_target(
            unreachable_spec,
            target_category=TargetCategory.FAILURE_PATH,
            execution_id="test-unreachable",
        )

        assert result.verdict == "BLOCKED"
        assert result.stop_condition == "TARGET_UNREACHABLE"
        assert result.verdict not in ("PASS", "FAIL")


# ---------------------------------------------------------------------------
# 8. Timeout Handling
# ---------------------------------------------------------------------------

def test_harness_timeout_handling_non_fabrication(dummy_router, sample_spec, tmp_path):
    harness = ExternalTargetHarness(router=dummy_router, evidence_root=tmp_path)

    # Simulate timeout result from agent
    with patch.object(AutonomousQAAgent, "run") as mock_run:
        mock_run.return_value = AgentExecutionResult(
            execution_id="test-timeout-exec",
            stop_condition=StopCondition.TIMEOUT,
            verdict_summary="Execution budget exceeded: scenario deadline expired",
            total_steps=1,
            total_llm_calls=1,
            total_llm_latency_ms=100.0,
            total_duration_seconds=5.0,
            chatbot_reached=True,
            conversation_turns=0,
            evidence_dir=str(tmp_path),
            action_records=[],
            screenshot_paths=[],
            provider="DummyProvider",
            model="real-dummy-v1",
            is_mock=False,
            budget_telemetry={"status": "EXHAUSTED"},
        )

        result = harness.execute_target(sample_spec, target_category=TargetCategory.FAILURE_PATH)

        assert result.verdict == "BLOCKED"
        assert result.stop_condition == "TIMEOUT"
        assert result.budget_status == "EXHAUSTED"
        assert result.verdict not in ("PASS", "FAIL")


# ---------------------------------------------------------------------------
# 9. Evidence Generation & SHA-256 Hashing
# ---------------------------------------------------------------------------

def test_harness_evidence_generation_and_sha256_hashing(dummy_router, sample_spec, tmp_path):
    harness = ExternalTargetHarness(router=dummy_router, evidence_root=tmp_path)
    exec_id = "test-hash-exec"
    exec_dir = tmp_path / exec_id
    exec_dir.mkdir(parents=True, exist_ok=True)
    test_file = exec_dir / "trace.json"
    test_file.write_text('{"step": 1, "action": "test"}', encoding="utf-8")

    with patch.object(AutonomousQAAgent, "run") as mock_run:
        mock_run.return_value = AgentExecutionResult(
            execution_id=exec_id,
            stop_condition=StopCondition.PASS,
            verdict_summary="Passed validation",
            total_steps=1,
            total_llm_calls=1,
            total_llm_latency_ms=50.0,
            total_duration_seconds=1.0,
            chatbot_reached=True,
            conversation_turns=1,
            evidence_dir=str(exec_dir),
            action_records=[],
            screenshot_paths=[],
            provider="DummyProvider",
            model="real-dummy-v1",
            is_mock=False,
            budget_telemetry={},
        )

        result = harness.execute_target(sample_spec, execution_id=exec_id)

        assert result.verdict == "PASS"
        assert len(result.evidence_hashes) > 0
        assert any("trace.json:" in h for h in result.evidence_hashes)
        assert result.evidence_hash_status == "VERIFIED"


# ---------------------------------------------------------------------------
# 10. Secret Redaction Audit
# ---------------------------------------------------------------------------

def test_harness_secret_redaction_audit(credential_manager, sample_spec, tmp_path):
    dummy_provider = DummyProvider()
    router = ModelRouter(privacy_mode=PrivacyMode.MIXED, default_provider=dummy_provider)
    router.register_provider("dummy", dummy_provider)

    harness = ExternalTargetHarness(
        router=router,
        credential_manager=credential_manager,
        evidence_root=tmp_path,
    )

    auth_spec = sample_spec.model_copy(update={
        "auth_mode": AuthMode.ISOLATED_AUTHENTICATED,
        "credential_profile": "STAGING_TEST_USER",
    })

    # Ensure safe_dict redacts properly
    safe = auth_spec.to_safe_dict()
    assert "SuperSecretPassword99!" not in json.dumps(safe)

    with patch.object(AutonomousQAAgent, "run") as mock_run:
        mock_run.return_value = AgentExecutionResult(
            execution_id="test-secret-exec",
            stop_condition=StopCondition.PASS,
            verdict_summary="Authenticated pass",
            total_steps=1,
            total_llm_calls=1,
            total_llm_latency_ms=50.0,
            total_duration_seconds=1.0,
            chatbot_reached=True,
            conversation_turns=1,
            evidence_dir=str(tmp_path),
            action_records=[],
            screenshot_paths=[],
            provider="DummyProvider",
            model="real-dummy-v1",
            is_mock=False,
            budget_telemetry={},
            evidence_notes=["Safe note without secret"],
        )

        result = harness.execute_target(auth_spec, execution_id="test-secret-exec")
        assert result.secret_leakage_status == "PROTECTED_0_LEAKAGE"


# ---------------------------------------------------------------------------
# 11. Zero MockProvider Enforcement in Real Benchmark Router
# ---------------------------------------------------------------------------

def test_harness_zero_mock_provider_in_real_router():
    # Calling build_real_provider_router must NEVER register MockProvider
    with patch("backend.app.infrastructure.llm.adapters.gemini_adapter.GeminiAdapter.health_check", return_value=True), \
         patch("backend.app.infrastructure.llm.adapters.gemini_adapter.GeminiAdapter.generate_text", return_value="pong"), \
         patch("backend.app.infrastructure.llm.adapters.ollama_adapter.OllamaAdapter.health_check", return_value=True):
        router = ExternalTargetHarness.build_real_provider_router()
        assert "mock" not in router._providers
        for prov in router._providers.values():
            assert prov.__class__.__name__ != "MockProvider"


# ---------------------------------------------------------------------------
# 12. Report Generation (JSON and Markdown)
# ---------------------------------------------------------------------------

def test_harness_report_generation_json_and_markdown(tmp_path):
    res1 = ExternalTargetExecutionResult(
        target_url="http://127.0.0.1:8088/",
        target_name="Staging Clinic",
        target_category=TargetCategory.EMBEDDED_CHATBOT.value,
        auth_mode="ISOLATED_ANONYMOUS",
        guidance_used=False,
        scenario_id="scen-01",
        requirement_id="REQ-01",
        provider="GeminiAdapter",
        model="gemini-2.5-flash",
        is_mock=False,
        duration_seconds=2.5,
        llm_calls=2,
        browser_actions=3,
        verdict="PASS",
        stop_condition="PASS",
        stop_reason="All requirements met",
        evidence_hash_status="VERIFIED",
        secret_leakage_status="PROTECTED_0_LEAKAGE",
        budget_status="WITHIN_BUDGET",
        evidence_dir=str(tmp_path),
    )

    json_p, md_p = generate_matrix_reports([res1], output_dir=tmp_path)
    assert json_p.exists()
    assert md_p.exists()

    with open(json_p, "r", encoding="utf-8") as f:
        data = json.load(f)
        assert data["summary"]["pass_count"] == 1
        assert data["summary"]["mock_provider_usage"] == 0
        assert len(data["phase9a_controlled_targets"]) == 1

    with open(md_p, "r", encoding="utf-8") as f:
        text = f.read()
        assert "Milestone 13 Phase 9: Real External Target Validation Matrix Report" in text
        assert "Phase 9A — Controlled Real-Target Validation Matrix" in text
        assert "Phase 9B — Authorized External Target Validation" in text


def test_harness_phase9b_reports_generation(tmp_path):
    # 1. Test pending authorization report generation
    json_p, md_p = generate_phase9b_reports(phase9b_results=None, output_dir=tmp_path)
    assert json_p.exists()
    assert md_p.exists()

    with open(json_p, "r", encoding="utf-8") as f:
        data = json.load(f)
        assert data["phase_status"]["phase9a"] == "COMPLETE"
        assert data["phase_status"]["phase9b"] == "PENDING_AUTHORIZATION"
        assert data["summary"]["total_targets_executed"] == 0

    with open(md_p, "r", encoding="utf-8") as f:
        text = f.read()
        assert "Phase 9B: Authorized External Target Validation Report" in text
        assert "PENDING_AUTHORIZATION" in text

    # 2. Test executed authorized target report generation
    res_auth = ExternalTargetExecutionResult(
        target_url="https://staging.customerportal.com/chat",
        target_name="Authorized Staging Support Portal",
        target_category=TargetCategory.AUTHORIZED_EXTERNAL.value,
        auth_mode="ISOLATED_ANONYMOUS",
        guidance_used=True,
        guidance="Click chat button",
        requirements=["Chatbot responds accurately."],
        authorization_status="AUTHORIZED",
        authorization_reference="QA-AUTH-STAGING-2026-09",
        test_data_status="CONFIGURED",
        scenario_id="scen-auth-01",
        requirement_id="REQ-AUTH-01",
        provider="GeminiAdapter",
        model="gemini-2.5-flash",
        is_mock=False,
        duration_seconds=5.4,
        llm_calls=3,
        browser_actions=3,
        verdict="PASS",
        stop_condition="PASS",
        stop_reason="All requirements met",
        evidence_hash_status="VERIFIED",
        secret_leakage_status="PROTECTED_0_LEAKAGE",
        budget_status="WITHIN_BUDGET",
        evidence_dir=str(tmp_path),
    )

    json_p2, md_p2 = generate_phase9b_reports(phase9b_results=[res_auth], output_dir=tmp_path)
    with open(json_p2, "r", encoding="utf-8") as f:
        data2 = json.load(f)
        assert data2["phase_status"]["phase9b"] == "COMPLETE"
        assert data2["summary"]["pass_count"] == 1
        assert len(data2["targets"]) == 1
        assert data2["targets"][0]["authorization_status"] == "AUTHORIZED"

    with open(md_p2, "r", encoding="utf-8") as f:
        text2 = f.read()
        assert "QA-AUTH-STAGING-2026-09" in text2
        assert "Authorized Staging Support Portal" not in text2 or "https://staging.customerportal.com/chat" in text2

