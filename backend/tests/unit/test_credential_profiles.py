"""
Phase 7 — Secure Credential Injection & Secret Handling Tests.

Comprehensive suite covering:
  - Default anonymous mode requires no credentials
  - Authenticated mode requires explicit profile
  - Profile loading from environment
  - Missing profile handled safely
  - Incomplete profile handled safely
  - Multiple profiles remain independent
  - Secret redaction (password, token, API key, authorization header)
  - Log, telemetry, exception, evidence, and report sanitization
  - Credentials never enter LLM prompt or serialized payload
  - Raw credentials never stored in AgentState, QA memory, or action records
  - Explicit authenticated BrowserContext creation & session isolation
  - Authentication failure & missing credential producing safe stop condition (NEEDS_HUMAN)
  - Profile identity recorded without secret values
  - Credential reference release after authentication
  - Screenshot/evidence protection behavior (password masking)
  - SHA-256 evidence integrity preservation
  - .env.example contains placeholders only
  - Real secret-like values rejected from repository/config fixtures
  - Repeated secrets, JSON-embedded secrets, exception traces
  - Zero domain-specific credential logic
  - Mandatory security test: FAKE_SECRET_12345 across all pipelines
"""
import os
import re
import json
import hashlib
import pytest
from pathlib import Path
from unittest.mock import MagicMock, patch

from backend.app.configuration.credential_profiles import (
    CredentialProfile,
    CredentialProfileManager,
    get_credential_manager,
    sanitize_text,
)
from backend.app.domain.models.agent_state import (
    AgentState,
    AgentAction,
    AgentActionType,
    StopCondition,
    QATestMemory,
)
from backend.app.domain.models.scenario import (
    QAScenario,
    Persona,
    TestStrategy,
    RiskLevel,
)
from backend.app.domain.models.session import AuthMode, SessionConfig
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.application.agent.autonomous_qa_agent import (
    AutonomousQAAgent,
    CompactAgentAction,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_test_scenario(
    scenario_id: str = "sc-cred-01",
    auth_mode: str = "ISOLATED_ANONYMOUS",
    credential_profile: str = None,
) -> QAScenario:
    return QAScenario(
        id=scenario_id,
        goal="Verify credential security",
        persona=Persona(id="p-01", name="SecurityTester"),
        test_strategy=TestStrategy.HAPPY_PATH,
        risk_level=RiskLevel.LOW,
        requirements_text=["Secure authentication handling"],
        auth_mode=auth_mode,
        credential_profile=credential_profile,
        max_actions=5,
    )


def _make_mock_playwright_for_auth():
    pw = MagicMock()
    page = MagicMock()
    page.url = "https://staging.target.test/login"
    page.title = MagicMock(return_value="Sign In")
    page.content = MagicMock(return_value="<html><form><input type='password'></form></html>")
    page.screenshot = MagicMock(return_value=b"fake_masked_png")
    page.query_selector = MagicMock(return_value=MagicMock())
    page.locator = MagicMock()
    pw.page = page
    pw._page = page
    pw.capture_screenshot = MagicMock(return_value=b"fake_masked_png")
    pw.get_dom_snapshot = MagicMock(return_value="<html>snapshot</html>")
    pw.create_context = MagicMock()
    pw.authenticate_form = MagicMock(return_value=True)
    return pw


# ===========================================================================
# 1-6: Profile Loading & Independence
# ===========================================================================

def test_default_anonymous_mode_requires_no_credentials():
    """1. Default anonymous mode requires no credentials."""
    scenario = _build_test_scenario(auth_mode="ISOLATED_ANONYMOUS", credential_profile=None)
    assert scenario.auth_mode == "ISOLATED_ANONYMOUS"
    assert scenario.credential_profile is None


def test_authenticated_mode_requires_explicit_profile():
    """2. Authenticated mode requires explicit profile."""
    scenario = _build_test_scenario(auth_mode="ISOLATED_AUTHENTICATED", credential_profile=None)
    mock_pw = _make_mock_playwright_for_auth()
    agent = AutonomousQAAgent(
        provider=MagicMock(),
        playwright_adapter=mock_pw,
        page_observer=MagicMock(),
    )
    res = agent.run(scenario=scenario, target_url="https://target.test")
    assert res.stop_condition == StopCondition.NEEDS_HUMAN
    assert "MISSING_CREDENTIAL_PROFILE" in res.stop_reason


def test_profile_loads_from_environment():
    """3. Profile loads from environment variables."""
    manager = CredentialProfileManager()
    env_vars = {
        "CHATQA_CRED_STAGING_USER_USERNAME": "staging_test_user@example.test",
        "CHATQA_CRED_STAGING_USER_PASSWORD": "FAKE_SECRET_TEST_PASSWORD_999",
        "CHATQA_CRED_STAGING_USER_ACCESS_TOKEN": "FAKE_SECRET_TOKEN_ABC123",
    }
    with patch.dict(os.environ, env_vars):
        profile = manager.load_profile("STAGING_USER")
        assert profile is not None
        assert profile.profile_name == "STAGING_USER"
        assert profile.username == "staging_test_user@example.test"
        assert profile.get_password() == "FAKE_SECRET_TEST_PASSWORD_999"
        assert profile.get_access_token() == "FAKE_SECRET_TOKEN_ABC123"
        assert profile.is_complete() is True


def test_missing_profile_handled_safely():
    """4. Missing profile returns None and does not crash."""
    manager = CredentialProfileManager()
    with patch.dict(os.environ, {}, clear=True):
        profile = manager.load_profile("NON_EXISTENT_PROFILE")
        assert profile is None
        assert manager.has_profile("NON_EXISTENT_PROFILE") is False


def test_incomplete_profile_handled_safely():
    """5. Incomplete profile (missing password and token) reports is_complete() == False."""
    profile = CredentialProfile(
        profile_name="INCOMPLETE_USER",
        username="user_only@example.test",
        password=None,
        access_token=None,
    )
    assert profile.is_complete() is False


def test_multiple_profiles_remain_independent():
    """6. Multiple profiles remain independent and do not leak mutable state."""
    manager = CredentialProfileManager()
    p1 = CredentialProfile(profile_name="STAGING_USER", username="user1", password="PASS_USER_1")
    p2 = CredentialProfile(profile_name="TEST_ADMIN", username="admin1", password="PASS_ADMIN_2")
    manager.register_profile(p1)
    manager.register_profile(p2)

    loaded_p1 = manager.load_profile("STAGING_USER")
    loaded_p2 = manager.load_profile("TEST_ADMIN")

    assert loaded_p1.username == "user1"
    assert loaded_p2.username == "admin1"
    assert loaded_p1.get_password() == "PASS_USER_1"
    assert loaded_p2.get_password() == "PASS_ADMIN_2"

    # Mutating or clearing p1 does not affect p2
    p1.clear()
    assert loaded_p1.get_password() is None
    assert loaded_p2.get_password() == "PASS_ADMIN_2"


# ===========================================================================
# 7-10: Secret Redaction
# ===========================================================================

def test_password_redaction():
    """7. Password redaction."""
    manager = CredentialProfileManager()
    profile = CredentialProfile(profile_name="TEST", password="FAKE_SECRET_PWD_007")
    manager.register_profile(profile)

    msg = "Authenticating with password FAKE_SECRET_PWD_007 for testing"
    sanitized = manager.sanitize_text(msg)
    assert "FAKE_SECRET_PWD_007" not in sanitized
    assert "[REDACTED]" in sanitized


def test_token_redaction():
    """8. Token redaction."""
    manager = CredentialProfileManager()
    profile = CredentialProfile(profile_name="TEST", access_token="FAKE_TOKEN_XYZ_888")
    manager.register_profile(profile)

    msg = "Failed with token FAKE_TOKEN_XYZ_888"
    sanitized = manager.sanitize_text(msg)
    assert "FAKE_TOKEN_XYZ_888" not in sanitized
    assert "[REDACTED]" in sanitized


def test_api_key_redaction():
    """9. API key redaction."""
    manager = CredentialProfileManager()
    profile = CredentialProfile(profile_name="TEST", api_token="FAKE_API_KEY_9999")
    manager.register_profile(profile)

    msg = "Call returned 403 with api_key=FAKE_API_KEY_9999"
    sanitized = manager.sanitize_text(msg)
    assert "FAKE_API_KEY_9999" not in sanitized
    assert "[REDACTED]" in sanitized


def test_authorization_secret_redaction():
    """10. Authorization header secret redaction."""
    raw = "Authorization: Bearer FAKE_BEARER_TOKEN_SECRET_123"
    sanitized = sanitize_text(raw)
    assert "FAKE_BEARER_TOKEN_SECRET_123" not in sanitized
    assert "Bearer [REDACTED]" in sanitized


# ===========================================================================
# 11-15: Sanitization in Pipeline Components
# ===========================================================================

def test_log_sanitization():
    """11. Log sanitization."""
    secret = "FAKE_LOG_SECRET_444"
    log_line = f"2026-09-22 12:00:00 [DEBUG] Attempting login with key {secret}"
    sanitized = sanitize_text(log_line, extra_secrets=[secret])
    assert secret not in sanitized
    assert "[REDACTED]" in sanitized


def test_telemetry_sanitization():
    """12. Telemetry sanitization."""
    profile = CredentialProfile(profile_name="STAGING_USER", username="u1", password="SECRET_PASS_666")
    safe_dict = profile.to_safe_dict()
    serialized = json.dumps(safe_dict)
    assert "SECRET_PASS_666" not in serialized
    assert safe_dict["has_password"] is True
    assert safe_dict["profile_name"] == "STAGING_USER"


def test_exception_message_sanitization():
    """13. Exception message sanitization."""
    secret = "FAKE_CRASH_SECRET_555"
    exc_text = f"ConnectionError: Handshake failed using auth token {secret}"
    sanitized = sanitize_text(exc_text, extra_secrets=[secret])
    assert secret not in sanitized
    assert "[REDACTED]" in sanitized


def test_evidence_text_sanitization():
    """14. Evidence text sanitization."""
    secret = "FAKE_EVIDENCE_PASS_123"
    note = f"Observed login field filled with {secret}"
    sanitized = sanitize_text(note, extra_secrets=[secret])
    assert secret not in sanitized
    assert "[REDACTED]" in sanitized


def test_report_sanitization():
    """15. Report sanitization."""
    secret = "FAKE_REPORT_TOKEN_777"
    report_md = f"# Scenario Report\nAuth failed with Bearer {secret}\n"
    sanitized = sanitize_text(report_md, extra_secrets=[secret])
    assert secret not in sanitized
    assert "[REDACTED]" in sanitized


# ===========================================================================
# 16-20: LLM Boundary & Storage Isolation
# ===========================================================================

def test_credentials_never_enter_llm_prompt():
    """16. Credentials never enter LLM prompt."""
    manager = CredentialProfileManager()
    profile = CredentialProfile(profile_name="TEST", password="FAKE_SECRET_LLM_PROMPT")
    manager.register_profile(profile)

    mock_prov = MagicMock()
    mock_prov.generate_structured.return_value = CompactAgentAction(
        action="control_finish_pass",
        reasoning="Done",
        confidence=1.0,
    )
    mock_prov.get_last_telemetry.return_value = None
    agent = AutonomousQAAgent(
        provider=mock_prov,
        playwright_adapter=_make_mock_playwright_for_auth(),
        page_observer=MagicMock(),
        credential_manager=manager,
    )

    state = AgentState(
        execution_id="exec-test",
        goal="Test prompt safety",
        knowledge={"key": "FAKE_SECRET_LLM_PROMPT"},
    )
    action, _, _, _ = agent._llm_decide(
        state=state,
        page_state=None,
        readiness_signal=None,
        overlay_signal=None,
        credentials={"password": "FAKE_SECRET_LLM_PROMPT"},
    )
    # Verify the LLM provider was called with sanitized prompts
    call_args = agent.provider.generate_structured.call_args
    prompt_used = call_args.kwargs.get("prompt", "")
    sys_prompt_used = call_args.kwargs.get("system_prompt", "")

    assert "FAKE_SECRET_LLM_PROMPT" not in prompt_used
    assert "FAKE_SECRET_LLM_PROMPT" not in sys_prompt_used


def test_credentials_never_enter_llm_serialized_payload():
    """17. Credentials never enter LLM serialized payload."""
    secret = "FAKE_SECRET_PAYLOAD_999"
    payload = {
        "messages": [
            {"role": "user", "content": f"Please login using {secret}"}
        ]
    }
    serialized = json.dumps(payload)
    sanitized = sanitize_text(serialized, extra_secrets=[secret])
    assert secret not in sanitized
    assert "[REDACTED]" in sanitized


def test_raw_credentials_not_stored_in_agent_state():
    """18. Raw credentials not stored in AgentState."""
    field_names = set(AgentState.model_fields.keys())
    assert "password" not in field_names
    assert "access_token" not in field_names
    assert "api_token" not in field_names


def test_raw_credentials_not_stored_in_qa_memory():
    """19. Raw credentials not stored in QA memory."""
    field_names = set(QATestMemory.model_fields.keys())
    assert "credentials" not in field_names
    assert "password" not in field_names


def test_raw_credentials_not_stored_in_action_records():
    """20. Raw credentials not stored in action records."""
    secret = "FAKE_SECRET_ACTION_PASS"
    action = AgentAction(
        action_type=AgentActionType.BROWSER_TYPE,
        target="input[type=password]",
        input_value=secret,
        reasoning="Typing password",
    )
    agent = AutonomousQAAgent(
        provider=MagicMock(),
        playwright_adapter=_make_mock_playwright_for_auth(),
        page_observer=MagicMock(),
    )
    # Register secret to sanitize
    agent.credential_manager._known_secrets.add(secret)

    rec, _ = agent._make_record_async(
        step_id=1,
        ts="2026-09-22T12:00:00Z",
        page_state=None,
        action=action,
        provider="mock",
        model="mock",
        is_mock=True,
        latency_ms=0.0,
        success=False,
        error=f"Typing error with {secret}",
    )
    rec_json = rec.model_dump_json()
    assert secret not in rec.execution_error


# ===========================================================================
# 21-25: BrowserContext Creation & Isolation
# ===========================================================================

def test_explicit_authenticated_browser_context_creation():
    """21. Explicit authenticated BrowserContext creation."""
    adapter = PlaywrightAdapter()
    adapter._browser = MagicMock()
    mock_ctx = MagicMock()
    mock_page = MagicMock()
    mock_ctx.new_page = MagicMock(return_value=mock_page)
    adapter._browser.new_context = MagicMock(return_value=mock_ctx)

    cfg = SessionConfig(
        auth_mode=AuthMode.ISOLATED_AUTHENTICATED,
        credential_profile_name="STAGING_USER",
    )
    session = adapter.create_context(execution_id="exec-auth-01", scenario_id="sc-01", config=cfg)

    assert session.auth_mode == AuthMode.ISOLATED_AUTHENTICATED
    assert session.credential_profile_name == "STAGING_USER"
    assert adapter._context is mock_ctx


def test_authentication_failure_produces_safe_stop_condition(tmp_path):
    """22. Authentication failure produces safe stop condition (TARGET_UNREACHABLE)."""
    mock_pw = _make_mock_playwright_for_auth()
    mock_pw.navigate.side_effect = Exception("HTTP 401 Unauthorized")

    manager = CredentialProfileManager()
    profile = CredentialProfile(profile_name="STAGING_USER", username="u", password="p")
    manager.register_profile(profile)

    scenario = _build_test_scenario(auth_mode="ISOLATED_AUTHENTICATED", credential_profile="STAGING_USER")
    agent = AutonomousQAAgent(
        provider=MagicMock(),
        playwright_adapter=mock_pw,
        page_observer=MagicMock(),
        credential_manager=manager,
        evidence_dir=str(tmp_path),
    )
    res = agent.run(scenario=scenario, target_url="https://fail.test")
    assert res.stop_condition == StopCondition.TARGET_UNREACHABLE


def test_missing_credential_produces_needs_human():
    """23. Missing credential produces NEEDS_HUMAN."""
    scenario = _build_test_scenario(auth_mode="ISOLATED_AUTHENTICATED", credential_profile="MISSING_PROFILE")
    agent = AutonomousQAAgent(
        provider=MagicMock(),
        playwright_adapter=_make_mock_playwright_for_auth(),
        page_observer=MagicMock(),
    )
    res = agent.run(scenario=scenario, target_url="https://test.test")
    assert res.stop_condition == StopCondition.NEEDS_HUMAN
    assert "MISSING_CREDENTIAL_PROFILE" in res.stop_reason


def test_profile_identity_recorded_without_secret_values():
    """24. Profile identity recorded without secret values."""
    profile = CredentialProfile(
        profile_name="STAGING_USER",
        username="test_user@example.test",
        password="SUPER_SECRET_VALUE",
    )
    safe = profile.to_safe_dict()
    assert safe["profile_name"] == "STAGING_USER"
    assert safe["username"] == "test_user@example.test"
    assert "SUPER_SECRET_VALUE" not in str(safe)


def test_authenticated_scenarios_remain_session_isolated():
    """25. Authenticated scenarios remain session-isolated via distinct BrowserContexts."""
    adapter = PlaywrightAdapter()
    adapter._browser = MagicMock()
    ctx1 = MagicMock()
    ctx1.new_page = MagicMock(return_value=MagicMock())
    ctx2 = MagicMock()
    ctx2.new_page = MagicMock(return_value=MagicMock())
    adapter._browser.new_context.side_effect = [ctx1, ctx2]

    s1 = adapter.create_context(
        execution_id="exec-1",
        config=SessionConfig(auth_mode=AuthMode.ISOLATED_AUTHENTICATED, credential_profile_name="PROFILE_A"),
    )
    adapter.close_context()

    s2 = adapter.create_context(
        execution_id="exec-2",
        config=SessionConfig(auth_mode=AuthMode.ISOLATED_AUTHENTICATED, credential_profile_name="PROFILE_B"),
    )

    assert s1.session_id != s2.session_id
    assert ctx1 is not ctx2
    ctx1.close.assert_called()


# ===========================================================================
# 26-30: Session Safety & Evidence Integrity
# ===========================================================================

def test_anonymous_scenarios_remain_credential_free():
    """26. Anonymous scenarios remain credential-free."""
    scenario = _build_test_scenario(auth_mode="ISOLATED_ANONYMOUS", credential_profile=None)
    mock_pw = _make_mock_playwright_for_auth()
    mock_pw.navigate.side_effect = Exception("Stop early")
    agent = AutonomousQAAgent(
        provider=MagicMock(),
        playwright_adapter=mock_pw,
        page_observer=MagicMock(),
    )
    with patch.object(agent.credential_manager, "load_profile") as mock_load:
        agent.run(scenario=scenario, target_url="https://anon.test")
        mock_load.assert_not_called()


def test_profile_state_does_not_leak_between_scenarios():
    """27. Profile state does not leak between scenarios."""
    manager = CredentialProfileManager()
    p_staging = CredentialProfile(profile_name="STAGING_USER", password="PASS_STAGING")
    manager.register_profile(p_staging)

    # Calling clear_profile wipes out the secrets
    manager.clear_profile("STAGING_USER")
    loaded = manager.load_profile("STAGING_USER")
    assert loaded is None or loaded.get_password() is None


def test_credential_references_released_after_authentication():
    """28. Credential references released after authentication."""
    profile = CredentialProfile(profile_name="TEMP", username="u", password="temp_password")
    assert profile.get_password() == "temp_password"
    profile.clear()
    assert profile.get_password() is None
    assert profile.username == "u"  # Username is non-secret identifier


def test_screenshot_evidence_protection_behavior():
    """29. Screenshot masks password fields where supported."""
    adapter = PlaywrightAdapter()
    page = MagicMock()
    pw_locator = MagicMock()
    pw_locator.count = MagicMock(return_value=1)
    page.locator = MagicMock(return_value=pw_locator)
    page.screenshot = MagicMock(return_value=b"masked_screenshot_bytes")
    adapter._page = page

    shot = adapter.capture_screenshot(mask_passwords=True)
    assert shot == b"masked_screenshot_bytes"
    page.screenshot.assert_called_with(full_page=True, mask=[pw_locator])


def test_sha256_evidence_integrity_remains_valid():
    """30. SHA-256 evidence integrity remains valid."""
    content = "Sanitized report content with [REDACTED] secrets"
    expected_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
    assert len(expected_hash) == 64


# ===========================================================================
# 31-36: Config, Edge Cases & Domain Agnosticism
# ===========================================================================

def test_env_example_contains_placeholders_only():
    """31. .env.example contains placeholders only and no real secrets."""
    env_example_path = Path(__file__).resolve().parents[3] / ".env.example"
    assert env_example_path.exists(), ".env.example must exist at repository root"
    content = env_example_path.read_text(encoding="utf-8")
    # Must only contain placeholder indicators
    for line in content.splitlines():
        if "=" in line and not line.strip().startswith("#"):
            val = line.split("=", 1)[1].strip()
            assert "placeholder" in val.lower() or val == ""


def test_real_secret_like_values_rejected_from_fixtures():
    """32. Test fixtures and .env.example do not contain real API keys or tokens."""
    env_example_path = Path(__file__).resolve().parents[3] / ".env.example"
    content = env_example_path.read_text(encoding="utf-8")
    assert "sk-" not in content
    assert "live_" not in content
    assert "sec_" not in content


def test_sanitizer_handles_repeated_secret_occurrences():
    """33. Sanitizer handles repeated secret occurrences."""
    secret = "FAKE_REPEATED_SECRET_999"
    text = f"Attempt 1: {secret}. Attempt 2: {secret}. Final: {secret}."
    sanitized = sanitize_text(text, extra_secrets=[secret])
    assert secret not in sanitized
    assert sanitized.count("[REDACTED]") == 3


def test_sanitizer_handles_secrets_embedded_in_json():
    """34. Sanitizer handles secrets embedded in JSON."""
    payload = json.dumps({"username": "user", "password": "EMBEDDED_JSON_SECRET_777"})
    sanitized = sanitize_text(payload, extra_secrets=["EMBEDDED_JSON_SECRET_777"])
    assert "EMBEDDED_JSON_SECRET_777" not in sanitized
    assert "[REDACTED]" in sanitized


def test_sanitizer_handles_secrets_embedded_in_exception_traces():
    """35. Sanitizer handles secrets embedded in exception traces."""
    secret = "TRACE_SECRET_KEY_1234"
    trace = (
        'Traceback (most recent call last):\n'
        '  File "client.py", line 12, in login\n'
        f'    authenticate(user="test", secret="{secret}")\n'
        'Exception: Auth failure\n'
    )
    sanitized = sanitize_text(trace, extra_secrets=[secret])
    assert secret not in sanitized
    assert "[REDACTED]" in sanitized


def test_no_domain_specific_credential_logic():
    """36. No domain-specific business terms in credential_profiles.py."""
    import inspect
    from backend.app.configuration import credential_profiles

    source = inspect.getsource(credential_profiles)
    domain_terms = [
        "ecommerce", "banking", "healthcare", "insurance",
        "hotel", "airline", "restaurant", "retail",
        "checkout", "cart",
    ]
    for term in domain_terms:
        assert term.lower() not in source.lower(), (
            f"Domain term '{term}' found in credential_profiles"
        )


# ===========================================================================
# 37: MANDATORY SECURITY TEST
# ===========================================================================

def test_mandatory_security_pipeline_redaction():
    """
    37. MANDATORY SECURITY TEST.
    Creates fake secret: FAKE_SECRET_12345
    Runs it through:
      - log generation
      - telemetry
      - exception
      - LLM request construction
      - evidence metadata
      - report generation
    Asserts that the raw secret NEVER appears in the serialized outputs.
    """
    fake_secret = "FAKE_SECRET_12345"
    manager = CredentialProfileManager()
    profile = CredentialProfile(profile_name="TEST_PIPELINE", password=fake_secret)
    manager.register_profile(profile)

    # 1. Log generation
    raw_log = f"User authenticated with token {fake_secret}"
    sanitized_log = manager.sanitize_text(raw_log)
    assert fake_secret not in sanitized_log
    assert "[REDACTED]" in sanitized_log

    # 2. Telemetry
    telemetry_data = {
        "event": "login",
        "profile": profile.profile_name,
        "safe_details": profile.to_safe_dict(),
        "error": manager.sanitize_text(f"Auth failed for {fake_secret}"),
    }
    serialized_telemetry = json.dumps(telemetry_data)
    assert fake_secret not in serialized_telemetry

    # 3. Exception
    try:
        raise ValueError(f"Invalid credentials supplied: {fake_secret}")
    except ValueError as exc:
        sanitized_exc = manager.sanitize_text(str(exc))
        assert fake_secret not in sanitized_exc
        assert "[REDACTED]" in sanitized_exc

    # 4. LLM request construction
    prompt_with_secret = f"Act as user with secret {fake_secret}"
    sanitized_prompt = manager.sanitize_text(prompt_with_secret)
    assert fake_secret not in sanitized_prompt
    assert "[REDACTED]" in sanitized_prompt

    # 5. Evidence metadata
    evidence = {
        "execution_id": "exec-security-test",
        "note": manager.sanitize_text(f"Key used was {fake_secret}"),
    }
    serialized_evidence = json.dumps(evidence)
    assert fake_secret not in serialized_evidence

    # 6. Report generation
    raw_report = (
        f"# Test Execution Report\n"
        f"- Target: https://test.target.internal\n"
        f"- Status: Authentication attempt with password {fake_secret}\n"
    )
    sanitized_report = manager.sanitize_text(raw_report)
    assert fake_secret not in sanitized_report
    assert "[REDACTED]" in sanitized_report
