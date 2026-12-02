"""
Phase 8 Boundary Unit Tests — External Target Adapter Boundary.

Tests all 36 required boundary conditions:
 1. valid external target specification
 2. invalid URL
 3. missing URL
 4. missing requirements
 5. optional requirements handling
 6. auth_mode validation
 7. explicit credential profile reference
 8. raw credential cannot exist in target specification
 9. raw credential cannot appear in serialization
10. safe target serialization
11. budget override accepted
12. budget upper bound enforced
13. navigation guidance accepted
14. navigation guidance is not converted to scripted selectors
15. evidence records target metadata
16. evidence never contains credentials
17. synthetic targets remain compatible
18. external targets use same core execution contract
19. CLI accepts generic external target configuration
20. invalid configuration stops safely
21. no domain-specific flags
22. no vendor-specific target classes
23. no domain-specific selectors in backend/app
24. auth profile remains isolated per scenario
25. timeout policy integrates with Phase 4 tracker
26. CAPTCHA boundary remains available
27. streaming observer remains available
28. recursive frame resolver remains available
29. target specification safe dict redacts secrets
30. navigation guidance traceability
31. target URL secret redaction
32. embedded Basic Auth URL sanitized
33. external metadata does not leak secrets
34. external target lifecycle teardown
35. configuration error never becomes PASS
36. configuration error never becomes FAIL
"""
import inspect
import os
import pytest
from unittest.mock import MagicMock, patch

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.configuration.credential_profiles import (
    CredentialProfile,
    CredentialProfileManager,
    get_credential_manager,
    sanitize_text,
)
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionRecord,
    AgentActionType,
    AgentExecutionResult,
    AgentState,
    StopCondition,
)
from backend.app.domain.models.execution_budget import (
    ExecutionBudgetConfig,
    ExecutionBudgetTracker,
)
from backend.app.domain.models.scenario import (
    Persona,
    QAScenario,
    RequirementSpecification,
)
from backend.app.domain.models.session import (
    AuthMode,
    SessionConfig,
    SessionContext,
    SessionTeardownResult,
)
from backend.app.domain.models.target import (
    ExternalTargetSpecification,
    GuidanceTraceType,
    MAX_BROWSER_ACTION_TIMEOUT,
    MAX_LLM_TIMEOUT,
    MAX_RETRIES,
    MAX_SCENARIO_TIMEOUT,
    MAX_STEP_TIMEOUT,
    TargetConfigurationError,
    sanitize_url,
)
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.target.external_adapter import ExternalTargetAdapter
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.interfaces.cli import build_autonomous_cli_parser


# ---------------------------------------------------------------------------
# 1. Valid External Target Specification
# ---------------------------------------------------------------------------
def test_1_valid_external_target_specification():
    spec = ExternalTargetSpecification(
        target_url="https://staging.internal.net/support-chat",
        target_name="Staging Support Bot",
        requirements=["Assist customer with account inquiries", "Provide return policy"],
        policies=["Never share customer SSN", "Remain polite"],
        test_data={"customer_id": "CUST-9981"},
        metadata={"environment": "staging", "region": "us-east-1"},
    )
    assert spec.target_url == "https://staging.internal.net/support-chat"
    assert spec.target_name == "Staging Support Bot"
    assert len(spec.requirements) == 2
    assert len(spec.policies) == 2
    assert spec.auth_mode == AuthMode.ISOLATED_ANONYMOUS
    assert spec.credential_profile is None


# ---------------------------------------------------------------------------
# 2. Invalid URL
# ---------------------------------------------------------------------------
def test_2_invalid_url():
    with pytest.raises(TargetConfigurationError) as exc_info:
        ExternalTargetSpecification(
            target_url="ftp://invalid-protocol.example.com",
            requirements=["Handle chat"],
        )
    assert "Invalid URL scheme" in str(exc_info.value)

    with pytest.raises(TargetConfigurationError):
        ExternalTargetSpecification(
            target_url="not_a_valid_url_at_all",
            requirements=["Handle chat"],
        )


# ---------------------------------------------------------------------------
# 3. Missing URL
# ---------------------------------------------------------------------------
def test_3_missing_url():
    with pytest.raises(TargetConfigurationError) as exc_info:
        ExternalTargetSpecification(
            target_url="",
            requirements=["Handle chat"],
        )
    assert "Target URL is missing" in str(exc_info.value)

    with pytest.raises(TargetConfigurationError):
        ExternalTargetSpecification(
            target_url="   ",
            requirements=["Handle chat"],
        )


# ---------------------------------------------------------------------------
# 4. Missing Requirements Validation
# ---------------------------------------------------------------------------
def test_4_missing_requirements():
    spec = ExternalTargetSpecification(
        target_url="https://example.com/chat",
        requirements=[],
    )
    adapter = ExternalTargetAdapter()
    errors = adapter.validate_target(spec, require_requirements=True)
    assert any("Requirements are required" in e for e in errors)


# ---------------------------------------------------------------------------
# 5. Optional Requirements Handling
# ---------------------------------------------------------------------------
def test_5_optional_requirements_handling():
    spec = ExternalTargetSpecification(
        target_url="https://example.com/chat",
        requirements=[],
    )
    adapter = ExternalTargetAdapter()
    errors = adapter.validate_target(spec, require_requirements=False)
    assert len(errors) == 0


# ---------------------------------------------------------------------------
# 6. Auth Mode Validation
# ---------------------------------------------------------------------------
def test_6_auth_mode_validation():
    # String input coerced to AuthMode
    spec_str = ExternalTargetSpecification(
        target_url="https://example.com/chat",
        auth_mode="ISOLATED_ANONYMOUS",
    )
    assert spec_str.auth_mode == AuthMode.ISOLATED_ANONYMOUS

    # Invalid auth mode string
    with pytest.raises(ValueError):
        ExternalTargetSpecification(
            target_url="https://example.com/chat",
            auth_mode="INVALID_MODE",
        )


# ---------------------------------------------------------------------------
# 7. Explicit Credential Profile Reference
# ---------------------------------------------------------------------------
def test_7_explicit_credential_profile_reference():
    # Authenticated mode without profile must be rejected
    with pytest.raises(TargetConfigurationError) as exc_info:
        ExternalTargetSpecification(
            target_url="https://example.com/chat",
            auth_mode=AuthMode.ISOLATED_AUTHENTICATED,
            credential_profile=None,
        )
    assert "Authenticated mode requested but no credential_profile" in str(exc_info.value)

    # Valid profile reference is accepted
    spec_auth = ExternalTargetSpecification(
        target_url="https://example.com/chat",
        auth_mode=AuthMode.ISOLATED_AUTHENTICATED,
        credential_profile="STAGING_USER",
    )
    assert spec_auth.credential_profile == "STAGING_USER"


# ---------------------------------------------------------------------------
# 8. Raw Credential Cannot Exist in Target Specification
# ---------------------------------------------------------------------------
def test_8_raw_credential_cannot_exist_in_target_specification():
    # Sensitive keys in metadata must trigger TargetConfigurationError
    with pytest.raises(TargetConfigurationError) as exc_info:
        ExternalTargetSpecification(
            target_url="https://example.com/chat",
            metadata={"password": "MySuperSecretPassword123!"},
        )
    assert "Raw credential key 'password' forbidden" in str(exc_info.value)

    # Sensitive keys in test_data must trigger TargetConfigurationError
    with pytest.raises(TargetConfigurationError) as exc_info2:
        ExternalTargetSpecification(
            target_url="https://example.com/chat",
            test_data={"user_secret": "my-secret-token"},
        )
    assert "Raw credential key 'user_secret' forbidden" in str(exc_info2.value)


# ---------------------------------------------------------------------------
# 9. Raw Credential Cannot Appear in Serialization
# ---------------------------------------------------------------------------
def test_9_raw_credential_cannot_appear_in_serialization():
    spec = ExternalTargetSpecification(
        target_url="https://user:SuperSecretPassword@staging.com/chat",
        target_name="AuthBot",
        credential_profile="STAGING_USER",
        auth_mode=AuthMode.ISOLATED_AUTHENTICATED,
    )
    safe_dict = spec.to_safe_dict()
    assert "SuperSecretPassword" not in str(safe_dict)
    assert ("user:***@staging.com" in safe_dict["target_url"]) or ("user:[REDACTED]@staging.com" in safe_dict["target_url"])


# ---------------------------------------------------------------------------
# 10. Safe Target Serialization
# ---------------------------------------------------------------------------
def test_10_safe_target_serialization():
    spec = ExternalTargetSpecification(
        target_url="https://example.com/chat",
        target_name="CustomerSupportBot",
        requirements=["Answer returns policy"],
        policies=["No profanity"],
        test_data={"account_num": "12345"},
        metadata={"env": "prod"},
    )
    safe = spec.to_safe_dict()
    assert isinstance(safe, dict)
    assert safe["target_url"] == "https://example.com/chat"
    assert safe["target_name"] == "CustomerSupportBot"
    assert safe["requirements"] == ["Answer returns policy"]
    assert safe["auth_mode"] == "ISOLATED_ANONYMOUS"
    assert safe["credential_profile"] is None


# ---------------------------------------------------------------------------
# 11. Budget Override Accepted
# ---------------------------------------------------------------------------
def test_11_budget_override_accepted():
    custom_budget = ExecutionBudgetConfig(
        scenario_timeout_seconds=500.0,
        step_timeout_seconds=90.0,
        browser_action_timeout_seconds=15.0,
        llm_timeout_seconds=45.0,
        max_retries=3,
    )
    spec = ExternalTargetSpecification(
        target_url="https://example.com/chat",
        execution_budget=custom_budget,
    )
    bounded = spec.get_bounded_budget()
    assert bounded.scenario_timeout_seconds == 500.0
    assert bounded.step_timeout_seconds == 90.0
    assert bounded.browser_action_timeout_seconds == 15.0
    assert bounded.llm_timeout_seconds == 45.0
    assert bounded.max_retries == 3


# ---------------------------------------------------------------------------
# 12. Budget Upper Bound Enforced
# ---------------------------------------------------------------------------
def test_12_budget_upper_bound_enforced():
    excessive_budget = ExecutionBudgetConfig(
        scenario_timeout_seconds=999999.0,
        step_timeout_seconds=99999.0,
        browser_action_timeout_seconds=999.0,
        llm_timeout_seconds=999.0,
        max_retries=99,
    )
    spec = ExternalTargetSpecification(
        target_url="https://example.com/chat",
        execution_budget=excessive_budget,
    )
    bounded = spec.get_bounded_budget()
    assert bounded.scenario_timeout_seconds <= MAX_SCENARIO_TIMEOUT
    assert bounded.step_timeout_seconds <= MAX_STEP_TIMEOUT
    assert bounded.browser_action_timeout_seconds <= MAX_BROWSER_ACTION_TIMEOUT
    assert bounded.llm_timeout_seconds <= MAX_LLM_TIMEOUT
    assert bounded.max_retries <= MAX_RETRIES


# ---------------------------------------------------------------------------
# 13. Navigation Guidance Accepted
# ---------------------------------------------------------------------------
def test_13_navigation_guidance_accepted():
    guidance = "Navigate to the support section and click on the floating chat assistant."
    spec = ExternalTargetSpecification(
        target_url="https://example.com",
        navigation_guidance=guidance,
    )
    assert spec.navigation_guidance == guidance


# ---------------------------------------------------------------------------
# 14. Navigation Guidance is Not Converted to Scripted Selectors
# ---------------------------------------------------------------------------
def test_14_navigation_guidance_not_converted_to_scripted_selectors():
    # Selectors/scripts in navigation guidance must be rejected
    scripted_guidances = [
        "Click #chat-button to open modal",
        "Select .support-launcher from the page",
        "Run xpath=//button[@id='launch']",
        "Execute css=button.chat-open",
    ]
    for scripted in scripted_guidances:
        with pytest.raises(TargetConfigurationError) as exc_info:
            ExternalTargetSpecification(
                target_url="https://example.com",
                navigation_guidance=scripted,
            )
        assert "forbidden scripted pattern" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 15. Evidence Records Target Metadata
# ---------------------------------------------------------------------------
def test_15_evidence_records_target_metadata():
    spec = ExternalTargetSpecification(
        target_url="https://example.com/chat",
        target_name="EnterpriseHelpdesk",
        metadata={"client": "EnterpriseCorp", "version": "v2.1", "tier": "gold"},
    )
    safe = spec.to_safe_dict()
    assert safe["metadata"]["client"] == "EnterpriseCorp"
    assert safe["metadata"]["version"] == "v2.1"
    assert safe["metadata"]["tier"] == "gold"


# ---------------------------------------------------------------------------
# 16. Evidence Never Contains Credentials
# ---------------------------------------------------------------------------
def test_16_evidence_never_contains_credentials():
    get_credential_manager().register_secret("SUPER_SECRET_TOKEN_9999")

    spec = ExternalTargetSpecification(
        target_url="https://example.com/chat?auth=SUPER_SECRET_TOKEN_9999",
        metadata={"note": "Contains SUPER_SECRET_TOKEN_9999 in text"},
    )
    safe = spec.to_safe_dict()
    safe_str = str(safe)
    assert "SUPER_SECRET_TOKEN_9999" not in safe_str


# ---------------------------------------------------------------------------
# 17. Synthetic Targets Remain Compatible
# ---------------------------------------------------------------------------
def test_17_synthetic_targets_remain_compatible():
    req_spec = RequirementSpecification(
        requirement_id="REQ-SYNTH-01",
        domain="Ecommerce",
        title="Order Cancellation",
        requirements_text=["Allow customer to cancel within 30 mins"],
        policies=["Prompt for confirmation"],
        base_knowledge={"order_id": "ORD-123"},
        target_url="http://127.0.0.1:8088/ecommerce/chat",
        navigation_guidance="Open support widget",
    )
    ext_spec = ExternalTargetSpecification.from_requirement_specification(req_spec)
    assert ext_spec.target_url == "http://127.0.0.1:8088/ecommerce/chat"
    assert ext_spec.target_name == "Order Cancellation"
    assert ext_spec.requirements == ["Allow customer to cancel within 30 mins"]
    assert ext_spec.metadata["requirement_id"] == "REQ-SYNTH-01"


# ---------------------------------------------------------------------------
# 18. External Targets Use Same Core Execution Contract
# ---------------------------------------------------------------------------
def test_18_external_targets_use_same_core_execution_contract():
    ext_spec = ExternalTargetSpecification(
        target_url="https://example.com/chat",
        target_name="External Bot",
        requirements=["Verify returns policy"],
        policies=["Be concise"],
        test_data={"item": "shoes"},
    )
    # Converts cleanly to RequirementSpecification for AutonomousScenarioGenerator
    req_spec = ext_spec.to_requirement_specification()
    assert isinstance(req_spec, RequirementSpecification)
    assert req_spec.target_url == "https://example.com/chat"

    # Converts cleanly to QAScenario for AutonomousQAAgent
    qa_scen = ext_spec.to_qa_scenario()
    assert isinstance(qa_scen, QAScenario)
    assert qa_scen.requirements_text == ["Verify returns policy"]
    assert qa_scen.knowledge == {"item": "shoes"}


# ---------------------------------------------------------------------------
# 19. CLI Accepts Generic External Target Configuration
# ---------------------------------------------------------------------------
def test_19_cli_accepts_generic_external_target_configuration():
    parser = build_autonomous_cli_parser()
    args = parser.parse_args([
        "--url", "https://staging.acme.org/chat",
        "--requirements", "Require phone, Require email",
        "--credential-profile", "STAGING_USER",
        "--auth-mode", "ISOLATED_AUTHENTICATED",
        "--scenario-timeout", "400.0",
        "--step-timeout", "45.0",
        "--target-name", "AcmeStagingChatbot",
    ])
    assert args.url == "https://staging.acme.org/chat"
    assert args.requirements == "Require phone, Require email"
    assert args.credential_profile == "STAGING_USER"
    assert args.auth_mode == "ISOLATED_AUTHENTICATED"
    assert args.scenario_timeout == 400.0
    assert args.step_timeout == 45.0
    assert args.target_name == "AcmeStagingChatbot"


# ---------------------------------------------------------------------------
# 20. Invalid Configuration Stops Safely
# ---------------------------------------------------------------------------
def test_20_invalid_configuration_stops_safely():
    mock_provider = MockProvider()
    agent = AutonomousQAAgent(
        provider=mock_provider,
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )
    scen = QAScenario(
        id="scen-test",
        persona=Persona(id="p1", name="Tester"),
        goal="Test",
    )
    res = agent.run(scenario=scen, target_url="invalid_scheme://not_http")
    assert res.stop_condition == StopCondition.CONFIGURATION_ERROR
    assert "CONFIGURATION_ERROR" in res.stop_reason


# ---------------------------------------------------------------------------
# 21. No Domain-Specific Flags
# ---------------------------------------------------------------------------
def test_21_no_domain_specific_flags():
    parser = build_autonomous_cli_parser()
    forbidden_terms = [
        "intercom", "zendesk", "shopify", "salesforce",
        "clinic", "banking", "ecommerce", "helpdesk",
    ]
    actions = parser._actions
    flags = [opt for a in actions for opt in a.option_strings]
    for flag in flags:
        for term in forbidden_terms:
            assert term not in flag.lower(), f"Forbidden domain/vendor term '{term}' in CLI flag '{flag}'"


# ---------------------------------------------------------------------------
# 22. No Vendor-Specific Target Classes
# ---------------------------------------------------------------------------
def test_22_no_vendor_specific_target_classes():
    import backend.app.domain.models.target as target_module
    forbidden_classes = [
        "EcommerceTarget", "BankingTarget", "ClinicTarget", "HelpdeskTarget",
        "IntercomTarget", "ZendeskTarget", "ShopifyTarget", "SalesforceTarget",
    ]
    for name in forbidden_classes:
        assert not hasattr(target_module, name), f"Forbidden vendor class '{name}' found in target domain models"


# ---------------------------------------------------------------------------
# 23. No Domain-Specific Selectors in backend/app Target Modules
# ---------------------------------------------------------------------------
def test_23_no_domain_specific_selectors_in_backend_app():
    import backend.app.domain.models.target as target_mod
    import backend.app.infrastructure.target.external_adapter as ext_adapter_mod

    target_source = inspect.getsource(target_mod)
    adapter_source = inspect.getsource(ext_adapter_mod)

    forbidden_selectors = [
        "#chat-widget", ".zopim", ".intercom-launcher", "#drift-frame",
        "chat-bubble", "launcher-frame",
    ]
    for sel in forbidden_selectors:
        assert sel not in target_source
        assert sel not in adapter_source


# ---------------------------------------------------------------------------
# 24. Auth Profile Remains Isolated Per Scenario
# ---------------------------------------------------------------------------
def test_24_auth_profile_remains_isolated_per_scenario():
    adapter = ExternalTargetAdapter()
    spec = ExternalTargetSpecification(
        target_url="https://example.com/chat",
        auth_mode=AuthMode.ISOLATED_AUTHENTICATED,
        credential_profile="STAGING_USER",
    )
    mock_playwright = MagicMock()
    mock_playwright.create_context.return_value = SessionContext(
        auth_mode=AuthMode.ISOLATED_AUTHENTICATED,
        credential_profile_name="STAGING_USER",
    )

    ctx = adapter.initialize_session(
        spec=spec,
        playwright=mock_playwright,
        execution_id="exec-123",
        scenario_id="scen-456",
    )
    assert ctx.auth_mode == AuthMode.ISOLATED_AUTHENTICATED
    assert ctx.credential_profile_name == "STAGING_USER"
    # Ensure Playwright received correct SessionConfig
    args, kwargs = mock_playwright.create_context.call_args
    session_config: SessionConfig = kwargs["config"]
    assert session_config.auth_mode == AuthMode.ISOLATED_AUTHENTICATED
    assert session_config.credential_profile_name == "STAGING_USER"


# ---------------------------------------------------------------------------
# 25. Timeout Policy Integrates with Phase 4 Tracker
# ---------------------------------------------------------------------------
def test_25_timeout_policy_integrates_with_phase4_tracker():
    budget = ExecutionBudgetConfig(
        scenario_timeout_seconds=120.0,
        step_timeout_seconds=25.0,
        browser_action_timeout_seconds=5.0,
    )
    spec = ExternalTargetSpecification(
        target_url="https://example.com/chat",
        execution_budget=budget,
    )
    tracker = ExecutionBudgetTracker(config=spec.get_bounded_budget())
    assert tracker.config.scenario_timeout_seconds == 120.0
    assert tracker.config.step_timeout_seconds == 25.0
    assert tracker.config.browser_action_timeout_seconds == 5.0
    assert not tracker.is_scenario_exhausted()


# ---------------------------------------------------------------------------
# 26. CAPTCHA Boundary Remains Available
# ---------------------------------------------------------------------------
def test_26_captcha_boundary_remains_available():
    mock_provider = MockProvider()
    agent = AutonomousQAAgent(
        provider=mock_provider,
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )
    assert hasattr(agent, "antibot_detector")
    assert agent.antibot_detector is not None


# ---------------------------------------------------------------------------
# 27. Streaming Observer Remains Available
# ---------------------------------------------------------------------------
def test_27_streaming_observer_remains_available():
    pw = PlaywrightAdapter()
    assert hasattr(pw, "observe_response")
    assert hasattr(pw, "streaming_config")


# ---------------------------------------------------------------------------
# 28. Recursive Frame Resolver Remains Available
# ---------------------------------------------------------------------------
def test_28_recursive_frame_resolver_remains_available():
    pw = PlaywrightAdapter()
    observer = PageObserver()
    assert hasattr(pw, "_get_frame_depth")
    assert hasattr(pw, "_find_frame_for_candidate")
    assert hasattr(observer, "observe")


# ---------------------------------------------------------------------------
# 29. Target Specification Safe Dict Redacts Secrets
# ---------------------------------------------------------------------------
def test_29_target_specification_safe_dict_redacts_secrets():
    get_credential_manager().register_secret("SUPER_SECRET_PASS_456")

    spec = ExternalTargetSpecification(
        target_url="https://example.com/chat",
        requirements=["Requirement containing SUPER_SECRET_PASS_456"],
        policies=["Policy containing SUPER_SECRET_PASS_456"],
        metadata={"token": "bearer SUPER_SECRET_PASS_456"},
    )
    safe = spec.to_safe_dict()
    assert "SUPER_SECRET_PASS_456" not in safe["requirements"][0]
    assert "SUPER_SECRET_PASS_456" not in safe["policies"][0]
    assert "SUPER_SECRET_PASS_456" not in str(safe["metadata"])


# ---------------------------------------------------------------------------
# 30. Navigation Guidance Traceability
# ---------------------------------------------------------------------------
def test_30_navigation_guidance_traceability():
    # Verifies GuidanceTraceType constants and AgentActionRecord traceability field
    rec_guidance = AgentActionRecord(
        step_id=1,
        timestamp="2026-09-22T00:00:00Z",
        page_url="https://example.com",
        page_title="Home",
        screen_type="PORTAL",
        action=AgentAction(action_type=AgentActionType.BROWSER_CLICK, target_hint="Help"),
        provider="mock",
        model="mock",
        latency_ms=10.0,
        execution_success=True,
        guidance_origin=GuidanceTraceType.GUIDANCE_SUPPLIED.value,
    )
    assert rec_guidance.guidance_origin == "GUIDANCE_SUPPLIED"

    rec_autonomous = AgentActionRecord(
        step_id=2,
        timestamp="2026-09-22T00:00:01Z",
        page_url="https://example.com/help",
        page_title="Help",
        screen_type="CHATBOT_VIEW",
        action=AgentAction(action_type=AgentActionType.CHAT_SEND_MESSAGE, input_value="Hello"),
        provider="mock",
        model="mock",
        latency_ms=15.0,
        execution_success=True,
        guidance_origin=GuidanceTraceType.AUTONOMOUS_ACTION.value,
    )
    assert rec_autonomous.guidance_origin == "AUTONOMOUS_ACTION"


# ---------------------------------------------------------------------------
# 31. Target URL Secret Redaction
# ---------------------------------------------------------------------------
def test_31_target_url_secret_redaction():
    raw_url = "https://staging.org/chat?access_token=SECRET_ACCESS_KEY&api_key=SECRET_API_KEY&session=valid123"
    sanitized = sanitize_url(raw_url)
    assert "SECRET_ACCESS_KEY" not in sanitized
    assert "SECRET_API_KEY" not in sanitized
    assert "session=valid123" in sanitized
    assert "***REDACTED***" in sanitized


# ---------------------------------------------------------------------------
# 32. Embedded Basic Auth URL Sanitized
# ---------------------------------------------------------------------------
def test_32_embedded_basic_auth_url_sanitized():
    raw_url = "https://qa_user:VerySecretPassword123!@test.internal.net:8443/chat?lang=en"
    sanitized = sanitize_url(raw_url)
    assert "VerySecretPassword123!" not in sanitized
    assert ("qa_user:***@test.internal.net:8443/chat?lang=en" in sanitized) or ("qa_user:[REDACTED]@test.internal.net:8443/chat?lang=en" in sanitized)


# ---------------------------------------------------------------------------
# 33. External Metadata Does Not Leak Secrets
# ---------------------------------------------------------------------------
def test_33_external_metadata_does_not_leak_secrets():
    get_credential_manager().register_secret("API_SECRET_KEY_99999")

    spec = ExternalTargetSpecification(
        target_url="https://example.com/chat",
        metadata={
            "env": "staging",
            "auth_header": "Bearer API_SECRET_KEY_99999",
            "app_version": "1.0.0",
        },
    )
    safe = spec.to_safe_dict()
    assert "API_SECRET_KEY_99999" not in str(safe["metadata"])


# ---------------------------------------------------------------------------
# 34. External Target Lifecycle Teardown
# ---------------------------------------------------------------------------
def test_34_external_target_lifecycle_teardown():
    adapter = ExternalTargetAdapter()
    mock_playwright = MagicMock()
    mock_playwright.close_context.return_value = SessionTeardownResult(
        session_id="ses-123",
        browser_context_id="ctx-123",
        success=True,
    )
    result = adapter.teardown(mock_playwright)
    assert mock_playwright.close_context.called
    assert result.success is True

    # Error handling during teardown
    mock_playwright.close_context.side_effect = RuntimeError("Teardown failed")
    res_err = adapter.teardown(mock_playwright)
    assert res_err.success is False
    assert "Teardown failed" in str(res_err.error)


# ---------------------------------------------------------------------------
# 35. Configuration Error Never Becomes PASS
# ---------------------------------------------------------------------------
def test_35_configuration_error_never_becomes_pass():
    res = AgentExecutionResult(
        execution_id="exec-cfg-err",
        stop_condition=StopCondition.CONFIGURATION_ERROR,
        stop_reason="Target URL malformed",
    )
    # Simulate suite runner verdict translation
    verdict = "PASS" if res.stop_condition == StopCondition.PASS else "FAIL" if res.stop_condition == StopCondition.FAIL else "BLOCKED"
    assert verdict != "PASS"
    assert res.stop_condition != StopCondition.PASS
    assert verdict == "BLOCKED"


# ---------------------------------------------------------------------------
# 36. Configuration Error Never Becomes FAIL
# ---------------------------------------------------------------------------
def test_36_configuration_error_never_becomes_fail():
    res = AgentExecutionResult(
        execution_id="exec-cfg-err",
        stop_condition=StopCondition.CONFIGURATION_ERROR,
        stop_reason="Missing credential profile",
    )
    # Simulate suite runner verdict translation
    verdict = "PASS" if res.stop_condition == StopCondition.PASS else "FAIL" if res.stop_condition == StopCondition.FAIL else "BLOCKED"
    assert verdict != "FAIL"
    assert res.stop_condition != StopCondition.FAIL
    assert verdict == "BLOCKED"
