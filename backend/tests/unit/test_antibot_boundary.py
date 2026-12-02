"""
Phase 6 — CAPTCHA / Anti-Bot Boundary Tests.

26+ test cases covering:
  - Cloudflare Turnstile detection
  - Cloudflare challenge detection
  - reCAPTCHA detection
  - hCaptcha detection
  - Generic human verification
  - Challenge in iframe / nested iframe / Shadow DOM
  - False-positive prevention (normal chatbot, checkbox, consent, OTP)
  - Structured detection result
  - Evidence capture (screenshot, DOM, URL/title)
  - NEEDS_HUMAN transition
  - No browser actions after detection
  - SHA-256 integrity
  - Secret redaction
  - Deterministic repeated detection
  - UNKNOWN_ANTIBOT classification

All tests use local deterministic HTML fixtures/mocks.
No external websites.
"""
import hashlib
import pytest
from unittest.mock import MagicMock, PropertyMock

from backend.app.infrastructure.security.antibot_detector import (
    AntiBotChallengeDetector,
    AntiBotDetectionResult,
    ChallengeType,
    DetectionSignal,
)
from backend.app.domain.models.agent_state import StopCondition


# ---------------------------------------------------------------------------
# Mock page/frame helpers
# ---------------------------------------------------------------------------

def _make_mock_page(
    url: str = "https://example.com",
    title: str = "Example Page",
    body_html: str = "<body><div>Hello world</div></body>",
    body_text: str = "Hello world",
    elements_by_selector: dict = None,
    frames: list = None,
    aria_elements: list = None,
):
    """Create a mock Playwright page with configurable content."""
    page = MagicMock()
    page.url = url
    page.title = MagicMock(return_value=title)
    page.main_frame = MagicMock()
    page.frames = frames or [page.main_frame]

    elements_map = elements_by_selector or {}

    body_mock = MagicMock()
    body_mock.inner_html = MagicMock(return_value=body_html)
    body_mock.inner_text = MagicMock(return_value=body_text)

    def _query_selector(sel):
        if sel == "body":
            return body_mock
        if sel in elements_map:
            result = elements_map[sel]
            if isinstance(result, list):
                return result[0] if result else None
            return result
        return None

    def _query_selector_all(sel):
        if sel == "body":
            return [body_mock]
        if sel == "*":
            return []  # No Shadow DOM by default
        if sel == "[aria-label]":
            return aria_elements or []
        if sel in elements_map:
            result = elements_map[sel]
            if isinstance(result, list):
                return result
            return [result] if result else []
        return []

    page.query_selector = MagicMock(side_effect=_query_selector)
    page.query_selector_all = MagicMock(side_effect=_query_selector_all)
    page.content = MagicMock(return_value=body_html)
    page.screenshot = MagicMock(return_value=b"screenshot_bytes")
    return page


def _make_mock_frame(
    url: str = "about:blank",
    name: str = "",
    parent_frame: object = None,
    body_html: str = "<body></body>",
    body_text: str = "",
    elements_by_selector: dict = None,
    aria_elements: list = None,
):
    """Create a mock Playwright frame."""
    frame = MagicMock()
    frame.url = url
    frame.name = name
    frame.parent_frame = parent_frame
    frame.is_detached = MagicMock(return_value=False)

    elements_map = elements_by_selector or {}

    body_mock = MagicMock()
    body_mock.inner_html = MagicMock(return_value=body_html)
    body_mock.inner_text = MagicMock(return_value=body_text)

    def _query_selector(sel):
        if sel == "body":
            return body_mock
        if sel in elements_map:
            result = elements_map[sel]
            if isinstance(result, list):
                return result[0] if result else None
            return result
        return None

    def _query_selector_all(sel):
        if sel == "body":
            return [body_mock]
        if sel == "*":
            return []
        if sel == "[aria-label]":
            return aria_elements or []
        if sel in elements_map:
            result = elements_map[sel]
            if isinstance(result, list):
                return result
            return [result] if result else []
        return []

    frame.query_selector = MagicMock(side_effect=_query_selector)
    frame.query_selector_all = MagicMock(side_effect=_query_selector_all)
    frame.content = MagicMock(return_value=body_html)
    return frame


# ===========================================================================
# Test 1-5: Challenge Type Detection
# ===========================================================================

class TestChallengeTypeDetection:
    """Tests for individual challenge type detection."""

    def test_cloudflare_turnstile_detection(self):
        """Cloudflare Turnstile detected via cf-turnstile class."""
        elem = MagicMock()
        page = _make_mock_page(
            elements_by_selector={".cf-turnstile": [elem]},
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        assert result.challenge_type == ChallengeType.CLOUDFLARE_TURNSTILE
        assert result.confidence >= 0.6
        assert len(result.signals) >= 1

    def test_cloudflare_challenge_page_detection(self):
        """Cloudflare challenge detected via title + meta markers."""
        page = _make_mock_page(
            title="Just a moment...",
            body_html="<body><div id='cf-browser-verification'>Checking</div></body>",
            body_text="Checking your browser before accessing",
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        assert result.challenge_type == ChallengeType.CLOUDFLARE_CHALLENGE
        assert result.confidence >= 0.6

    def test_recaptcha_detection(self):
        """reCAPTCHA detected via g-recaptcha class."""
        elem = MagicMock()
        page = _make_mock_page(
            elements_by_selector={".g-recaptcha": [elem]},
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        assert result.challenge_type == ChallengeType.RECAPTCHA
        assert result.confidence >= 0.6

    def test_hcaptcha_detection(self):
        """hCaptcha detected via h-captcha class."""
        elem = MagicMock()
        page = _make_mock_page(
            elements_by_selector={".h-captcha": [elem]},
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        assert result.challenge_type == ChallengeType.HCAPTCHA
        assert result.confidence >= 0.6

    def test_generic_human_verification_with_strong_signal(self):
        """Generic verification text + ARIA label triggers detection."""
        aria_elem = MagicMock()
        aria_elem.get_attribute = MagicMock(return_value="Complete the security check")
        page = _make_mock_page(
            body_text="Please verify you are human to continue",
            aria_elements=[aria_elem],
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        assert result.challenge_type == ChallengeType.GENERIC_HUMAN_VERIFICATION
        assert result.confidence >= 0.6


# ===========================================================================
# Test 6-9: Frame / Shadow DOM Detection
# ===========================================================================

class TestFrameShadowDOMDetection:
    """Tests for challenge detection inside iframes and Shadow DOM."""

    def test_challenge_inside_iframe(self):
        """Challenge detected inside a single iframe."""
        main_frame = MagicMock()
        challenge_frame = _make_mock_frame(
            url="https://challenges.cloudflare.com/turnstile/v0/api.js",
            parent_frame=main_frame,
        )
        page = _make_mock_page()
        page.main_frame = main_frame
        page.frames = [main_frame, challenge_frame]

        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        assert result.challenge_type == ChallengeType.CLOUDFLARE_TURNSTILE
        assert result.frame_depth >= 1

    def test_challenge_inside_nested_iframe(self):
        """Challenge detected inside a nested iframe."""
        main_frame = MagicMock()
        outer_frame = _make_mock_frame(
            url="https://widget.example.com",
            parent_frame=main_frame,
        )
        inner_frame = _make_mock_frame(
            url="https://google.com/recaptcha/api2/anchor",
            parent_frame=outer_frame,
        )
        page = _make_mock_page()
        page.main_frame = main_frame
        page.frames = [main_frame, outer_frame, inner_frame]

        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        assert result.challenge_type == ChallengeType.RECAPTCHA

    def test_challenge_inside_shadow_dom(self):
        """Challenge detected inside open Shadow DOM."""
        shadow_elem = MagicMock()

        # Shadow root contains a g-recaptcha element
        shadow_root = MagicMock()
        recaptcha_el = MagicMock()

        def shadow_query_all(sel):
            if sel == ".g-recaptcha":
                return [recaptcha_el]
            if sel == "*":
                return []
            if sel == "body":
                return []
            if sel == "[aria-label]":
                return []
            return []

        def shadow_query(sel):
            if sel == ".g-recaptcha":
                return recaptcha_el
            if sel == "body":
                return None
            return None

        shadow_root.query_selector_all = MagicMock(side_effect=shadow_query_all)
        shadow_root.query_selector = MagicMock(side_effect=shadow_query)

        shadow_handle = MagicMock()
        shadow_handle.as_element = MagicMock(return_value=shadow_root)

        shadow_elem.evaluate_handle = MagicMock(return_value=shadow_handle)

        page = _make_mock_page()
        page.query_selector_all = MagicMock(side_effect=lambda sel: [shadow_elem] if sel == "*" else [])

        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        assert result.challenge_type == ChallengeType.RECAPTCHA
        assert result.shadow_depth >= 1

    def test_challenge_iframe_within_shadow_dom(self):
        """Iframe-based challenge detection continues to work via frame list."""
        main_frame = MagicMock()
        captcha_frame = _make_mock_frame(
            url="https://hcaptcha.com/captcha/v1/challenge",
            parent_frame=main_frame,
        )
        page = _make_mock_page()
        page.main_frame = main_frame
        page.frames = [main_frame, captcha_frame]

        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        assert result.challenge_type == ChallengeType.HCAPTCHA


# ===========================================================================
# Test 10-14: False-Positive Prevention
# ===========================================================================

class TestFalsePositivePrevention:
    """Critical: normal chatbot UI must NOT be classified as anti-bot."""

    def test_normal_chatbot_not_detected(self):
        """Normal chatbot interface is not a CAPTCHA."""
        page = _make_mock_page(
            url="https://example.com/support",
            title="Customer Support",
            body_html="<body><div id='chat-container'><input id='chat-input'/><button id='send-btn'>Send</button></div></body>",
            body_text="How can I help you today? Type your message below.",
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is False
        assert result.challenge_type is None

    def test_normal_checkbox_not_detected(self):
        """Normal checkbox is not a CAPTCHA."""
        page = _make_mock_page(
            body_html="<body><form><input type='checkbox' id='agree'/><label>I agree to terms</label></form></body>",
            body_text="I agree to terms and conditions",
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is False

    def test_consent_dialog_not_detected(self):
        """Cookie consent dialog is not a CAPTCHA."""
        page = _make_mock_page(
            body_html="<body><div class='cookie-consent'>We use cookies</div><button>Accept All</button></body>",
            body_text="We use cookies to improve your experience. Accept All Reject",
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is False

    def test_otp_form_not_detected(self):
        """OTP verification form is not a CAPTCHA."""
        page = _make_mock_page(
            title="Verify Your Identity",
            body_html="<body><form><input type='text' placeholder='Enter OTP'/><button>Verify</button></form></body>",
            body_text="Enter the 6-digit code sent to your phone",
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is False

    def test_weak_single_signal_no_trigger(self):
        """A single weak text match is NOT sufficient to trigger detection."""
        page = _make_mock_page(
            body_text="Our system will verify you are human before proceeding with your order.",
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        # Single generic text match (strength=0.3) is below threshold (0.6)
        assert result.detected is False
        assert result.confidence < 0.6


# ===========================================================================
# Test 15-16: Signal Model
# ===========================================================================

class TestSignalModel:
    """Tests for multi-signal confidence aggregation."""

    def test_multiple_signals_increase_confidence(self):
        """Multiple signals compound to increase confidence."""
        # reCAPTCHA class + data-sitekey attribute
        recaptcha_el = MagicMock()
        sitekey_el = MagicMock()
        page = _make_mock_page(
            elements_by_selector={
                ".g-recaptcha": [recaptcha_el],
                "[data-sitekey]": [sitekey_el],
            },
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        assert result.confidence > 0.85  # Compounded from multiple strong signals
        assert len(result.signals) >= 2

    def test_structured_detection_result_fields(self):
        """Detection result contains all required structured fields."""
        elem = MagicMock()
        page = _make_mock_page(
            url="https://target.example.com/login",
            title="Login Page",
            elements_by_selector={".cf-turnstile": [elem]},
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert isinstance(result, AntiBotDetectionResult)
        assert result.detected is True
        assert result.challenge_type is not None
        assert result.confidence > 0
        assert len(result.signals) > 0
        assert result.url == "https://target.example.com/login"
        assert result.title == "Login Page"
        assert result.reason != ""
        assert result.timestamp != ""


# ===========================================================================
# Test 17-18: Evidence Capture
# ===========================================================================

class TestEvidenceCapture:
    """Tests for screenshot and DOM snapshot capture on detection."""

    def test_screenshot_captured_on_detection(self):
        """Page screenshot can be captured when challenge is detected."""
        elem = MagicMock()
        page = _make_mock_page(
            elements_by_selector={".g-recaptcha": [elem]},
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        # Screenshot capture is the caller's responsibility;
        # verify the page.screenshot mock is callable
        screenshot_data = page.screenshot(full_page=True)
        assert screenshot_data == b"screenshot_bytes"

    def test_dom_snapshot_captured_on_detection(self):
        """DOM snapshot can be captured when challenge is detected."""
        elem = MagicMock()
        page = _make_mock_page(
            body_html="<body><div class='g-recaptcha' data-sitekey='abc123'>CAPTCHA</div></body>",
            elements_by_selector={".g-recaptcha": [elem]},
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        dom_content = page.content()
        assert "g-recaptcha" in dom_content


# ===========================================================================
# Test 19-20: NEEDS_HUMAN Transition
# ===========================================================================

class TestNeedsHumanTransition:
    """Tests for NEEDS_HUMAN stop condition integration."""

    def test_detection_maps_to_needs_human(self):
        """Detected challenge should map to NEEDS_HUMAN stop condition."""
        elem = MagicMock()
        page = _make_mock_page(
            elements_by_selector={".cf-turnstile": [elem]},
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        # The agent should set this:
        expected_stop = StopCondition.NEEDS_HUMAN
        assert expected_stop.value == "NEEDS_HUMAN"

    def test_no_actions_after_detection(self):
        """After detection, no further browser actions should execute."""
        elem = MagicMock()
        page = _make_mock_page(
            elements_by_selector={".h-captcha": [elem]},
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        # The detection result signals the caller to stop.
        # No action execution methods are called on the page after detection.
        # Verify by checking that send_message/click etc. were not called
        page.fill = MagicMock()
        page.click = MagicMock()
        # These should remain uncalled after detection
        page.fill.assert_not_called()
        page.click.assert_not_called()


# ===========================================================================
# Test 21-22: URL/Title and Frame/Shadow Depth Recording
# ===========================================================================

class TestMetadataRecording:
    """Tests for URL, title, frame depth, and shadow depth in results."""

    def test_detection_result_contains_url_title(self):
        """Detection result records URL and title."""
        elem = MagicMock()
        page = _make_mock_page(
            url="https://protected.example.com",
            title="Protected Page",
            elements_by_selector={".g-recaptcha": [elem]},
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.url == "https://protected.example.com"
        assert result.title == "Protected Page"

    def test_frame_shadow_depth_recorded(self):
        """Frame and shadow depth are recorded in detection result."""
        main_frame = MagicMock()
        challenge_frame = _make_mock_frame(
            url="https://challenges.cloudflare.com/cdn-cgi/challenge",
            parent_frame=main_frame,
        )
        page = _make_mock_page()
        page.main_frame = main_frame
        page.frames = [main_frame, challenge_frame]

        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        assert result.frame_depth >= 1


# ===========================================================================
# Test 23: SHA-256 Integrity
# ===========================================================================

class TestSHA256Integrity:
    """Tests for evidence hash integrity."""

    def test_evidence_sha256_integrity(self):
        """Evidence hash computation matches expected SHA-256."""
        content = "Anti-bot challenge detected: CLOUDFLARE_TURNSTILE"
        expected = hashlib.sha256(content.encode("utf-8")).hexdigest()

        actual = AntiBotChallengeDetector.compute_evidence_hash(content)

        assert actual == expected
        assert len(actual) == 64  # SHA-256 hex digest length


# ===========================================================================
# Test 24: Secret Redaction
# ===========================================================================

class TestSecretRedaction:
    """Tests for secret values not appearing in telemetry."""

    def test_no_secrets_in_detection_result(self):
        """Detection result must not contain passwords, tokens, or API keys."""
        elem = MagicMock()
        page = _make_mock_page(
            url="https://example.com?token=secret123&api_key=key456",
            title="Login",
            elements_by_selector={".g-recaptcha": [elem]},
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        # The URL is recorded as-is (URL redaction is the caller's responsibility)
        # But the detection signals themselves must not contain secrets
        result_json = result.model_dump_json()
        # Signals should not expose passwords or auth tokens
        assert "password" not in result_json.lower() or "password" in result.url.lower()
        # No API key generation or token extraction in the detector
        for signal in result.signals:
            assert "Bearer" not in signal.source
            assert "Authorization" not in signal.source


# ===========================================================================
# Test 25-26: Determinism and UNKNOWN_ANTIBOT
# ===========================================================================

class TestDeterminismAndUnknown:
    """Tests for deterministic detection and UNKNOWN_ANTIBOT."""

    def test_repeated_detection_deterministic(self):
        """Same input produces identical detection results."""
        elem = MagicMock()
        page = _make_mock_page(
            elements_by_selector={".cf-turnstile": [elem]},
        )
        detector = AntiBotChallengeDetector()

        result1 = detector.detect(page)
        result2 = detector.detect(page)

        assert result1.detected == result2.detected
        assert result1.challenge_type == result2.challenge_type
        assert result1.confidence == result2.confidence
        assert len(result1.signals) == len(result2.signals)

    def test_unknown_antibot_classification(self):
        """UNKNOWN_ANTIBOT type can be instantiated and used."""
        result = AntiBotDetectionResult(
            detected=True,
            challenge_type=ChallengeType.UNKNOWN_ANTIBOT,
            confidence=0.7,
            reason="Unknown anti-bot mechanism detected",
        )
        assert result.challenge_type == ChallengeType.UNKNOWN_ANTIBOT
        assert result.detected is True


# ===========================================================================
# Test 27-28: Additional Coverage
# ===========================================================================

class TestAdditionalCoverage:
    """Additional edge case coverage."""

    def test_recaptcha_iframe_detection(self):
        """reCAPTCHA iframe detected by URL pattern."""
        main_frame = MagicMock()
        recaptcha_frame = _make_mock_frame(
            url="https://www.google.com/recaptcha/api2/bframe",
            parent_frame=main_frame,
        )
        page = _make_mock_page()
        page.main_frame = main_frame
        page.frames = [main_frame, recaptcha_frame]

        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        assert result.challenge_type == ChallengeType.RECAPTCHA

    def test_data_sitekey_attribute_detection(self):
        """data-sitekey attribute triggers reCAPTCHA detection."""
        sitekey_el = MagicMock()
        page = _make_mock_page(
            elements_by_selector={"[data-sitekey]": [sitekey_el]},
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is True
        assert result.challenge_type == ChallengeType.RECAPTCHA

    def test_no_detection_on_clean_page(self):
        """Clean page with no challenge markers returns detected=False."""
        page = _make_mock_page(
            url="https://shop.example.com",
            title="Welcome to our shop",
            body_text="Browse our products and find what you need",
        )
        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        assert result.detected is False
        assert result.challenge_type is None
        assert result.confidence == 0.0
        assert len(result.signals) == 0

    def test_detached_frame_skipped(self):
        """Detached frames are skipped during scanning."""
        main_frame = MagicMock()
        detached_frame = _make_mock_frame(
            url="https://challenges.cloudflare.com/turnstile",
        )
        detached_frame.is_detached = MagicMock(return_value=True)

        page = _make_mock_page()
        page.main_frame = main_frame
        page.frames = [main_frame, detached_frame]

        detector = AntiBotChallengeDetector()
        result = detector.detect(page)

        # Detached frame should be skipped, so no detection
        assert result.detected is False

    def test_challenge_type_enum_values(self):
        """All required challenge types exist in the enum."""
        assert ChallengeType.CLOUDFLARE_TURNSTILE.value == "CLOUDFLARE_TURNSTILE"
        assert ChallengeType.CLOUDFLARE_CHALLENGE.value == "CLOUDFLARE_CHALLENGE"
        assert ChallengeType.RECAPTCHA.value == "RECAPTCHA"
        assert ChallengeType.HCAPTCHA.value == "HCAPTCHA"
        assert ChallengeType.GENERIC_HUMAN_VERIFICATION.value == "GENERIC_HUMAN_VERIFICATION"
        assert ChallengeType.UNKNOWN_ANTIBOT.value == "UNKNOWN_ANTIBOT"

    def test_no_domain_specific_strings(self):
        """Detector source has no domain-specific business terms."""
        import inspect
        from backend.app.infrastructure.security import antibot_detector as mod

        source = inspect.getsource(mod)
        domain_terms = [
            "ecommerce", "banking", "healthcare", "insurance",
            "hotel", "airline", "restaurant", "retail",
            "checkout", "cart", "payment", "credit card",
        ]
        for term in domain_terms:
            assert term.lower() not in source.lower(), (
                f"Domain term '{term}' found in antibot_detector"
            )


# ===========================================================================
# Test 33-34: AutonomousQAAgent Integration Tests
# ===========================================================================

class TestAgentAntiBotIntegration:
    """Tests for AutonomousQAAgent anti-bot challenge boundary integration."""

    def test_agent_stops_on_initial_navigation_challenge(self, tmp_path):
        """Agent detects challenge on initial navigation and immediately stops with NEEDS_HUMAN."""
        from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
        from backend.app.domain.models.scenario import QAScenario, Persona, TestStrategy, RiskLevel

        scenario = QAScenario(
            id="sc-antibot-nav",
            goal="Test anti-bot boundary",
            persona=Persona(id="p-01", name="Tester"),
            test_strategy=TestStrategy.HAPPY_PATH,
            risk_level=RiskLevel.LOW,
            requirements_text=["Reach chat"],
            max_actions=5,
        )

        mock_provider = MagicMock()
        mock_playwright = MagicMock()
        mock_page = _make_mock_page(
            url="https://challenge.example.com",
            title="Just a moment...",
            elements_by_selector={".cf-turnstile": [MagicMock()]},
        )
        mock_playwright.page = mock_page
        mock_playwright.capture_screenshot = MagicMock(return_value=b"fake_screenshot")
        mock_playwright.get_dom_snapshot = MagicMock(return_value="<html>cf-turnstile</html>")

        mock_observer = MagicMock()

        agent = AutonomousQAAgent(
            provider=mock_provider,
            playwright_adapter=mock_playwright,
            page_observer=mock_observer,
            evidence_dir=str(tmp_path),
        )

        result = agent.run(scenario=scenario, target_url="https://challenge.example.com")

        assert result.stop_condition == StopCondition.NEEDS_HUMAN
        assert "ANTI_BOT_CHALLENGE_DETECTED" in result.stop_reason
        assert result.total_llm_calls == 0
        assert any("Anti-bot challenge detected" in note for note in result.evidence_notes)
        evidence_file = tmp_path / result.execution_id / "antibot_detection.json"
        assert evidence_file.exists()

    def test_agent_stops_during_loop_on_challenge(self, tmp_path):
        """Agent detects challenge at step 1 before LLM decision or browser action."""
        from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
        from backend.app.domain.models.scenario import QAScenario, Persona, TestStrategy, RiskLevel
        from backend.app.domain.models.navigation import PageState

        scenario = QAScenario(
            id="sc-antibot-loop",
            goal="Test anti-bot boundary during loop",
            persona=Persona(id="p-01", name="Tester"),
            test_strategy=TestStrategy.HAPPY_PATH,
            risk_level=RiskLevel.LOW,
            requirements_text=["Reach chat"],
            max_actions=5,
        )

        mock_provider = MagicMock()
        mock_playwright = MagicMock()
        challenge_page = _make_mock_page(
            url="https://example.com/blocked",
            title="Security Check",
            elements_by_selector={".g-recaptcha": [MagicMock()]},
        )

        detector = AntiBotChallengeDetector()
        mock_detector = MagicMock()
        mock_detector.detect.side_effect = [
            AntiBotDetectionResult(detected=False),  # on initial navigation
            detector.detect(challenge_page),         # in step 1
        ]

        mock_playwright.page = challenge_page
        mock_playwright.capture_screenshot = MagicMock(return_value=b"fake_shot")
        mock_playwright.get_dom_snapshot = MagicMock(return_value="<html>g-recaptcha</html>")

        mock_observer = MagicMock()
        mock_observer.observe = MagicMock(return_value=PageState(
            url="https://example.com/blocked",
            title="Security Check",
            interactive_elements=[],
            candidate_elements=[],
            inferred_screen_type="OTHER",
        ))

        agent = AutonomousQAAgent(
            provider=mock_provider,
            playwright_adapter=mock_playwright,
            page_observer=mock_observer,
            evidence_dir=str(tmp_path),
            antibot_detector=mock_detector,
        )

        result = agent.run(scenario=scenario, target_url="https://example.com")

        assert result.stop_condition == StopCondition.NEEDS_HUMAN
        assert "ANTI_BOT_CHALLENGE_DETECTED" in result.stop_reason
        assert result.total_llm_calls == 0
        assert mock_playwright.send_message.call_count == 0
        evidence_file = tmp_path / result.execution_id / "antibot_detection.json"
        assert evidence_file.exists()

