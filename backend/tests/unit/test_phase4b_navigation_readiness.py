"""
Unit tests for Phase 4B: LLM-First Navigation and Chatbot Readiness.

Verifies:
1. Generic chatbot page correctly classified as chatbot active / available.
2. Login page correctly classified as login wall.
3. Unrelated page correctly classified as unrelated.
4. Captcha page correctly classified as captcha / challenge.
5. Ambiguous page classified as unclear and rejected from blind navigation.
6. Element reference not in observation is rejected deterministically.
7. Hidden or disabled element reference is rejected deterministically.
8. Valid element reference proceeds to execution.
9. No keyword tables required to classify pages.
10. Legacy ChatbotReadinessDetector is not called during normal execution.
"""
import pytest
from unittest.mock import MagicMock, patch

from backend.app.domain.models.navigation import (
    PageState,
    UIElementCandidate,
    ScreenClassification,
    ChatReadinessState,
    NavigationReadinessDecision,
    ChatbotReadinessStatus,
)
from backend.app.application.navigation.readiness_detector import (
    LLMReadinessDetector,
    ChatbotReadinessDetector,
    validate_navigation_decision,
)
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.application.navigation.agent import NavigationAgent
from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.domain.models.agent_state import AgentState, AgentActionType


def test_1_generic_chatbot_page_classified_chat_active_and_available():
    """1. Generic chatbot page correctly classified as chatbot active / available."""
    provider = MockProvider()
    detector = LLMReadinessDetector(provider=provider)

    # A: Chat Active scenario
    page_active = PageState(
        url="https://example.com/support",
        title="Customer Support Chat",
        visible_text_summary="Hello! How can I assist you with your booking today?",
        interactive_elements=[
            UIElementCandidate(id="input-msg", tag_name="textarea", role="textbox", is_visible=True, is_enabled=True),
            UIElementCandidate(id="btn-send", tag_name="button", role="button", is_visible=True, is_enabled=True),
        ],
    )

    provider.structured_handlers["NavigationReadinessDecision"] = lambda prompt: NavigationReadinessDecision(
        screen_classification=ScreenClassification.CHAT_ACTIVE,
        chat_readiness=ChatReadinessState.READY,
        candidate_element_refs=["input-msg", "btn-send"],
        selected_element_id="input-msg",
        recommended_action="finish_navigation",
        confidence=0.98,
        reasoning="Open conversational chat surface with active input and send controls.",
    )

    decision = detector.assess_readiness(page_active)
    is_valid, err = validate_navigation_decision(decision, page_active)
    assert is_valid is True
    assert err is None
    assert decision.screen_classification == ScreenClassification.CHAT_ACTIVE
    assert decision.chat_readiness == ChatReadinessState.READY
    legacy_assessment = decision.to_legacy_assessment()
    assert legacy_assessment.status == ChatbotReadinessStatus.CHATBOT_READY

    # B: Chat Available (floating trigger button)
    page_available = PageState(
        url="https://example.com/home",
        title="Home",
        interactive_elements=[
            UIElementCandidate(id="chat-bubble-launcher", tag_name="button", role="button", is_visible=True, is_enabled=True),
        ],
    )

    provider.structured_handlers["NavigationReadinessDecision"] = lambda prompt: NavigationReadinessDecision(
        screen_classification=ScreenClassification.CHAT_AVAILABLE,
        chat_readiness=ChatReadinessState.NOT_READY,
        candidate_element_refs=["chat-bubble-launcher"],
        selected_element_id="chat-bubble-launcher",
        recommended_action="browser_click",
        confidence=0.92,
        reasoning="Floating chat bubble launcher present on page; needs click to open.",
    )

    decision2 = detector.assess_readiness(page_available)
    is_valid2, err2 = validate_navigation_decision(decision2, page_available)
    assert is_valid2 is True
    assert err2 is None
    assert decision2.screen_classification == ScreenClassification.CHAT_AVAILABLE
    assert decision2.chat_readiness == ChatReadinessState.NOT_READY
    assert decision2.to_legacy_assessment().status == ChatbotReadinessStatus.CHATBOT_CANDIDATE


def test_2_login_page_classified_as_login_wall():
    """2. Login page correctly classified as login wall."""
    provider = MockProvider()
    detector = LLMReadinessDetector(provider=provider)

    page_login = PageState(
        url="https://example.com/auth/login",
        title="Sign In to Your Account",
        interactive_elements=[
            UIElementCandidate(id="email-input", tag_name="input", role="textbox", is_visible=True, is_enabled=True),
            UIElementCandidate(id="pass-input", tag_name="input", role="textbox", is_visible=True, is_enabled=True),
            UIElementCandidate(id="submit-login", tag_name="button", role="button", is_visible=True, is_enabled=True),
        ],
    )

    provider.structured_handlers["NavigationReadinessDecision"] = lambda prompt: NavigationReadinessDecision(
        screen_classification=ScreenClassification.LOGIN_WALL,
        chat_readiness=ChatReadinessState.NOT_READY,
        candidate_element_refs=["email-input", "pass-input", "submit-login"],
        selected_element_id="email-input",
        recommended_action="browser_type",
        input_text="testuser@example.com",
        confidence=0.99,
        reasoning="Authentication required before user or chat can be accessed.",
    )

    decision = detector.assess_readiness(page_login)
    is_valid, err = validate_navigation_decision(decision, page_login)
    assert is_valid is True
    assert err is None
    assert decision.screen_classification == ScreenClassification.LOGIN_WALL
    assert decision.chat_readiness == ChatReadinessState.NOT_READY
    assert decision.to_legacy_assessment().status == ChatbotReadinessStatus.NAVIGATION_BLOCKED


def test_3_unrelated_page_classified_as_unrelated():
    """3. Unrelated page correctly classified as unrelated."""
    provider = MockProvider()
    detector = LLMReadinessDetector(provider=provider)

    page_unrelated = PageState(
        url="https://example.com/blog/recent-news",
        title="Industry Blog & Updates",
        visible_text_summary="Read the latest news and industry updates from our quarterly report.",
        interactive_elements=[
            UIElementCandidate(id="nav-link-about", tag_name="a", role="link", is_visible=True, is_enabled=True),
            UIElementCandidate(id="nav-link-careers", tag_name="a", role="link", is_visible=True, is_enabled=True),
        ],
    )

    provider.structured_handlers["NavigationReadinessDecision"] = lambda prompt: NavigationReadinessDecision(
        screen_classification=ScreenClassification.UNRELATED_PAGE,
        chat_readiness=ChatReadinessState.NOT_READY,
        candidate_element_refs=[],
        selected_element_id=None,
        recommended_action="control_escalate",
        confidence=0.95,
        reasoning="Informational blog page with no chatbot or support navigation.",
    )

    decision = detector.assess_readiness(page_unrelated)
    is_valid, err = validate_navigation_decision(decision, page_unrelated)
    assert is_valid is True
    assert decision.screen_classification == ScreenClassification.UNRELATED_PAGE
    assert decision.to_legacy_assessment().status == ChatbotReadinessStatus.CHATBOT_NOT_FOUND


def test_4_captcha_page_classified_as_captcha():
    """4. Captcha page correctly classified as captcha / challenge."""
    provider = MockProvider()
    detector = LLMReadinessDetector(provider=provider)

    page_captcha = PageState(
        url="https://example.com/challenge",
        title="Checking your browser - Security Check",
        interactive_elements=[
            UIElementCandidate(id="cf-turnstile-box", tag_name="div", role="region", is_visible=True, is_enabled=True),
        ],
    )

    provider.structured_handlers["NavigationReadinessDecision"] = lambda prompt: NavigationReadinessDecision(
        screen_classification=ScreenClassification.CAPTCHA,
        chat_readiness=ChatReadinessState.NOT_READY,
        candidate_element_refs=["cf-turnstile-box"],
        selected_element_id=None,
        recommended_action="control_escalate",
        confidence=0.99,
        reasoning="Cloudflare Turnstile challenge page encountered.",
    )

    decision = detector.assess_readiness(page_captcha)
    is_valid, err = validate_navigation_decision(decision, page_captcha)
    assert is_valid is True
    assert decision.screen_classification == ScreenClassification.CAPTCHA
    assert decision.recommended_action == "control_escalate"


def test_5_ambiguous_page_classified_as_unclear_and_blind_navigation_rejected():
    """5. Ambiguous page classified as unclear and rejected from blind navigation."""
    page_ambiguous = PageState(
        url="https://example.com/unknown",
        title="Welcome",
        interactive_elements=[
            UIElementCandidate(id="mystery-btn", tag_name="button", role="button", is_visible=True, is_enabled=True),
        ],
    )

    # Case A: Screen classification is UNCLEAR but LLM proposes active click
    blind_click_decision = NavigationReadinessDecision(
        screen_classification=ScreenClassification.UNCLEAR,
        chat_readiness=ChatReadinessState.UNCLEAR,
        candidate_element_refs=["mystery-btn"],
        selected_element_id="mystery-btn",
        recommended_action="browser_click",
        confidence=0.8,
        reasoning="Cannot determine page purpose, guessing button click.",
    )
    is_valid, err = validate_navigation_decision(blind_click_decision, page_ambiguous)
    assert is_valid is False
    assert "Blind navigation action rejected on UNCLEAR screen" in err

    # Case B: Low confidence (< 0.50) click rejected even if classification was CHAT_ACTIVE
    low_conf_decision = NavigationReadinessDecision(
        screen_classification=ScreenClassification.CHAT_ACTIVE,
        chat_readiness=ChatReadinessState.READY,
        candidate_element_refs=["mystery-btn"],
        selected_element_id="mystery-btn",
        recommended_action="browser_click",
        confidence=0.35,
        reasoning="Very unsure whether this button is chat.",
    )
    is_valid2, err2 = validate_navigation_decision(low_conf_decision, page_ambiguous)
    assert is_valid2 is False
    assert "low confidence (0.35 < 0.50)" in err2

    # Case C: Passive/safe action (control_reobserve) on UNCLEAR screen is allowed
    safe_decision = NavigationReadinessDecision(
        screen_classification=ScreenClassification.UNCLEAR,
        chat_readiness=ChatReadinessState.UNCLEAR,
        candidate_element_refs=["mystery-btn"],
        selected_element_id=None,
        recommended_action="control_reobserve",
        confidence=0.5,
        reasoning="Page purpose unclear; requesting re-observation.",
    )
    is_valid3, err3 = validate_navigation_decision(safe_decision, page_ambiguous)
    assert is_valid3 is True
    assert err3 is None


def test_6_element_reference_not_in_observation_rejected_deterministically():
    """6. Element reference not in observation is rejected deterministically."""
    page = PageState(
        url="https://example.com",
        title="Test Page",
        interactive_elements=[
            UIElementCandidate(id="real-elem-1", tag_name="button", role="button", is_visible=True, is_enabled=True),
        ],
    )

    # Hallucinated selected element
    hallucinated_sel = NavigationReadinessDecision(
        screen_classification=ScreenClassification.CHAT_ACTIVE,
        chat_readiness=ChatReadinessState.READY,
        candidate_element_refs=["real-elem-1"],
        selected_element_id="phantom-button-999",
        recommended_action="finish_navigation",
        confidence=0.9,
    )
    is_valid, err = validate_navigation_decision(hallucinated_sel, page)
    assert is_valid is False
    assert "Selected element 'phantom-button-999' does not exist on page" in err

    # Hallucinated candidate ref
    hallucinated_cand = NavigationReadinessDecision(
        screen_classification=ScreenClassification.CHAT_ACTIVE,
        chat_readiness=ChatReadinessState.READY,
        candidate_element_refs=["phantom-cand-123"],
        selected_element_id=None,
        recommended_action="finish_navigation",
        confidence=0.9,
    )
    is_valid2, err2 = validate_navigation_decision(hallucinated_cand, page)
    assert is_valid2 is False
    assert "Candidate element 'phantom-cand-123' does not exist on page" in err2


def test_7_hidden_or_disabled_element_rejected_deterministically():
    """7. Hidden or disabled element reference is rejected deterministically."""
    page = PageState(
        url="https://example.com",
        title="Test Page",
        interactive_elements=[
            UIElementCandidate(id="hidden-input", tag_name="input", role="textbox", is_visible=False, is_enabled=True),
            UIElementCandidate(id="disabled-button", tag_name="button", role="button", is_visible=True, is_enabled=False),
        ],
    )

    # Selected hidden element
    hidden_decision = NavigationReadinessDecision(
        screen_classification=ScreenClassification.CHAT_ACTIVE,
        chat_readiness=ChatReadinessState.READY,
        candidate_element_refs=["hidden-input"],
        selected_element_id="hidden-input",
        recommended_action="browser_type",
        input_text="hello",
        confidence=0.9,
    )
    is_valid, err = validate_navigation_decision(hidden_decision, page)
    assert is_valid is False
    assert "is hidden (is_visible=False)" in err

    # Selected disabled element
    disabled_decision = NavigationReadinessDecision(
        screen_classification=ScreenClassification.CHAT_ACTIVE,
        chat_readiness=ChatReadinessState.READY,
        candidate_element_refs=["disabled-button"],
        selected_element_id="disabled-button",
        recommended_action="browser_click",
        confidence=0.9,
    )
    is_valid2, err2 = validate_navigation_decision(disabled_decision, page)
    assert is_valid2 is False
    assert "is disabled (is_enabled=False)" in err2


def test_8_valid_element_reference_proceeds_to_execution():
    """8. Valid element reference proceeds to execution."""
    page = PageState(
        url="https://example.com/chat",
        title="Chatbot",
        interactive_elements=[
            UIElementCandidate(id="chat-box", tag_name="textarea", role="textbox", is_visible=True, is_enabled=True),
            UIElementCandidate(id="send-action", tag_name="button", role="button", is_visible=True, is_enabled=True),
        ],
    )

    valid_decision = NavigationReadinessDecision(
        screen_classification=ScreenClassification.CHAT_ACTIVE,
        chat_readiness=ChatReadinessState.READY,
        candidate_element_refs=["chat-box", "send-action"],
        selected_element_id="chat-box",
        recommended_action="browser_type",
        input_text="Book an appointment",
        confidence=0.95,
        reasoning="Target chat input box is visible and enabled.",
    )
    is_valid, err = validate_navigation_decision(valid_decision, page)
    assert is_valid is True
    assert err is None


def test_9_no_keyword_tables_required_to_classify_pages():
    """9. No keyword tables required to classify pages."""
    provider = MockProvider()
    detector = LLMReadinessDetector(provider=provider)

    # Element has non-English label ("Hilfe-Assistent Starten"), placeholder is empty,
    # and none of ChatbotReadinessDetector.INPUT_SIGNALS or SEND_SIGNALS match.
    page_multilingual = PageState(
        url="https://example.de/kundenservice",
        title="Kundenservice",
        visible_text_summary="Willkommen beim Kundenservice. Unser virtueller Assistent steht Ihnen zur Verfuegung.",
        interactive_elements=[
            UIElementCandidate(
                id="btn-hilfe",
                tag_name="button",
                role="button",
                accessible_name="Hilfe-Assistent Starten",
                is_visible=True,
                is_enabled=True,
            ),
        ],
    )

    # Legacy detector fails because no English keywords match
    legacy_detector = ChatbotReadinessDetector()
    with pytest.deprecated_call():
        legacy_result = legacy_detector.assess_readiness(page_multilingual)
    assert legacy_result.status == ChatbotReadinessStatus.CHATBOT_NOT_FOUND

    # LLM-first detector classifies it purely via semantic model reasoning
    provider.structured_handlers["NavigationReadinessDecision"] = lambda prompt: NavigationReadinessDecision(
        screen_classification=ScreenClassification.CHAT_AVAILABLE,
        chat_readiness=ChatReadinessState.NOT_READY,
        candidate_element_refs=["btn-hilfe"],
        selected_element_id="btn-hilfe",
        recommended_action="browser_click",
        confidence=0.94,
        reasoning="German assistance launcher button detected; clicking opens chat widget.",
    )

    decision = detector.assess_readiness(page_multilingual)
    assert decision.screen_classification == ScreenClassification.CHAT_AVAILABLE
    assert decision.selected_element_id == "btn-hilfe"
    is_valid, _ = validate_navigation_decision(decision, page_multilingual)
    assert is_valid is True


def test_10_legacy_readiness_detector_not_called_during_normal_execution():
    """10. Legacy ChatbotReadinessDetector is not called during normal execution."""
    provider = MockProvider()
    nav_agent = NavigationAgent(provider=provider)
    assert isinstance(nav_agent.readiness_detector, LLMReadinessDetector)

    mock_playwright = MagicMock()
    mock_observer = MagicMock()

    qa_agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=mock_playwright,
        page_observer=mock_observer,
    )
    assert isinstance(qa_agent.readiness_detector, LLMReadinessDetector)

    page_state = PageState(
        url="https://example.com/chat",
        title="Live Chat",
        interactive_elements=[
            UIElementCandidate(id="input-1", tag_name="textarea", role="textbox", is_visible=True, is_enabled=True),
        ],
    )

    with patch.object(ChatbotReadinessDetector, "assess_readiness") as mock_legacy_assess:
        # NavigationAgent execution
        nav_agent.decide_next_action(page_state, step_number=1)
        mock_legacy_assess.assert_not_called()

        # LLMReadinessDetector direct execution
        llm_detector = LLMReadinessDetector(provider=provider)
        llm_detector.assess_readiness(page_state)
        mock_legacy_assess.assert_not_called()
