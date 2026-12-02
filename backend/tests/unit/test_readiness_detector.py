import pytest
from backend.app.domain.models.navigation import (
    PageState,
    UIElementCandidate,
    ChatbotReadinessStatus,
)
from backend.app.application.navigation.readiness_detector import ChatbotReadinessDetector


def test_readiness_detector_confirms_ready():
    detector = ChatbotReadinessDetector()
    state = PageState(
        url="http://example.com/support",
        title="Support",
        visible_text_summary="chat-messages: Hello! Welcome to Apex Health Clinic. How can I assist you today?",
        interactive_elements=[
            UIElementCandidate(
                id="input-1", tag_name="input", role="textbox", placeholder="Type your message here...", is_visible=True, is_enabled=True
            ),
            UIElementCandidate(
                id="btn-send", tag_name="button", role="button", text="Send", is_visible=True, is_enabled=True
            ),
        ]
    )

    assessment = detector.assess_readiness(state)
    assert assessment.status == ChatbotReadinessStatus.CHATBOT_READY
    assert assessment.has_input_mechanism is True
    assert assessment.has_send_mechanism is True
    assert assessment.has_message_container is True
    assert assessment.has_greeting_or_prompt is True
    assert assessment.input_candidate_id == "input-1"
    assert assessment.send_candidate_id == "btn-send"


def test_readiness_detector_rejects_incomplete_chatbot():
    detector = ChatbotReadinessDetector()
    # Has input but no send mechanism or greeting
    state = PageState(
        url="http://example.com/support",
        title="Support",
        visible_text_summary="Contact Us Form",
        interactive_elements=[
            UIElementCandidate(
                id="input-1", tag_name="input", placeholder="Type your message here...", is_visible=True, is_enabled=True
            ),
        ]
    )

    assessment = detector.assess_readiness(state)
    assert assessment.status == ChatbotReadinessStatus.CHATBOT_NOT_READY


def test_readiness_detector_identifies_launcher_candidate():
    detector = ChatbotReadinessDetector()
    state = PageState(
        url="http://example.com/support",
        title="Support",
        visible_text_summary="General FAQs",
        chat_signals=["cand-1: Chat (button)"],
        interactive_elements=[
            UIElementCandidate(id="cand-1", tag_name="button", text="Chat", is_visible=True, is_enabled=True),
        ]
    )

    assessment = detector.assess_readiness(state)
    assert assessment.status == ChatbotReadinessStatus.CHATBOT_CANDIDATE
