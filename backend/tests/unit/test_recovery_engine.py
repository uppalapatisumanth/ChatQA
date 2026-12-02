import pytest
from backend.app.domain.models.navigation import (
    PageState,
    UIElementCandidate,
    NavigationAction,
    NavigationActionType,
    ChatbotReadinessStatus,
)
from backend.app.application.navigation.recovery import NavigationRecoveryEngine


def test_recovery_engine_recovers_to_alternative_chat_launcher():
    recovery = NavigationRecoveryEngine()

    state = PageState(
        url="http://example.com/support",
        title="Support",
        interactive_elements=[
            UIElementCandidate(id="failed-btn", tag_name="button", text="Broken Chat", is_visible=True, is_enabled=True),
            UIElementCandidate(id="alt-btn", tag_name="button", text="Ask Assistant", is_visible=True, is_enabled=True),
        ]
    )

    failed_action = NavigationAction(
        action_type=NavigationActionType.CLICK,
        target_candidate_id="failed-btn",
        reason="Initial attempt",
    )

    action, status, reason = recovery.attempt_recovery(state, failed_action, "reach_and_open_chatbot")
    assert action is not None
    assert action.target_candidate_id == "alt-btn"
    assert status == ChatbotReadinessStatus.CHATBOT_CANDIDATE


def test_recovery_engine_emits_relearn_required_when_exhausted():
    recovery = NavigationRecoveryEngine(max_attempts=1)

    state = PageState(
        url="http://example.com/broken",
        title="Error 404",
        interactive_elements=[]
    )

    failed_action = NavigationAction(
        action_type=NavigationActionType.CLICK,
        target_candidate_id="none",
        reason="Initial attempt",
    )

    # First attempt: exhausted
    action, status, reason = recovery.attempt_recovery(state, failed_action, "reach_and_open_chatbot")
    assert action is None
    assert status == ChatbotReadinessStatus.NAVIGATION_RELEARN_REQUIRED
    assert "No viable semantic recovery path" in reason or "exceeded" in reason
