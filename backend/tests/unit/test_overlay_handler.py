from backend.app.domain.models.navigation import PageState, UIElementCandidate
from backend.app.application.navigation.overlay_handler import OverlayHandlingAgent


def test_overlay_handling_detects_cookie_accept_button():
    agent = OverlayHandlingAgent()
    
    cand1 = UIElementCandidate(
        id="cand-1",
        tag_name="button",
        role="button",
        text="Accept all cookies",
        accessible_name="Accept all cookies",
        is_overlay=True
    )
    cand2 = UIElementCandidate(
        id="cand-2",
        tag_name="button",
        role="button",
        text="Cookie Preferences",
        accessible_name="Cookie Preferences",
        is_overlay=True
    )
    
    state = PageState(
        url="http://test.local/support",
        title="Support",
        dialogs=["Cookie Consent Notice"],
        has_blocking_overlay=True,
        interactive_elements=[cand1, cand2]
    )
    
    dismiss_target = agent.detect_blocking_overlay(state)
    assert dismiss_target is not None
    assert dismiss_target.id == "cand-1"
    
    action = agent.create_dismiss_action(dismiss_target)
    assert action.target_candidate_id == "cand-1"
    assert "Accept all cookies" in action.reason


def test_overlay_handling_returns_none_when_unblocked():
    agent = OverlayHandlingAgent()
    
    cand1 = UIElementCandidate(
        id="cand-1",
        tag_name="button",
        role="button",
        text="Chat",
        accessible_name="Chat",
        is_overlay=False
    )
    
    state = PageState(
        url="http://test.local/support",
        title="Support",
        dialogs=[],
        has_blocking_overlay=False,
        interactive_elements=[cand1]
    )
    
    assert agent.detect_blocking_overlay(state) is None
