import pytest
from backend.app.domain.models.navigation import PageState, UIElementCandidate
from backend.app.infrastructure.target.page_observer import PageObserver


def test_page_observer_screen_type_inference_login():
    observer = PageObserver()
    candidates = [
        UIElementCandidate(
            id="c1", tag_name="input", input_type="email", placeholder="Enter email", is_visible=True, is_enabled=True
        ),
        UIElementCandidate(
            id="c2", tag_name="input", input_type="password", placeholder="Enter password", is_visible=True, is_enabled=True
        ),
        UIElementCandidate(
            id="c3", tag_name="button", role="button", text="Sign In", is_visible=True, is_enabled=True
        ),
    ]
    screen_type = observer._infer_screen_type(
        url="http://example.com/login",
        headings=["Sign in to your account"],
        candidates=candidates,
        summary="Enter your credentials to continue",
    )
    assert screen_type == "LOGIN"


def test_page_observer_screen_type_inference_chat_open():
    observer = PageObserver()
    candidates = [
        UIElementCandidate(
            id="c1", tag_name="input", role="textbox", placeholder="Type your message here...", is_visible=True, is_enabled=True
        ),
        UIElementCandidate(
            id="c2", tag_name="button", role="button", text="Send", is_visible=True, is_enabled=True
        ),
    ]
    screen_type = observer._infer_screen_type(
        url="http://example.com/support",
        headings=["Clinic Assistant"],
        candidates=candidates,
        summary="chat-messages: Hello! Welcome to Apex Health Clinic.",
    )
    assert screen_type == "CHAT_OPEN"


def test_page_observer_screen_type_inference_support():
    observer = PageObserver()
    candidates = [
        UIElementCandidate(
            id="c1", tag_name="button", role="button", text="Chat", is_visible=True, is_enabled=True
        )
    ]
    screen_type = observer._infer_screen_type(
        url="http://example.com/support",
        headings=["Apex Support & Knowledge Center"],
        candidates=candidates,
        summary="Frequently Asked Questions and Help Center",
    )
    assert screen_type == "SUPPORT"
