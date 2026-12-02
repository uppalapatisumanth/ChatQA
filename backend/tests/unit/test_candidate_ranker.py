import pytest
from backend.app.domain.models.navigation import PageState, UIElementCandidate
from backend.app.application.navigation.candidate_ranker import ElementCandidateRanker


def test_candidate_ranker_for_login():
    ranker = ElementCandidateRanker()
    state = PageState(
        url="http://example.com/login",
        title="Sign In",
        interactive_elements=[
            UIElementCandidate(id="c1", tag_name="input", input_type="email", placeholder="Your email", is_visible=True, is_enabled=True),
            UIElementCandidate(id="c2", tag_name="input", input_type="password", placeholder="Password", is_visible=True, is_enabled=True),
            UIElementCandidate(id="c3", tag_name="button", role="button", text="Sign In", is_visible=True, is_enabled=True),
            UIElementCandidate(id="c4", tag_name="a", role="link", text="Forgot Password?", is_visible=True, is_enabled=True),
        ]
    )

    login_map = ranker.rank_for_login(state)
    assert login_map["username_field"].id == "c1"
    assert login_map["password_field"].id == "c2"
    assert login_map["submit_button"].id == "c3"


def test_candidate_ranker_discovers_chat_variants_semantically():
    ranker = ElementCandidateRanker()

    # Variant A: "Chat"
    state_a = PageState(
        url="http://example.com/support",
        title="Support",
        interactive_elements=[
            UIElementCandidate(id="btn-a", tag_name="button", role="button", text="Chat", is_visible=True, is_enabled=True),
            UIElementCandidate(id="link-faq", tag_name="a", role="link", text="Read FAQ", is_visible=True, is_enabled=True),
        ]
    )
    ranked_a = ranker.rank_for_chat_launcher(state_a)
    assert len(ranked_a) > 0
    assert ranked_a[0][0].id == "btn-a"

    # Variant B: "Ask Assistant"
    state_b = PageState(
        url="http://example.com/support",
        title="Support",
        interactive_elements=[
            UIElementCandidate(id="btn-b", tag_name="button", role="button", text="Ask Assistant", is_visible=True, is_enabled=True),
            UIElementCandidate(id="link-faq", tag_name="a", role="link", text="Read FAQ", is_visible=True, is_enabled=True),
        ]
    )
    ranked_b = ranker.rank_for_chat_launcher(state_b)
    assert len(ranked_b) > 0
    assert ranked_b[0][0].id == "btn-b"

    # Variant C: "Need Help?"
    state_c = PageState(
        url="http://example.com/support",
        title="Support",
        interactive_elements=[
            UIElementCandidate(id="btn-c", tag_name="button", role="button", text="Need Help?", is_visible=True, is_enabled=True),
            UIElementCandidate(id="link-faq", tag_name="a", role="link", text="Read FAQ", is_visible=True, is_enabled=True),
        ]
    )
    ranked_c = ranker.rank_for_chat_launcher(state_c)
    assert len(ranked_c) > 0
    assert ranked_c[0][0].id == "btn-c"
