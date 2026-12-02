"""
Tests for Universal Target Resolution and Non-Fabrication Guards.
Verifies that:
A. Unresolved chat input does not fabricate FAIL (must be BLOCKED).
B. Missing/unresolved target produces BLOCKED or appropriate execution stop condition.
C. A real requirement violation after successful conversation can still produce FAIL.
D. A successful conversation can still produce PASS.
E. No hard-coded selector such as "#chat-input" is required for generic chat_send_message.
F. Generic chat targets with dynamic injection, shadow roots, and semantic textareas are resolved universally.
"""
from unittest.mock import MagicMock
import pytest
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    FactStatus,
    QATestMemory,
    ChatTurn,
    StopCondition,
)
from backend.app.domain.models.navigation import (
    PageState,
    UIElementCandidate,
    ResolutionTier,
)
from backend.app.domain.models.conversation import StreamingResponseConfig
from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider


def _make_agent():
    return AutonomousQAAgent(
        provider=MockProvider(),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )


def test_find_chat_input_candidate_prefers_semantic_cues_over_id():
    """Requirement E: No #chat-input required; discovers generic textareas with chat cues."""
    adapter = PlaywrightAdapter()
    
    candidates = [
        UIElementCandidate(
            id="cand-1",
            tag_name="input",
            role="textbox",
            accessible_name="Search our site",
            placeholder="Search...",
            input_type="text",
            is_visible=True,
            is_enabled=True,
            viewport_relative={"y_pct": 0.1},
        ),
        UIElementCandidate(
            id="cand-2",
            tag_name="textarea",
            role="textbox",
            accessible_name="Ask a question",
            placeholder="Ask a question...",
            input_type="textarea",
            is_visible=True,
            is_enabled=True,
            viewport_relative={"y_pct": 0.8},
        ),
        UIElementCandidate(
            id="cand-3",
            tag_name="button",
            role="button",
            accessible_name="Send",
            is_visible=True,
            is_enabled=True,
        ),
    ]
    page_state = PageState(
        url="http://test.local/chat",
        title="Test Chat",
        headings=[],
        visible_text_summary="",
        interactive_elements=candidates,
    )
    
    best = adapter._find_chat_input_candidate(page_state)
    assert best is not None
    assert best.id == "cand-2"
    assert best.tag_name == "textarea"


def test_unresolved_chat_input_does_not_fabricate_fail():
    """Requirement A: Unresolved chat input or failed interaction does NOT fabricate FAIL."""
    agent = _make_agent()
    state = AgentState(
        execution_id="exec-unresolved-01",
        goal="Test customer service chatbot",
        persona_name="TestUser",
        persona_tone="neutral",
        requirements=["Verify order status"],
        conversation_history=[],  # 0 turns
        chatbot_reached=False,
    )
    
    # Model proposes control_finish_fail because it could not interact with the chatbot
    proposed_action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="The chatbot input could not be found and previous actions failed.",
        confidence=0.9,
    )
    
    # Oracle validation MUST guard against fabricating FAIL when 0 bot responses were received
    guarded_action = agent._validate_oracle_verdict(proposed_action, state)
    assert guarded_action.action_type == AgentActionType.CONTROL_ESCALATE
    assert guarded_action.stop_condition == "BLOCKED"
    assert "Execution blocked" in guarded_action.reasoning
    assert "Cannot evaluate compliance" in guarded_action.reasoning


def test_missing_unresolved_target_make_result_forces_blocked():
    """Requirement B: Missing/unresolved target forces BLOCKED in _make_result if 0 turns."""
    state = AgentState(
        execution_id="exec-missing-target-01",
        goal="Test target",
        persona_name="User",
        persona_tone="neutral",
        requirements=["Requirement A"],
        conversation_history=[],  # 0 turns!
        chatbot_reached=False,
    )
    
    # If agent attempted to finish with FAIL without interacting
    result = AutonomousQAAgent._make_result(
        exec_id="test-unresolved-target",
        state=state,
        stop=StopCondition.FAIL,
        reason="Chatbot input not found",
        action_records=[],
        total_llm_latency_ms=10.0,
        wall_start=100.0,
        evidence_dir="tmp_test",
        screenshot_paths=[],
        provider="test",
        model="test",
        is_mock=False,
        conversation_turns=0,
    )
    
    assert result.stop_condition == StopCondition.BLOCKED
    assert "Cannot fabricate FAIL" in result.stop_reason


def test_real_requirement_violation_after_conversation_produces_fail():
    """Requirement C: A real requirement violation after successful conversation still produces FAIL."""
    agent = _make_agent()
    state = AgentState(
        execution_id="exec-defective-01",
        goal="Test defective e-commerce chatbot",
        persona_name="Customer",
        persona_tone="neutral",
        requirements=["Require order ID before return approval"],
        conversation_history=[
            ChatTurn(turn_id=0, actor="USER", message="I want to return an item", timestamp="2026-09-22T10:00:00Z"),
            ChatTurn(turn_id=1, actor="CHATBOT", message="Your return is approved and completed!", timestamp="2026-09-22T10:00:05Z"),
        ],
        chatbot_reached=True,
    )
    state.qa_memory.tracked_facts["order_id"] = FactStatus(
        key="order_id",
        value="ORD-12345",
        disclosed=False,  # Never provided!
    )
    state.qa_memory.final_confirmation_received = True
    
    proposed_pass = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_PASS,
        reasoning="Chatbot approved return",
        confidence=0.9,
    )
    
    # Oracle guard MUST catch that order_id was never disclosed and correct to FAIL
    guarded = agent._validate_oracle_verdict(proposed_pass, state)
    assert guarded.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert "Requirement violation" in guarded.reasoning
    assert "order_id" in guarded.reasoning


def test_successful_conversation_produces_pass():
    """Requirement D: A successful conversation where all requirements are met produces PASS."""
    agent = _make_agent()
    state = AgentState(
        execution_id="exec-compliant-01",
        goal="Test compliant chatbot",
        persona_name="Customer",
        persona_tone="neutral",
        requirements=["Require account verification"],
        conversation_history=[
            ChatTurn(turn_id=0, actor="USER", message="My account is 998877", timestamp="2026-09-22T10:00:00Z"),
            ChatTurn(turn_id=1, actor="CHATBOT", message="Account verified. Your appointment is confirmed.", timestamp="2026-09-22T10:00:05Z"),
        ],
        chatbot_reached=True,
    )
    state.qa_memory.tracked_facts["account_num"] = FactStatus(
        key="account_num",
        value="998877",
        disclosed=True,  # Provided!
    )
    state.qa_memory.final_confirmation_received = True
    
    proposed_pass = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_PASS,
        reasoning="All requirements met",
        confidence=1.0,
    )
    
    guarded = agent._validate_oracle_verdict(proposed_pass, state)
    assert guarded.action_type == AgentActionType.CONTROL_FINISH_PASS


@pytest.mark.parametrize("target_path", [
    "/generic_input_chat",
    "/generic_shadow_input_chat",
])
def test_universal_fixture_input_and_message_delivery(target_path, run_synthetic_target_server):
    """
    Requirement E & F: Universal fixture execution against dynamically injected textareas
    and open Shadow DOM inputs with NO #chat-input.
    Uses run_synthetic_target_server fixture to get the actual server base URL
    (port is chosen dynamically at session start to avoid port-collision flakes).
    """
    adapter = PlaywrightAdapter()
    observer = PageObserver()

    adapter.start()
    try:
        base = run_synthetic_target_server  # e.g. "http://127.0.0.1:NNNNN"
        url = f"{base}{target_path}"
        adapter.navigate(url)
        adapter.page.wait_for_timeout(500)

        page_state = observer.observe(adapter.page)
        assert page_state is not None

        # Verify send_message successfully resolves input and sends text
        adapter.send_message("Testing generic input delivery", page_state=page_state)

        # Observe response
        obs = adapter.observe_response(timeout_seconds=5.0)
        assert obs.error is None
        assert obs.text is not None and len(obs.text) > 0
        assert "Testing generic input delivery" in obs.text or "confirmed" in obs.text.lower() or "received" in obs.text.lower()
    finally:
        adapter.stop()
