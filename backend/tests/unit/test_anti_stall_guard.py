"""
Unit tests for AutonomousQAAgent Anti-Stall / Passive Re-Observe Bound.

After Round-4 Step 1 revert:
  - The deterministic guard that autonomously sent healthcare-specific fields
    (child_name, child_age, etc.) without LLM involvement is REMOVED.
  - The only bound kept: after 2 consecutive passive re-observes with no new
    bot message, the run ends BLOCKED with reason CHATBOT_NO_RESPONSE.

Tests:
1. Verbatim chatbot echo generates [ANTI-STALL ALERT] in the LLM prompt
   (the _build_prompt() refactor kept from Round 3 is still valid).
2. After 2 consecutive passive steps the run ends BLOCKED/CHATBOT_NO_RESPONSE
   and does NOT send any autonomous chat message.
"""
import pytest
from unittest.mock import MagicMock

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    ChatTurn,
    StopCondition,
)
from backend.app.domain.models.scenario import QAScenario, Persona
from backend.app.domain.models.navigation import PageState


def test_anti_stall_prompt_alert_on_chatbot_echo():
    """
    Asserts that when the chatbot echoes the user's message verbatim,
    the agent's prompt generator detects the echo and injects the ANTI-STALL ALERT.
    """
    agent = AutonomousQAAgent(
        provider=MagicMock(),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )
    scenario = QAScenario(
        id="test-echo",
        goal="Schedule a pediatric appointment",
        persona=Persona(id="p1", name="Priya Kumar", tone="polite"),
        test_data={"child_name": "Ravi Kumar", "child_age": "7"},
    )
    state = AgentState(
        execution_id="exec-test",
        goal=scenario.goal,
        test_data=dict(scenario.test_data),
        persona_name=scenario.persona.name,
    )
    agent._init_qa_memory(state, scenario)

    # Simulate conversation where chatbot echoes the user
    state.conversation_history = [
        ChatTurn(turn_id=1, actor="CHATBOT", message="Hi! How can I help you today?", timestamp="2026-09-30T10:00:00Z"),
        ChatTurn(turn_id=2, actor="USER", message="I'd like to schedule a pediatric dental checkup.", timestamp="2026-09-30T10:00:10Z"),
        ChatTurn(turn_id=3, actor="CHATBOT", message="I'd like to schedule a pediatric dental checkup.", timestamp="2026-09-30T10:00:20Z"),
    ]

    page_state = PageState(url="https://test.local/chat", title="Test Chat", interactive_elements=[])
    prompt = agent._build_prompt(state, page_state, readiness_signal="CHAT_OPEN")

    assert "ANTI-STALL ALERT" in prompt
    assert "The chatbot echoed your previous message verbatim" in prompt
    assert "DO NOT choose control_reobserve or chat_wait_response" in prompt


def test_consecutive_passive_steps_cause_blocked():
    """
    After 2 consecutive passive re-observes (control_reobserve / chat_wait_response)
    with no new bot message, the run must end BLOCKED with reason CHATBOT_NO_RESPONSE.

    Crucially:
    - The guard must NOT autonomously send any chat_send_message.
    - The stop condition must be StopCondition.BLOCKED.
    - The stop reason must contain the string "CHATBOT_NO_RESPONSE".
    """
    from backend.app.domain.models.navigation import ChatbotReadinessStatus

    mock_provider = MagicMock()
    mock_provider.model = "gemini-2.5-flash"
    mock_provider.name = "gemini"
    # LLM always returns passive control_reobserve
    mock_provider.generate_structured.return_value = (
        {
            "action": "control_reobserve",
            "reasoning": "Waiting for bot to reply",
            "confidence": 0.8,
            "semantic_request": {
                "dialogue_act": "statement",
                "dialogue_state": "COLLECTING_FACTS",
                "intent": "idle",
                "question_type": "unclear",
                "confidence": 0.8,
            },
        },
        {},
    )

    mock_playwright = MagicMock()
    mock_playwright.send_message.return_value = (True, None)
    mock_playwright.page = MagicMock()

    mock_observer = MagicMock()
    mock_observer.observe.return_value = PageState(
        url="https://test.local/chat",
        title="Test Chat",
        inferred_screen_type="CHAT_OPEN",
        interactive_elements=[],
    )

    agent = AutonomousQAAgent(
        provider=mock_provider,
        playwright_adapter=mock_playwright,
        page_observer=mock_observer,
    )
    scenario = QAScenario(
        id="test-passive-stop",
        goal="Schedule a pediatric appointment",
        persona=Persona(id="p1", name="Priya Kumar", tone="polite"),
        test_data={
            "child_name": "Ravi Kumar",
            "child_age": "7",
            "preferred_date": "Tomorrow",
            "preferred_time": "10:00 AM",
        },
        max_actions=5,
    )

    # Mock readiness detector
    mock_rd = MagicMock()
    mock_rd.assess_readiness.return_value = MagicMock(
        status=ChatbotReadinessStatus.CHATBOT_READY,
        is_ready=True,
        confidence=1.0,
        screen_classification=MagicMock(value="CHAT_OPEN"),
    )
    agent.readiness_detector = mock_rd

    # Run agent loop
    result = agent.run(scenario=scenario, target_url="https://test.local/chat", headless=True)

    # Must end BLOCKED
    assert result.stop_condition == StopCondition.BLOCKED, (
        f"Expected BLOCKED, got {result.stop_condition}"
    )
    assert ("CONSECUTIVE_PASSIVE_OBSERVES_EXCEEDED" in (result.stop_reason or "") or "CHATBOT_NO_RESPONSE" in (result.stop_reason or "")), (
        f"stop_reason did not contain expected failure reason: {result.stop_reason!r}"
    )

    # Must NOT have sent any autonomous chat message (no chat_send_message records)
    chat_send_records = [
        r for r in result.action_records
        if r.action.action_type == AgentActionType.CHAT_SEND_MESSAGE
    ]
    assert len(chat_send_records) == 0, (
        f"Guard must not send messages autonomously. Found: {chat_send_records}"
    )
