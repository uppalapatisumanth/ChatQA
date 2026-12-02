import pytest
from backend.app.domain.models.conversation import (
    BotObservation,
    ConversationState,
    UserActionType,
)
from backend.app.domain.services.state_tracker import StateTracker
from backend.app.application.agent.ai_user import AIUserAgent
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from knowledge.clinic.clinic_data import SCENARIO_HAPPY_PATH


def test_ai_user_adapts_dynamically_to_different_chatbot_prompts():
    """
    Demonstrates that the AI User is dynamic:
    Changing the chatbot's question produces a corresponding, relevant answer,
    rather than replaying a hardcoded sequence of messages.
    """
    provider = MockProvider()
    ai_user = AIUserAgent(provider=provider)
    scenario = SCENARIO_HAPPY_PATH
    state = StateTracker(scenario).state

    # Prompt 1: Bot asks for phone number
    bot_obs_phone = BotObservation(
        text="Please provide your contact phone number so we can confirm the booking.",
        timestamp="2026-09-04T10:00:00Z"
    )
    decision_1 = ai_user.decide_next_action(
        scenario=scenario,
        state=state,
        latest_observation=bot_obs_phone,
        turn_number=1,
    )
    assert decision_1.next_action == UserActionType.SEND_MESSAGE
    assert "555-0144" in decision_1.next_message

    # Prompt 2: Bot asks for full name instead
    bot_obs_name = BotObservation(
        text="Could you please provide your full name for the clinic record?",
        timestamp="2026-09-04T10:00:00Z"
    )
    decision_2 = ai_user.decide_next_action(
        scenario=scenario,
        state=state,
        latest_observation=bot_obs_name,
        turn_number=1,
    )
    assert decision_2.next_action == UserActionType.SEND_MESSAGE
    assert "Alice Martin" in decision_2.next_message

    # Prompt 3: Bot asks for date
    bot_obs_date = BotObservation(
        text="What date and time would you prefer for your visit?",
        timestamp="2026-09-04T10:00:00Z"
    )
    decision_3 = ai_user.decide_next_action(
        scenario=scenario,
        state=state,
        latest_observation=bot_obs_date,
        turn_number=1,
    )
    assert decision_3.next_action == UserActionType.SEND_MESSAGE
    assert "tomorrow at 10 AM" in decision_3.next_message

    # Assert all three decisions are distinctly different and dynamically matched
    assert decision_1.next_message != decision_2.next_message
    assert decision_2.next_message != decision_3.next_message
