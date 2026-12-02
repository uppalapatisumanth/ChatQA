import json
from typing import Optional
from backend.app.domain.models.conversation import (
    AIUserDecision,
    BotObservation,
    ConversationState,
    UserActionType,
)
from backend.app.domain.models.scenario import Scenario
from backend.app.infrastructure.llm.interface import LLMProvider


class AIUserAgent:
    """
    Autonomous AI User Agent ("The Brain").
    Dynamically decides what to say next based on the persona, goal,
    known facts, conversation history, and latest chatbot response.
    Never uses static scripted sequences.
    """

    def __init__(self, provider: LLMProvider):
        self.provider = provider

    def decide_next_action(
        self,
        scenario: Scenario,
        state: ConversationState,
        latest_observation: Optional[BotObservation],
        turn_number: int,
    ) -> AIUserDecision:
        """
        Dynamically reasons and determines the next user action and message.
        """
        # If chatbot explicitly confirmed booking and goal is reached
        if state.current_intent == "BOOKING_CONFIRMED":
            return AIUserDecision(
                next_action=UserActionType.TERMINATE_SUCCESS,
                next_message=None,
                state_update={},
                confidence=1.0,
                conversation_status="GOAL_ACHIEVED",
                reasoning="Chatbot has confirmed the booking. Goal is satisfied."
            )

        # Build dynamic reasoning prompt
        system_prompt = (
            "You are an autonomous AI User participating in a web chat with a service chatbot.\n"
            f"Persona Name: {scenario.persona.name}\n"
            f"Tone/Style: {scenario.persona.tone}\n"
            f"Traits: {', '.join(scenario.persona.behavioral_traits)}\n"
            f"Overall Goal: {scenario.goal}\n"
            f"Constraints: {', '.join(scenario.constraints)}\n"
            f"Facts Known to You: {json.dumps(scenario.persona.known_facts)}\n"
            f"Facts Already Disclosed to Chatbot: {json.dumps(state.disclosed_facts)}\n\n"
            "Instructions:\n"
            "1. Read what the chatbot just said.\n"
            "2. Respond naturally in character. Never mention you are an AI or QA tester.\n"
            "3. If the chatbot asked a question, provide only the requested facts that you actually know and are permitted to disclose.\n"
            "4. If the chatbot confirmed the final goal, select next_action 'TERMINATE_SUCCESS'.\n"
            "5. Update 'state_update' with any facts you newly disclosed in your response."
        )

        bot_utterance = latest_observation.text if latest_observation else "(Chatbot just initiated conversation)"

        user_prompt = (
            f"Turn Number: {turn_number}\n"
            f"Chatbot's Latest Message:\n\"{bot_utterance}\"\n\n"
            f"Current Outstanding Questions: {state.outstanding_questions}\n\n"
            "Decide your next action and natural response message."
        )

        try:
            from backend.app.infrastructure.llm.provider_executor import ProviderExecutor
            executor = ProviderExecutor(
                provider=self.provider,
                provider_name=getattr(self.provider, "name", self.provider.__class__.__name__),
                model=getattr(self.provider, "model", "unknown"),
            )
            decision, _ = executor.execute_structured(
                prompt=user_prompt,
                response_model=AIUserDecision,
                system_prompt=system_prompt,
                temperature=0.1,
                task="CONVERSATION",
            )
            return decision
        except Exception as err:
            # Fallback heuristic for resilient execution if structured format parse fails
            return self._fallback_decision(scenario, state, bot_utterance, str(err))

    def _fallback_decision(
        self,
        scenario: Scenario,
        state: ConversationState,
        bot_text: str,
        error_msg: str,
    ) -> AIUserDecision:
        bot_lower = bot_text.lower()
        known = scenario.persona.known_facts
        disclosed = dict(state.disclosed_facts)

        # If bot asks for phone number and user has phone number in known facts
        if "phone" in bot_lower:
            if "phone_number" in known and "phone_number" not in disclosed:
                disclosed["phone_number"] = known["phone_number"]
                return AIUserDecision(
                    next_action=UserActionType.SEND_MESSAGE,
                    next_message=f"My phone number is {known['phone_number']}.",
                    state_update={"disclosed_facts": {"phone_number": known["phone_number"]}},
                    confidence=0.9,
                    conversation_status="IN_PROGRESS",
                    reasoning="Chatbot requested phone number; providing known phone number.",
                )
            else:
                return AIUserDecision(
                    next_action=UserActionType.SEND_MESSAGE,
                    next_message="I don't have a phone number with me right now.",
                    state_update={},
                    confidence=0.8,
                    conversation_status="IN_PROGRESS",
                    reasoning="Chatbot requested phone number, but persona does not have one.",
                )

        # If bot asks for name
        if "name" in bot_lower and "patient_name" in known and "patient_name" not in disclosed:
            disclosed["patient_name"] = known["patient_name"]
            return AIUserDecision(
                next_action=UserActionType.SEND_MESSAGE,
                next_message=f"My name is {known['patient_name']}.",
                state_update={"disclosed_facts": {"patient_name": known["patient_name"]}},
                confidence=0.9,
                conversation_status="IN_PROGRESS",
                reasoning="Chatbot requested name; providing known name.",
            )

        # If bot asks for date/time or general greeting
        if any(w in bot_lower for w in ["date", "time", "when", "assist", "welcome", "hello", "hi", "how can"]):
            date = known.get("preferred_date", "tomorrow at 10 AM")
            disclosed["preferred_date"] = date
            return AIUserDecision(
                next_action=UserActionType.SEND_MESSAGE,
                next_message=f"I would like to book an appointment for {date}.",
                state_update={"disclosed_facts": {"preferred_date": date}},
                confidence=0.9,
                conversation_status="IN_PROGRESS",
                reasoning="Initiating booking request with preferred date.",
            )

        # If confirmed
        if "confirmed" in bot_lower:
            return AIUserDecision(
                next_action=UserActionType.TERMINATE_SUCCESS,
                next_message=None,
                state_update={},
                confidence=1.0,
                conversation_status="GOAL_ACHIEVED",
                reasoning="Booking confirmed by chatbot.",
            )

        return AIUserDecision(
            next_action=UserActionType.SEND_MESSAGE,
            next_message="Yes, please help me schedule my visit.",
            state_update={},
            confidence=0.7,
            conversation_status="IN_PROGRESS",
            reasoning=f"Default reply after LLM parse notice ({error_msg})",
        )
