from typing import Any, Optional
from backend.app.domain.models.conversation import (
    ConversationState,
    ConversationTurn,
    Actor,
    AIUserDecision,
    SemanticInterpretation,
)
from backend.app.domain.models.scenario import Scenario


class StateTracker:
    """
    Manages and updates structured conversation state across turns.
    Pure domain logic with zero external dependencies.
    """

    def __init__(self, scenario: Scenario):
        self.scenario = scenario
        self.state = ConversationState(
            scenario_goal=scenario.goal,
            known_facts=dict(scenario.persona.known_facts),
            missing_facts=list(scenario.persona.known_facts.keys()),
            requirements_under_test=[scenario.requirement_id],
            current_state="INITIAL",
        )

    def update_with_user_turn(self, turn_number: int, decision: AIUserDecision) -> None:
        """Update state following an AI User action."""
        self.state.user_actions.append(decision.next_action.value)
        if decision.next_message:
            self.state.previous_state = self.state.current_state
            self.state.current_state = f"USER_SPOKE_TURN_{turn_number}"

        # Record any facts disclosed by user in this turn
        for key, val in decision.state_update.get("disclosed_facts", {}).items():
            self.state.disclosed_facts[key] = val
            if key in self.state.missing_facts:
                self.state.missing_facts.remove(key)

    def update_with_bot_turn(
        self,
        turn_number: int,
        interpretation: Optional[SemanticInterpretation]
    ) -> None:
        """Update state following an observed chatbot response."""
        self.state.target_actions.append(f"BOT_RESPONSE_TURN_{turn_number}")
        if not interpretation:
            return

        self.state.current_intent = interpretation.intent
        if interpretation.claims:
            for claim in interpretation.claims:
                self.state.target_claims.append({
                    "turn": turn_number,
                    "claim": claim,
                    "intent": interpretation.intent,
                })

        # Track verified facts confirmed by the bot
        for entity_key, entity_val in interpretation.entities.items():
            self.state.verified_facts[entity_key] = entity_val

        # Track questions asked by bot
        if interpretation.is_question and interpretation.asked_fields:
            for field in interpretation.asked_fields:
                if field not in self.state.outstanding_questions:
                    self.state.outstanding_questions.append(field)
        else:
            # Clear questions if answered
            self.state.outstanding_questions.clear()

    def mark_termination(self, reason: str) -> None:
        self.state.termination_reason = reason
