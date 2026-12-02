import pytest
from pydantic import ValidationError
from backend.app.domain.models.conversation import (
    AIUserDecision,
    SemanticInterpretation,
    UserActionType,
    ConversationState,
)
from backend.app.domain.models.scenario import Scenario, ScenarioDimension, Persona
from backend.app.domain.models.telemetry import StructuredNavigationDecision
from backend.app.infrastructure.llm.interface import LLMProvider
from backend.app.application.agent.ai_user import AIUserAgent
from backend.app.application.evaluation.interpreter import SemanticInterpreter


class MalformedOutputProvider(LLMProvider):
    """A test provider that returns invalid or unparseable structured outputs."""
    def generate_text(self, prompt: str, system_prompt=None, temperature=0.2, max_tokens=512, task="GENERAL") -> str:
        return "Not JSON at all! Just raw rambling text without brackets."

    def generate_structured(self, prompt: str, response_model, system_prompt=None, temperature=0.0, task="GENERAL"):
        raise ValueError("Invalid JSON: EOF while parsing a value")

    def health_check(self) -> bool:
        return True


def test_ai_user_handles_malformed_llm_output_safely():
    provider = MalformedOutputProvider()
    agent = AIUserAgent(provider=provider)
    
    scenario = Scenario(
        id="SCEN-TEST",
        requirement_id="REQ-CLINIC-001",
        dimension=ScenarioDimension.HAPPY_PATH,
        title="Test Scenario",
        persona=Persona(
            id="PER-01",
            name="Alice Martin",
            tone="Friendly",
            behavioral_traits=["Polite"],
            known_facts={"phone_number": "555-0199"},
        ),
        goal="Book appointment",
        constraints=[],
    )
    state = ConversationState()

    # Should not crash with an uncaught exception; should execute fallback recovery
    decision = agent.decide_next_action(
        scenario=scenario,
        state=state,
        latest_observation=None,
        turn_number=1,
    )
    assert isinstance(decision, AIUserDecision)
    assert decision.next_action in [UserActionType.SEND_MESSAGE, UserActionType.TERMINATE_SUCCESS, UserActionType.TERMINATE_FAILURE]


def test_interpreter_handles_malformed_llm_output_safely():
    provider = MalformedOutputProvider()
    interpreter = SemanticInterpreter(provider=provider)

    utterance = "Your appointment is confirmed for Monday. Phone registered: 555-0199."
    interp = interpreter.interpret(utterance, allow_fast_path=False)
    assert isinstance(interp, SemanticInterpretation)
    assert interp.intent == "BOOKING_CONFIRMED"
    assert interp.entities.get("phone_number") == "555-0199"
