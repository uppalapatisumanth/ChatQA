import pytest
from backend.app.domain.models.navigation import PageState, UIElementCandidate
from backend.app.application.evaluation.interpreter import SemanticInterpreter
from backend.app.application.navigation.agent import NavigationAgent
from backend.app.application.navigation.readiness_detector import ChatbotReadinessDetector
from backend.app.application.navigation.candidate_ranker import ElementCandidateRanker
from backend.app.application.navigation.chatbot_discovery import ChatbotDiscoveryAgent
from backend.app.infrastructure.llm.interface import LLMProvider


class CountingLLMProvider(LLMProvider):
    """Counts number of LLM invocations to verify call reduction."""
    def __init__(self):
        super().__init__()
        self.call_count = 0

    def generate_text(self, prompt: str, system_prompt=None, temperature=0.2, max_tokens=512, task="GENERAL") -> str:
        self.call_count += 1
        return "{}"

    def generate_structured(self, prompt: str, response_model, system_prompt=None, temperature=0.0, task="GENERAL"):
        self.call_count += 1
        return response_model.model_validate({"action": "click", "candidate_id": "cand-1", "confidence": 0.9, "reason_summary": "ok"})

    def health_check(self) -> bool:
        return True


def test_standard_greeting_bypasses_llm():
    provider = CountingLLMProvider()
    interpreter = SemanticInterpreter(provider=provider)

    greeting = "Hello! Welcome to Apex Health Clinic. How can I assist you today?"
    interp = interpreter.interpret(greeting, allow_fast_path=True)
    
    # Proves 0 LLM calls made for obvious initial greeting
    assert provider.call_count == 0
    assert interp.intent == "GREETING"


def test_clear_cut_candidate_bypasses_llm():
    provider = CountingLLMProvider()
    # Explicitly supply legacy readiness detector to isolate candidate ranking Layer 2 logic
    agent = NavigationAgent(provider=provider, readiness_detector=ChatbotReadinessDetector())

    # Page with one dominant chat launcher (score >> others)
    page_state = PageState(
        url="http://127.0.0.1:8088/support",
        title="Support Center",
        inferred_screen_type="SUPPORT",
        interactive_elements=[
            UIElementCandidate(
                id="cand-launcher",
                tag_name="button",
                role="button",
                text="Chat with Assistant",
                accessible_name="Chat with Assistant",
                bounding_box={"x": 500, "y": 500, "width": 100, "height": 40},
                viewport_relative={"x_pct": 0.85, "y_pct": 0.85},
            ),
            UIElementCandidate(
                id="cand-download",
                tag_name="button",
                role="button",
                text="Download PDF User Guide",
                accessible_name="Download PDF",
            ),
        ]
    )

    action, decision_rec = agent.decide_next_action(page_state, step_number=1)
    
    # Layer 2 resolves it because score delta is wide: 0 LLM calls
    assert provider.call_count == 0
    assert action.target_candidate_id == "cand-launcher"
    assert "Layer 2" in decision_rec.decision_summary
