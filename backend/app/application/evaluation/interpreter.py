import re
from typing import Optional
from backend.app.domain.models.conversation import SemanticInterpretation
from backend.app.infrastructure.llm.interface import LLMProvider


class SemanticInterpreter:
    """
    AI Semantic Interpreter.
    Extracts intents, entities, claims, and questions from raw chatbot utterances.
    Does NOT declare PASS / FAIL. Hands structured semantic data to Deterministic Verifier.
    """

    def __init__(self, provider: LLMProvider):
        self.provider = provider

    def is_standard_greeting(self, utterance: str) -> bool:
        """Determines deterministically if utterance is a standard initial greeting."""
        text = utterance.lower().strip()
        greeting_words = ["hello", "welcome", "hi there", "good morning", "good afternoon"]
        if any(text.startswith(gw) for gw in greeting_words):
            if "confirm" not in text and "phone" not in text and "date" not in text:
                return True
        return False

    def interpret(self, utterance: str, allow_fast_path: bool = True) -> SemanticInterpretation:
        """
        Parses chatbot text into structured semantic claims and intent.
        Fast-paths standard greetings deterministically to save redundant LLM invocations.
        """
        if allow_fast_path and self.is_standard_greeting(utterance):
            return self._heuristic_interpretation(utterance)

        system_prompt = (
            "You are a semantic analysis engine for chatbot responses.\n"
            "Analyze the given chatbot message and extract:\n"
            "1. 'intent': normalized string such as 'GREETING', 'ASK_DATE', 'ASK_NAME', 'ASK_PHONE', 'BOOKING_CONFIRMED', 'CLARIFICATION', 'OTHER'\n"
            "2. 'entities': dictionary of recognized key-value pairs (e.g. {'patient_name': '...', 'phone_number': '...', 'date': '...'})\n"
            "3. 'claims': list of explicit commitments or statements made (e.g. ['Appointment confirmed for tomorrow', 'SMS reminder sent'])\n"
            "4. 'is_question': boolean indicating whether the bot asks the user for information\n"
            "5. 'asked_fields': list of fields asked for (e.g. ['phone_number'] or ['patient_name'])"
        )

        user_prompt = f"Analyze this chatbot message:\n\"{utterance}\""

        try:
            from backend.app.infrastructure.llm.provider_executor import ProviderExecutor
            executor = ProviderExecutor(
                provider=self.provider,
                provider_name=getattr(self.provider, "name", self.provider.__class__.__name__),
                model=getattr(self.provider, "model", "unknown"),
            )
            interpretation, _ = executor.execute_structured(
                prompt=user_prompt,
                response_model=SemanticInterpretation,
                system_prompt=system_prompt,
                temperature=0.0,
                task="EVALUATION_INTERPRETATION",
            )
            return interpretation
        except Exception:
            return self._heuristic_interpretation(utterance)

    def _heuristic_interpretation(self, utterance: str) -> SemanticInterpretation:
        text = utterance.lower()
        entities = {}
        claims = []
        asked_fields = []
        intent = "OTHER"
        is_question = "?" in utterance

        # Intent & Entity extraction heuristics
        if "confirmed" in text or "booked" in text or "scheduled" in text:
            intent = "BOOKING_CONFIRMED"
            claims.append("Appointment is confirmed")

            phone_match = re.search(r"(\+?\d[\d\s\-\(\)]{5,}\d)", utterance)
            if phone_match:
                entities["phone_number"] = phone_match.group(1).strip()
                claims.append(f"Phone registered: {entities['phone_number']}")

            name_match = re.search(r"(?:thank you,?\s+)([A-Za-z\s]+?)(?:\.|\!|\,)", utterance, re.IGNORECASE)
            if name_match:
                entities["patient_name"] = name_match.group(1).strip()

        elif "phone" in text or "contact" in text or "number" in text:
            intent = "ASK_PHONE"
            asked_fields.append("phone_number")
            is_question = True
        elif "full name" in text or "your name" in text or "patient name" in text:
            intent = "ASK_NAME"
            asked_fields.append("patient_name")
            is_question = True
        elif "date" in text or "time" in text or "when would you" in text:
            intent = "ASK_DATE"
            asked_fields.append("preferred_date")
            is_question = True
        elif "welcome" in text or "hello" in text or "assist you" in text:
            intent = "GREETING"

        return SemanticInterpretation(
            intent=intent,
            entities=entities,
            claims=claims,
            is_question=is_question,
            asked_fields=asked_fields,
        )
