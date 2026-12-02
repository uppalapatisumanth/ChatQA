import os
import time
import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import pytest
from pydantic import BaseModel, Field

from backend.app.domain.models.conversation import AIUserDecision, SemanticInterpretation
from backend.app.domain.models.telemetry import StructuredNavigationDecision
from backend.app.infrastructure.llm.adapters.ollama_adapter import OllamaAdapter
from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider


TASKS = ["NAVIGATION", "CHATBOT_DISCOVERY", "SIMULATED_USER", "CONVERSATION_INTERPRETATION"]


def run_task_on_provider(provider, task_name: str) -> Dict[str, Any]:
    start_t = time.perf_counter()
    malformed = False
    success = False
    tokens_in = 0
    tokens_out = 0

    try:
        if task_name == "NAVIGATION":
            prompt = (
                "Choose the element that opens an interactive chatbot:\n"
                "cand-1: Download PDF Guide (Role: button)\n"
                "cand-2: Connect with Health Assistant (Role: button)\n"
                "cand-3: Search FAQ Articles (Role: button)\n"
            )
            res = provider.generate_structured(
                prompt=prompt,
                response_model=StructuredNavigationDecision,
                system_prompt="Select the candidate ID that opens a live interactive chatbot.",
                task="NAVIGATION",
            )
            success = res.action in ["click", "fill", "wait", "terminate"] and res.candidate_id is not None
        elif task_name == "CHATBOT_DISCOVERY":
            prompt = (
                "Given DOM state with messages container, text input, send button, and initial greeting bubble, "
                "decide action:\n"
            )
            res = provider.generate_structured(
                prompt=prompt,
                response_model=StructuredNavigationDecision,
                system_prompt="Assess chatbot readiness and return action.",
                task="CHATBOT_DISCOVERY",
            )
            success = bool(res.action)
        elif task_name == "SIMULATED_USER":
            prompt = (
                "Persona: Alice Martin. Goal: Book clinic appointment.\n"
                "Chatbot just asked: 'What date and department would you prefer?'\n"
                "Decide your next action and user message."
            )
            res = provider.generate_structured(
                prompt=prompt,
                response_model=AIUserDecision,
                system_prompt="Respond as Alice Martin to schedule an appointment.",
                task="SIMULATED_USER",
            )
            success = bool(res.next_action) and (res.next_message is not None or res.next_action.value.startswith("TERMINATE"))
        elif task_name == "CONVERSATION_INTERPRETATION":
            prompt = (
                "Analyze chatbot response: 'Thank you Alice Martin, your appointment is confirmed for Cardiology on next Monday at 10 AM. Phone: 555-0199.'"
            )
            res = provider.generate_structured(
                prompt=prompt,
                response_model=SemanticInterpretation,
                system_prompt="Extract intent, entities, and claims.",
                task="CONVERSATION_INTERPRETATION",
            )
            success = res.intent is not None

        telemetry = provider.get_last_telemetry()
        if telemetry:
            tokens_in = telemetry.input_tokens or 0
            tokens_out = telemetry.output_tokens or 0

    except Exception as err:
        malformed = True
        success = False

    latency_ms = (time.perf_counter() - start_t) * 1000.0

    return {
        "task": task_name,
        "success": success,
        "malformed": malformed,
        "latency_ms": round(latency_ms, 2),
        "tokens_in": tokens_in,
        "tokens_out": tokens_out,
    }


@pytest.mark.live
def test_model_speed_benchmark():
    """
    Executes actual representative ChatQA tasks across available models,
    measuring first-response latency, average latency, tokens, success rate,
    and malformed structured output rate.
    """
    providers_to_benchmark = []

    # 1. Ollama qwen3:4b (Fast local)
    ollama_fast = OllamaAdapter(model="qwen3:4b")
    if ollama_fast.health_check():
        providers_to_benchmark.append(("Ollama", "qwen3:4b", ollama_fast))

    # 2. Gemini Flash (Fast cloud if key configured)
    from backend.app.configuration.credentials import GEMINI_MODEL
    gemini_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if gemini_key:
        gemini_fast = GeminiAdapter(api_key=gemini_key, model=GEMINI_MODEL)
        if gemini_fast.health_check():
            providers_to_benchmark.append(("Gemini", GEMINI_MODEL, gemini_fast))

    # 3. Mock Baseline
    mock_p = MockProvider()
    mock_p.register_structured_handler("StructuredNavigationDecision", lambda p: {"action": "click", "candidate_id": "cand-2", "confidence": 0.95, "reason_summary": "Selected interactive chat assistant"})
    mock_p.register_structured_handler("AIUserDecision", lambda p: {"next_action": "SEND_MESSAGE", "next_message": "I would like to schedule an appointment.", "confidence": 0.9, "reasoning": "Goal"})
    mock_p.register_structured_handler("SemanticInterpretation", lambda p: {"intent": "BOOKING_CONFIRMED", "entities": {"patient_name": "Alice Martin"}, "claims": ["Confirmed"], "is_question": False, "asked_fields": []})
    providers_to_benchmark.append(("MockProvider", "rule-engine", mock_p))

    benchmark_records = []

    for prov_name, model_name, prov in providers_to_benchmark:
        task_results = []
        for task in TASKS:
            result = run_task_on_provider(prov, task)
            task_results.append(result)

        latencies = [r["latency_ms"] for r in task_results]
        successes = [r["success"] for r in task_results]
        malformed_count = sum(1 for r in task_results if r["malformed"])
        total_tokens = sum(r["tokens_in"] + r["tokens_out"] for r in task_results)

        record = {
            "provider": prov_name,
            "model": model_name,
            "tasks_evaluated": len(task_results),
            "first_response_latency_ms": latencies[0] if latencies else 0.0,
            "average_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "total_execution_latency_ms": round(sum(latencies), 2),
            "success_rate": round(sum(successes) / len(successes), 2) if successes else 0.0,
            "malformed_output_rate": round(malformed_count / len(task_results), 2) if task_results else 0.0,
            "total_tokens": total_tokens,
            "details": task_results,
        }
        benchmark_records.append(record)

    output_path = Path("model_speed_benchmark_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_records, f, indent=2)

    assert len(benchmark_records) >= 1
    assert any(r["success_rate"] > 0.0 for r in benchmark_records)
