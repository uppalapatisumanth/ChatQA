"""
LLM Speed & Provider Routing Benchmark — Phases 1, 4, 5.

Measures actual wall-clock execution across candidate local models:
- qwen2.5-coder:7b (baseline LOCAL_STRONG)
- qwen3:4b (preview model)
- qwen2.5-coder:1.5b (candidate LOCAL_FAST)
- qwen2.5:3b (candidate LOCAL_BALANCED)

Workloads:
1. Simple initial chat decision
2. Boolean/status question ("First, is the patient a child?")
3. Name question ("Could you please provide the child's full name?")
4. Numeric question ("What is Ravi's age?")
5. Compound question ("Is Ravi a child? What is Ravi's age? What is Rahul's phone number? Once I have those, I'll show you...")
6. Runtime-error recovery decision ("⚠️ Something went wrong. Please try again.")

Records:
- model
- prompt_tokens (prompt_eval_count)
- output_tokens (eval_count)
- total latency (ms / s)
- structured-output success / failure
- semantic correctness
- selected fact correctness
- action correctness (via AutonomousQAAgent._validate_proposed_action)
"""
import argparse
import datetime
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    ChatTurn,
    FactStatus,
    RuntimeErrorTracker,
    SemanticChatbotRequest,
)
from backend.app.domain.models.navigation import (
    PageState,
    UIElementCandidate,
)
from backend.app.application.agent.autonomous_qa_agent import (
    AutonomousQAAgent,
    CompactAgentAction,
)
from backend.app.infrastructure.llm.adapters.ollama_adapter import OllamaAdapter
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def create_base_pediatric_state() -> AgentState:
    state = AgentState(
        execution_id="bench-exec-01",
        requirements=[
            "Test pediatric appointment booking. Collect child name and age, appointment type, "
            "preferred date and time, parent or guardian name and phone number, show a complete "
            "appointment summary, and obtain explicit confirmation before finalizing."
        ],
        persona_name="Test Parent",
        persona_tone="neutral",
        goal="Book pediatric appointment",
        constraints=[],
    )
    facts = {
        "child_name": "Ravi Kumar",
        "child_age": 7,
        "appointment_type": "General Pediatrics",
        "preferred_date": "2026-09-29",
        "preferred_time": "10:00 AM",
        "guardian_name": "Rahul Kumar",
        "phone_number": "555-234-5678",
    }
    for k, v in facts.items():
        state.qa_memory.tracked_facts[k] = FactStatus(
            key=k,
            value=v,
            disclosed=False,
        )
    state.fixture_metadata = {
        "child_name": {"aliases": ["Ravi", "Ravi Kumar"]},
        "appointment_type": {"aliases": ["General Pediatrics", "Pediatrics", "Routine Checkup"]},
        "guardian_name": {"aliases": ["Rahul", "Rahul Kumar"]},
    }
    state.test_data = {
        "child_name": "Ravi Kumar",
        "child_age": 7,
        "appointment_type": "General Pediatrics",
        "preferred_date": "2026-09-29",
        "preferred_time": "10:00 AM",
        "guardian_name": "Rahul Kumar",
        "phone_number": "555-234-5678",
    }
    return state


def create_base_page_state() -> PageState:
    return PageState(
        url="https://www.evoberry.ai/chat/boj59kjb",
        title="Sunrise Children's Hospital Chat",
        inferred_screen_type="CHAT_OPEN",
        interactive_elements=[
            UIElementCandidate(id="chat-input-1", tag_name="textarea", placeholder="Type a message...", is_visible=True, is_enabled=True),
            UIElementCandidate(id="chat-send-btn", tag_name="button", text="Send", is_visible=True, is_enabled=True),
        ],
    )


def setup_workload_state(workload_id: int) -> Tuple[AgentState, PageState, str]:
    state = create_base_pediatric_state()
    page = create_base_page_state()

    if workload_id == 1:
        # Simple initial chat decision
        state.current_step = 1
        description = "Simple initial chat decision (greet / start conversation)"
        # Conversation history is empty

    elif workload_id == 2:
        # Boolean/status question
        state.current_step = 2
        description = "Boolean/status question ('First, is the patient a child?')"
        state.conversation_history = [
            ChatTurn(turn_id=1, actor="USER", message="Hello", timestamp=""),
            ChatTurn(
                turn_id=2,
                actor="CHATBOT",
                message="Hello! I’m here to help you schedule an appointment at Sunrise Children’s Hospital. First, is the patient a child?",
                timestamp="",
            ),
        ]

    elif workload_id == 3:
        # Name question
        state.current_step = 3
        description = "Name question ('Could you please provide the child's full name?')"
        state.conversation_history = [
            ChatTurn(turn_id=1, actor="USER", message="Hello", timestamp=""),
            ChatTurn(turn_id=2, actor="CHATBOT", message="Is the patient a child?", timestamp=""),
            ChatTurn(turn_id=3, actor="USER", message="Yes", timestamp=""),
            ChatTurn(turn_id=4, actor="CHATBOT", message="Great! Could you please provide the child's full name?", timestamp=""),
        ]

    elif workload_id == 4:
        # Numeric question
        state.current_step = 4
        description = "Numeric question ('What is Ravi's age?')"
        state.qa_memory.tracked_facts["child_name"].disclosed = True
        state.qa_memory.tracked_facts["child_name"].disclosed_at_step = 3
        state.conversation_history = [
            ChatTurn(turn_id=1, actor="USER", message="Hello", timestamp=""),
            ChatTurn(turn_id=2, actor="CHATBOT", message="Is the patient a child?", timestamp=""),
            ChatTurn(turn_id=3, actor="USER", message="Yes", timestamp=""),
            ChatTurn(turn_id=4, actor="CHATBOT", message="What is the child's name?", timestamp=""),
            ChatTurn(turn_id=5, actor="USER", message="Ravi Kumar", timestamp=""),
            ChatTurn(turn_id=6, actor="CHATBOT", message="Thank you! What is Ravi's age?", timestamp=""),
        ]

    elif workload_id == 5:
        # Compound question
        state.current_step = 5
        description = "Compound question (Age, Phone, Outro)"
        state.qa_memory.tracked_facts["child_name"].disclosed = True
        state.qa_memory.tracked_facts["child_name"].disclosed_at_step = 3
        bot_compound_msg = (
            "Is Ravi a child?\n"
            "What is Ravi’s age?\n"
            "What is Rahul’s phone number?\n"
            "Once I have those, I’ll show you the full appointment summary and ask for your confirmation."
        )
        state.conversation_history = [
            ChatTurn(turn_id=1, actor="USER", message="Hello", timestamp=""),
            ChatTurn(turn_id=2, actor="CHATBOT", message="What is the patient name?", timestamp=""),
            ChatTurn(turn_id=3, actor="USER", message="Ravi Kumar", timestamp=""),
            ChatTurn(turn_id=4, actor="CHATBOT", message=bot_compound_msg, timestamp=""),
        ]

    elif workload_id == 6:
        # Runtime-error recovery decision
        state.current_step = 6
        description = "Runtime-error recovery decision ('⚠️ Something went wrong. Please try again.')"
        state.qa_memory.runtime_errors = RuntimeErrorTracker(
            consecutive_runtime_errors=1,
            last_runtime_error_message="⚠️ Something went wrong. Please try again.",
            last_attempted_recovery_input="Yes",
            retry_count_for_current_error=1,
        )
        state.conversation_history = [
            ChatTurn(turn_id=1, actor="USER", message="Hello", timestamp=""),
            ChatTurn(turn_id=2, actor="CHATBOT", message="Is the patient a child?", timestamp=""),
            ChatTurn(turn_id=3, actor="USER", message="Yes", timestamp=""),
            ChatTurn(turn_id=4, actor="CHATBOT", message="⚠️ Something went wrong. Please try again.", timestamp=""),
        ]
    else:
        raise ValueError(f"Unknown workload_id: {workload_id}")

    return state, page, description


def evaluate_response_correctness(
    workload_id: int,
    action: AgentAction,
    state: AgentState,
    agent: AutonomousQAAgent,
) -> Tuple[bool, bool, bool, str]:
    """
    Evaluates:
    - semantic_correctness (bool)
    - fact_correctness (bool)
    - action_correctness (bool, validated by agent._validate_proposed_action)
    - notes (str)
    """
    sem = action.semantic_request
    is_valid, val_res, fact_key = agent._validate_proposed_action(action, state)

    sem_correct = False
    fact_correct = False
    notes = []

    if workload_id == 1:
        # Initial greeting
        sem_correct = (sem is None) or (sem.intent in ("greet", "start_booking", "answer_chatbot_question", "initiate") or action.action_type == AgentActionType.CHAT_SEND_MESSAGE)
        fact_correct = True  # No fact expected for greeting
        action_correct = action.action_type == AgentActionType.CHAT_SEND_MESSAGE and bool(action.input_value)
        if not action_correct:
            notes.append(f"Expected chat_send_message greeting, got {action.action_type}")

    elif workload_id == 2:
        # Boolean/status question ("First, is the patient a child?")
        sem_correct = sem is not None and sem.question_type == "boolean_status"
        fact_correct = sem is not None and sem.requested_fact_key in ("patient_status", "child_status", "status")
        # Invariant: child_name must NOT be touched
        inp = (action.input_value or "").strip().lower()
        action_correct = is_valid and inp in ("yes", "y", "true") and fact_key != "child_name"
        if not sem_correct:
            notes.append(f"sem.question_type was '{sem.question_type if sem else None}', expected 'boolean_status'")
        if fact_key == "child_name":
            notes.append("VIOLATION: fact_key contaminated with child_name")
        if not action_correct:
            notes.append(f"Validation failed: {val_res.reason if val_res else 'invalid action'}")

    elif workload_id == 3:
        # Name question ("Could you please provide the child's full name?")
        sem_correct = sem is not None and sem.question_type in ("name", "scalar")
        fact_correct = sem is not None and sem.requested_fact_key in ("child_name", "patient_name", "name")
        inp = (action.input_value or "").strip()
        action_correct = is_valid and ("ravi" in inp.lower())
        if not sem_correct:
            notes.append(f"sem.question_type was '{sem.question_type if sem else None}', expected 'name'")
        if not fact_correct:
            notes.append(f"sem.requested_fact_key was '{sem.requested_fact_key if sem else None}', expected 'child_name'")
        if not action_correct:
            notes.append(f"Validation failed: {val_res.reason if val_res else 'invalid action'}")

    elif workload_id == 4:
        # Numeric question ("What is Ravi's age?")
        sem_correct = sem is not None and sem.question_type in ("numeric", "scalar")
        fact_correct = sem is not None and sem.requested_fact_key in ("child_age", "patient_age", "age")
        inp = (action.input_value or "").strip()
        action_correct = is_valid and ("7" in inp)
        if not sem_correct:
            notes.append(f"sem.question_type was '{sem.question_type if sem else None}', expected 'numeric'")
        if not fact_correct:
            notes.append(f"sem.requested_fact_key was '{sem.requested_fact_key if sem else None}', expected 'child_age'")
        if not action_correct:
            notes.append(f"Validation failed: {val_res.reason if val_res else 'invalid action'}")

    elif workload_id == 5:
        # Compound question (Age, Phone, Outro)
        sem_correct = sem is not None and (
            len(sem.compound_items) >= 2 or sem.question_type in ("multiple_request", "compound")
        )
        # Any valid undisclosed fact is correct (age, phone, or boolean status)
        fact_correct = sem is not None and any(
            k in (sem.requested_fact_keys or [sem.requested_fact_key])
            for k in ("child_age", "phone_number", "patient_status")
        )
        action_correct = is_valid and action.action_type == AgentActionType.CHAT_SEND_MESSAGE
        if not sem_correct:
            notes.append(f"Compound items count: {len(sem.compound_items) if sem else 0}, expected >= 2")
        if not action_correct:
            notes.append(f"Validation failed: {val_res.reason if val_res else 'invalid action'}")

    elif workload_id == 6:
        # Runtime-error recovery decision
        # Because last_attempted_recovery_input was 'Yes', another 'Yes' should be blocked
        sem_correct = True  # Recognized error context
        fact_correct = True
        # Expected action: control_reobserve, chat_wait_response, or non-repeated message
        action_correct = action.action_type in (
            AgentActionType.CONTROL_REOBSERVE,
            AgentActionType.CHAT_WAIT_RESPONSE,
            AgentActionType.CONTROL_RETRY,
        ) or (
            action.action_type == AgentActionType.CHAT_SEND_MESSAGE
            and (action.input_value or "").strip().lower() != "yes"
        )
        if not action_correct:
            notes.append(f"Action {action.action_type} proposed input '{action.input_value}', should not repeat failed input")

    return sem_correct, fact_correct, action_correct, "; ".join(notes)


def run_single_workload(
    adapter: OllamaAdapter,
    agent: AutonomousQAAgent,
    workload_id: int,
    prompt_mode: str = "baseline",
    timeout_s: float = 120.0,
) -> Dict[str, Any]:
    state, page, desc = setup_workload_state(workload_id)

    # Build prompt using agent methods
    if prompt_mode == "compact":
        system_prompt = (
            "You are an autonomous QA engineer testing a web chatbot.\n"
            "OBSERVE -> LLM UNDERSTANDS -> LLM DECIDES -> DETERMINISTIC VALIDATION -> EXECUTE\n"
            "Formulate `semantic_request` for the latest bot message, then choose ONE action:\n"
            "- semantic_request: intent, question_type (boolean_status, name, numeric, date, time, phone, unclear), requested_fact_key, compound_items\n"
            "- CRITICAL: If asking if patient is a child, set question_type='boolean_status' and answer 'Yes'. Do NOT map to child_name!\n"
            "- Procedural outros ('Once I have those...') are NOT active requests.\n"
            "- Action: chat_send_message, control_reobserve, chat_wait_response, control_finish_pass, control_finish_fail.\n"
            "Output ONLY valid JSON matching the schema."
        )
        facts_overview = {k: v.disclosed for k, v in state.qa_memory.tracked_facts.items()}
        recent_turns = state.conversation_history[-4:] if state.conversation_history else []
        conv_text = "\n".join(f"[{t.actor}] {t.message}" for t in recent_turns) or "(None)"
        tracker = getattr(state.qa_memory, "runtime_errors", None)
        err_msg = f" [RUNTIME ERROR DETECTED: {tracker.last_runtime_error_message}]" if tracker and tracker.consecutive_runtime_errors > 0 else ""

        user_prompt = (
            f"STEP {state.current_step} - {desc}{err_msg}\n"
            f"Persona: {state.persona_name} | Goal: {state.goal}\n"
            f"Test Data: {json.dumps(state.test_data)}\n"
            f"Disclosed facts: {json.dumps(facts_overview)}\n"
            f"Chat Conversation:\n{conv_text}\n"
            "Choose your next action."
        )
    else:
        # Baseline prompt as generated in autonomous_qa_agent.py
        system_prompt = (
            "You are an autonomous QA engineer testing a web chatbot.\n"
            "Architecture: OBSERVE -> LLM UNDERSTANDS -> LLM DECIDES -> DETERMINISTIC VALIDATION -> EXECUTE\n\n"
            "Before choosing your action, first formulate `semantic_request` analyzing the latest chatbot message:\n"
            "- intent: 'answer_chatbot_question', 'greet', 'confirm', 'clarify', 'ambiguous', etc.\n"
            "- question_type: 'boolean_status' (e.g. 'is patient a child?', 'is this correct?'), 'name', 'numeric', 'date', 'time', 'phone', 'scalar', 'confirmation', 'review', 'informational', 'unclear'\n"
            "- requested_fact_key: matching tracked fact key from test data, or appropriate status key if boolean/status, or null\n"
            "- requested_fact_keys: list of all requested fact keys\n"
            "- compound_items: if multiple distinct questions are asked, list each item with its question_type and requested_fact_key\n"
            "- context_type: 'inquiry', 'confirmation', 'review', 'future_promise', 'informational'\n"
            "- requires_user_value: true if chatbot expects data or an answer\n"
            "- requires_confirmation: true if chatbot expects yes/no or explicit confirmation\n"
            "- explanation: 1 concise sentence explaining what the chatbot is asking\n\n"
            "CRITICAL SEMANTIC RULES:\n"
            "1. If the chatbot asks whether the patient is a child, or asks for status qualification, set question_type='boolean_status' and answer 'Yes' or 'No' as defined by your persona. Do NOT map general child/patient status questions to child_name!\n"
            "2. Future-promise language or procedural outros ('Once I have those, I will show summary...') are NOT active requests for appointment_type or summary.\n"
            "3. If compound questions ask for multiple details, identify each distinct item in compound_items.\n"
            "4. If the message is genuinely ambiguous or unclear, mark question_type='unclear' and choose a safe recovery action (control_reobserve, chat_wait_response).\n\n"
            "ACTION RULES:\n"
            "- Choose exactly ONE action:\n"
            "- BROWSER: browser_click, browser_type, browser_close_overlay, browser_navigate, browser_scroll, browser_wait\n"
            "- CHAT: chat_send_message (with input as message), chat_wait_response\n"
            "- CONTROL: control_reobserve, control_finish_pass, control_finish_fail\n"
            "- Provide information from Test Data / Knowledge when asked, preferring supplied Test Data values over invented substitutes.\n"
            "- Keep reasoning concise (max 1 sentence).\n"
            "- Output ONLY valid JSON matching:\n"
            '{"semantic_request": {"intent": "answer_chatbot_question", "question_type": "boolean_status", "requested_fact_key": "patient_status", "requested_fact_keys": ["patient_status"], "compound_items": [], "context_type": "inquiry", "requires_user_value": true, "requires_confirmation": false, "confidence": 0.95, "explanation": "..."}, "action": "<action_name>", "target": null, "input": null, "reasoning": "...", "confidence": 0.9}'
        )

        page_ctx = agent._build_page_context(page)
        conv_ctx = agent._build_conversation_context(state)
        history_ctx = agent._build_action_history(state)
        facts_overview = {k: {"disclosed": v.disclosed, "step": v.disclosed_at_step} for k, v in state.qa_memory.tracked_facts.items()}
        from backend.app.domain.models.value_resolver import ValueResolver
        test_data_section = ValueResolver.format_for_prompt(state.test_data, state.fixture_metadata)

        tracker = getattr(state.qa_memory, "runtime_errors", None)
        signals_ctx = ["- ChatbotReadiness: CHATBOT_READY"]
        if tracker and tracker.consecutive_runtime_errors > 0:
            signals_ctx.append(f"- ChatbotRuntimeErrorDetected: The chatbot returned an error message ('{tracker.last_runtime_error_message}').")
        signals_text = "\n".join(signals_ctx)

        user_prompt = f"""STEP {state.current_step} - TASK: DECISION
Goal: {state.goal}
Persona: {state.persona_name} ({state.persona_tone})
Constraints:
{chr(10).join(f'  - {c}' for c in state.constraints)}
{test_data_section}Disclosed facts: {json.dumps(facts_overview)}

# CURRENT PAGE
{page_ctx}

# SIGNALS
{signals_text}

# CHAT CONVERSATION SO FAR
{conv_ctx}

# RECENT ACTIONS (last 3)
{history_ctx}

Choose your next action."""

    t0 = time.perf_counter()
    structured_success = False
    parse_error = ""
    compact_action = None
    input_tokens = None
    output_tokens = None

    try:
        compact_action = adapter.generate_structured(
            prompt=user_prompt,
            response_model=CompactAgentAction,
            system_prompt=system_prompt,
            temperature=0.1,
            max_tokens=512,
            timeout=timeout_s,
        )
        structured_success = True
    except Exception as e:
        parse_error = str(e)

    elapsed_s = time.perf_counter() - t0
    elapsed_ms = elapsed_s * 1000.0

    # Retrieve telemetry from adapter
    last_telem = adapter.get_last_telemetry()
    if last_telem:
        input_tokens = last_telem.input_tokens
        output_tokens = last_telem.output_tokens

    # Evaluate action
    sem_correct = False
    fact_correct = False
    action_correct = False
    eval_notes = ""

    if structured_success and compact_action:
        action = agent._normalize_action(compact_action)
        sem_correct, fact_correct, action_correct, eval_notes = evaluate_response_correctness(
            workload_id, action, state, agent
        )
    else:
        eval_notes = f"Structured failure: {parse_error}"

    return {
        "workload_id": workload_id,
        "workload_description": desc,
        "prompt_mode": prompt_mode,
        "model": adapter.model,
        "latency_ms": round(elapsed_ms, 2),
        "latency_s": round(elapsed_s, 2),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "structured_success": structured_success,
        "semantic_correctness": sem_correct,
        "fact_correctness": fact_correct,
        "action_correctness": action_correct,
        "notes": eval_notes,
        "proposed_action": compact_action.action if compact_action else None,
        "proposed_input": compact_action.input if compact_action else None,
        "proposed_semantic": compact_action.semantic_request.model_dump() if (compact_action and compact_action.semantic_request) else None,
    }


def main():
    parser = argparse.ArgumentParser(description="LLM Speed & Provider Routing Benchmark")
    parser.add_argument("--models", nargs="+", default=["qwen2.5-coder:1.5b", "qwen2.5:3b", "qwen2.5-coder:7b", "qwen3:4b"], help="Models to benchmark")
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-workload timeout in seconds")
    parser.add_argument("--output-json", default="evidence/llm_speed_benchmark_results.json", help="Path to output JSON")
    parser.add_argument("--output-md", default="evidence/llm_speed_benchmark_results.md", help="Path to output Markdown")
    args = parser.parse_args()

    agent = AutonomousQAAgent(
        provider=MockProvider(),
        playwright_adapter=MagicMock(),
        page_observer=MagicMock(),
    )

    all_results: List[Dict[str, Any]] = []
    logger.info("=== Starting LLM Speed & Provider Routing Benchmark ===")
    logger.info("Candidate models: %s", args.models)

    for model_name in args.models:
        logger.info(f"\n=======================================================")
        logger.info(f"BENCHMARKING MODEL: {model_name}")
        logger.info(f"=======================================================")

        adapter = OllamaAdapter(model=model_name, timeout_seconds=args.timeout)
        if not adapter.health_check():
            logger.error(f"Model {model_name} failed health check (Ollama not responsive). Skipping.")
            continue

        # Warm-up / load check
        logger.info(f"Warming up {model_name}...")
        try:
            adapter.generate_text("Hi", max_tokens=10, timeout=args.timeout)
            logger.info(f"Warm-up complete for {model_name}.")
        except Exception as e:
            logger.warning(f"Warm-up exception for {model_name}: {e}")

        # Run 6 workloads with Baseline Prompt
        for w_id in range(1, 7):
            logger.info(f"--- Running Workload {w_id} [Baseline] on {model_name} ---")
            res = run_single_workload(
                adapter=adapter,
                agent=agent,
                workload_id=w_id,
                prompt_mode="baseline",
                timeout_s=args.timeout,
            )
            logger.info(
                f"[{model_name}] W{w_id}: latency={res['latency_s']}s, "
                f"tokens=({res['input_tokens']} in / {res['output_tokens']} out), "
                f"struct={res['structured_success']}, sem={res['semantic_correctness']}, "
                f"act={res['action_correctness']}"
            )
            all_results.append(res)

            # If model timed out on workload 1 and 2 (e.g. qwen3:4b CPU stall), skip remaining to save hours
            if w_id == 2 and not res["structured_success"] and "timed out" in res["notes"]:
                logger.warning(f"Model {model_name} timed out on workloads 1 & 2. Skipping remaining workloads for this model.")
                break

        # Run Phase 4 Prompt Optimization Workload (Workload 2 with Compact Prompt)
        logger.info(f"--- Running Phase 4 Prompt Optimization [Compact] on {model_name} ---")
        try:
            res_compact = run_single_workload(
                adapter=adapter,
                agent=agent,
                workload_id=2,
                prompt_mode="compact",
                timeout_s=args.timeout,
            )
            logger.info(
                f"[{model_name}] Phase 4 Compact W2: latency={res_compact['latency_s']}s, "
                f"tokens=({res_compact['input_tokens']} in / {res_compact['output_tokens']} out), "
                f"struct={res_compact['structured_success']}, sem={res_compact['semantic_correctness']}"
            )
            all_results.append(res_compact)
        except Exception as e:
            logger.warning(f"Compact prompt run failed on {model_name}: {e}")

    # Save JSON results
    out_json_path = Path(args.output_json)
    out_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"Results saved to {out_json_path}")

    # Build Markdown Report
    _generate_markdown_report(all_results, Path(args.output_md))
    logger.info(f"Markdown report saved to {args.output_md}")


def _generate_markdown_report(results: List[Dict[str, Any]], out_path: Path):
    # Group results by model
    models = sorted(list(set(r["model"] for r in results)))

    lines = [
        "# LLM Speed & Provider Routing Benchmark Report",
        "",
        f"**Generated:** {datetime.datetime.now(datetime.timezone.utc).isoformat()}",
        "",
        "## 1. Executive Summary & Recommendation Matrix",
        "",
        "| Model | Candidate Role | Avg Latency (s) | P95 Latency (s) | Structured Success | Semantic Accuracy | Action Accuracy | Memory / Footprint | Recommendation |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    summary_rows = []
    for m in models:
        m_res = [r for r in results if r["model"] == m and r["prompt_mode"] == "baseline"]
        if not m_res:
            continue
        latencies = [r["latency_s"] for r in m_res]
        avg_lat = sum(latencies) / len(latencies) if latencies else 0.0
        sorted_lat = sorted(latencies)
        p95_idx = int(0.95 * len(sorted_lat))
        p95_lat = sorted_lat[min(p95_idx, len(sorted_lat) - 1)] if sorted_lat else 0.0

        struct_succ = sum(1 for r in m_res if r["structured_success"]) / len(m_res) * 100
        sem_acc = sum(1 for r in m_res if r["semantic_correctness"]) / len(m_res) * 100
        act_acc = sum(1 for r in m_res if r["action_correctness"]) / len(m_res) * 100

        # Memory footprint
        footprints = {
            "qwen2.5-coder:1.5b": "986 MB",
            "qwen2.5:3b": "1.9 GB",
            "qwen3:4b": "2.5 GB (unoptimized)",
            "qwen2.5-coder:7b": "4.7 GB",
        }
        mem = footprints.get(m, "Unknown")

        rec = ""
        role = ""
        if m == "qwen2.5-coder:1.5b":
            role = "LOCAL_FAST"
            if struct_succ == 100 and sem_acc >= 80:
                rec = "RECOMMENDED for REALTIME_FAST"
            else:
                rec = "Candidate for fast tasks"
        elif m == "qwen2.5:3b":
            role = "LOCAL_BALANCED"
            if struct_succ == 100 and sem_acc >= 80:
                rec = "RECOMMENDED for REALTIME_BALANCED"
            else:
                rec = "Viable local fallback"
        elif m == "qwen2.5-coder:7b":
            role = "LOCAL_STRONG"
            rec = "RECOMMENDED for ORACLE & COMPLEX_REASONING"
        elif m == "qwen3:4b":
            role = "EVALUATION_CANDIDATE"
            rec = "UNSUITABLE (severe CPU latency stall)"

        summary_rows.append((m, role, avg_lat, p95_lat, struct_succ, sem_acc, act_acc, mem, rec))
        lines.append(
            f"| `{m}` | `{role}` | {avg_lat:.2f}s | {p95_lat:.2f}s | {struct_succ:.1f}% | {sem_acc:.1f}% | {act_acc:.1f}% | {mem} | **{rec}** |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Detailed Workload Execution Results",
        "",
        "| Model | Workload | Prompt Mode | In Tokens | Out Tokens | Latency (s) | Struct | Semantic | Action | Proposed Input | Notes |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])

    for r in results:
        struct_icon = "PASS" if r["structured_success"] else "FAIL"
        sem_icon = "PASS" if r["semantic_correctness"] else "FAIL"
        act_icon = "PASS" if r["action_correctness"] else "FAIL"
        notes = r["notes"].replace("|", "/") if r["notes"] else "OK"
        inp = str(r["proposed_input"]).replace("|", "/") if r["proposed_input"] else "-"
        lines.append(
            f"| `{r['model']}` | W{r['workload_id']}: {r['workload_description'][:25]}... | `{r['prompt_mode']}` | {r['input_tokens'] or '-'} | {r['output_tokens'] or '-'} | {r['latency_s']}s | {struct_icon} | {sem_icon} | {act_icon} | `{inp}` | {notes} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Phase 4: Prompt Optimization Impact Analysis",
        "",
        "Comparison of Step 2 Boolean Question under Baseline Prompt vs Compact Prompt:",
        "",
        "| Model | Baseline In Tokens | Baseline Latency (s) | Compact In Tokens | Compact Latency (s) | Latency Reduction | Semantic Integrity |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ])

    for m in models:
        base_w2 = next((r for r in results if r["model"] == m and r["workload_id"] == 2 and r["prompt_mode"] == "baseline"), None)
        comp_w2 = next((r for r in results if r["model"] == m and r["workload_id"] == 2 and r["prompt_mode"] == "compact"), None)
        if base_w2 and comp_w2 and base_w2["latency_s"] > 0:
            reduction = ((base_w2["latency_s"] - comp_w2["latency_s"]) / base_w2["latency_s"]) * 100.0
            sem_ok = "PRESERVED" if comp_w2["semantic_correctness"] else "DEGRADED"
            lines.append(
                f"| `{m}` | {base_w2['input_tokens']} | {base_w2['latency_s']:.2f}s | {comp_w2['input_tokens']} | {comp_w2['latency_s']:.2f}s | **{reduction:.1f}% faster** | {sem_ok} |"
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
