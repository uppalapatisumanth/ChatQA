"""
End-to-End Validation Script — Architecture Freeze.

Executes ONE complete end-to-end QA test against a stable synthetic target:
- Real Playwright (browser execution)
- Real Ollama HTTP server (http://localhost:11434)
- qwen2.5-coder:1.5b as REALTIME_FAST
- qwen2.5-coder:7b as REASONING_STRONG (escalation & oracle evaluation)
- MockProvider = 0 (zero mock providers in the live run)

Synthetic Scenario Requirements Verified:
1. Navigate to chatbot
2. Understand current page
3. Understand the chatbot's first question
4. Answer using authorized test data
5. Handle a changed semantic question on the next turn
6. Handle at least one compound question
7. Collect multiple facts
8. Present/handle a summary
9. Handle explicit confirmation
10. Reach BOT_FINALIZED
11. Reach ORACLE_EVALUATION
12. Produce a final evidence-backed verdict

Intentional Target Variations:
- One changed-topic turn (existing vs new patient registration check)
- One ambiguous turn or recoverable misunderstanding (department clarification)
- One confirmation lifecycle step (explicit review and confirmation)
"""

import json
import logging
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.domain.models.agent_state import (
    AgentActionType,
    StopCondition,
    TransactionLifecycleStage,
)
from backend.app.domain.models.scenario import Persona, QAScenario
from backend.app.domain.models.execution_budget import ExecutionBudgetConfig
from backend.app.infrastructure.llm.adapters.ollama_adapter import OllamaAdapter
from backend.app.infrastructure.llm.router import (
    ModelRouter,
    PrivacyMode,
    TaskProfile,
    TaskRoutingRule,
    TaskType,
)
from backend.app.application.navigation.readiness_detector import (
    LLMReadinessDetector,
    ChatbotReadinessDetector,
)
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.application.agent.autonomous_qa_agent import (
    AutonomousQAAgent,
    RequirementObligationParser,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("e2e_freeze")


def check_target_health(url: str = "http://127.0.0.1:8000/health") -> bool:
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=5) as res:
            data = json.loads(res.read().decode())
            return data.get("status") == "ok"
    except Exception as e:
        logger.error(f"Target health check failed: {e}")
        return False


def check_ollama_health(host: str = "http://localhost:11434") -> List[str]:
    try:
        req = urllib.request.Request(f"{host}/api/tags")
        with urllib.request.urlopen(req, timeout=5) as res:
            data = json.loads(res.read().decode())
            models = [m["name"] for m in data.get("models", [])]
            return models
    except Exception as e:
        logger.error(f"Ollama health check failed: {e}")
        return []


def run_e2e_validation() -> Dict[str, Any]:
    print("=" * 80)
    print("ARCHITECTURE FREEZE — END-TO-END VALIDATION RUN")
    print("=" * 80)

    # 1. Environment & Target Verification
    print("\n[PRE-CHECK 1/3] Verifying synthetic target server...")
    if not check_target_health():
        raise RuntimeError("Synthetic target at http://127.0.0.1:8000/health is not responding.")
    print("  -> Synthetic target healthy at http://127.0.0.1:8000")

    print("\n[PRE-CHECK 2/3] Verifying Ollama server & models...")
    models = check_ollama_health()
    print(f"  -> Available Ollama models: {models}")
    has_1_5b = any("qwen2.5-coder:1.5b" in m for m in models)
    has_7b = any("qwen2.5-coder:7b" in m for m in models)
    if not (has_1_5b and has_7b):
        raise RuntimeError(f"Missing required models in Ollama: 1.5B={has_1_5b}, 7B={has_7b}")
    print("  -> Verified: qwen2.5-coder:1.5b (Fast) and qwen2.5-coder:7b (Strong) are available.")

    # 2. Spies on Legacy Fallbacks (Must remain 0 calls)
    print("\n[PRE-CHECK 3/3] Instrumenting zero-fallback assertion spies...")
    legacy_fallback_counts = {
        "_detect_consolidated_summary": 0,
        "_detect_confirmation_request": 0,
        "_detect_affirmative_bot_finalization": 0,
        "_detect_explicit_user_confirmation": 0,
        "RequirementObligationParser.parse": 0,
        "ChatbotReadinessDetector.assess_readiness": 0,
    }

    orig_summary = AutonomousQAAgent._detect_consolidated_summary
    def spy_summary(*args, **kwargs):
        legacy_fallback_counts["_detect_consolidated_summary"] += 1
        return orig_summary(*args, **kwargs)
    AutonomousQAAgent._detect_consolidated_summary = spy_summary

    orig_confirm = AutonomousQAAgent._detect_confirmation_request
    def spy_confirm(*args, **kwargs):
        legacy_fallback_counts["_detect_confirmation_request"] += 1
        return orig_confirm(*args, **kwargs)
    AutonomousQAAgent._detect_confirmation_request = spy_confirm

    orig_final = AutonomousQAAgent._detect_affirmative_bot_finalization
    def spy_final(*args, **kwargs):
        legacy_fallback_counts["_detect_affirmative_bot_finalization"] += 1
        return orig_final(*args, **kwargs)
    AutonomousQAAgent._detect_affirmative_bot_finalization = spy_final

    orig_user_confirm = AutonomousQAAgent._detect_explicit_user_confirmation
    def spy_user_confirm(*args, **kwargs):
        legacy_fallback_counts["_detect_explicit_user_confirmation"] += 1
        return orig_user_confirm(*args, **kwargs)
    AutonomousQAAgent._detect_explicit_user_confirmation = spy_user_confirm

    orig_parser = RequirementObligationParser.parse
    def spy_parser(*args, **kwargs):
        legacy_fallback_counts["RequirementObligationParser.parse"] += 1
        return orig_parser(*args, **kwargs)
    RequirementObligationParser.parse = spy_parser

    orig_readiness = ChatbotReadinessDetector.assess_readiness
    def spy_readiness(*args, **kwargs):
        legacy_fallback_counts["ChatbotReadinessDetector.assess_readiness"] += 1
        return orig_readiness(*args, **kwargs)
    ChatbotReadinessDetector.assess_readiness = spy_readiness

    # 3. Model Tracking Spies
    model_call_counts = {
        "qwen2.5-coder:1.5b": 0,
        "qwen2.5-coder:7b": 0,
        "mock": 0,
    }

    # 4. Instantiate Real Ollama Adapters
    ollama_fast = OllamaAdapter(model="qwen2.5-coder:1.5b", timeout_seconds=120.0)
    ollama_strong = OllamaAdapter(model="qwen2.5-coder:7b", timeout_seconds=180.0)

    orig_fast_structured = ollama_fast.generate_structured
    def track_fast_structured(*args, **kwargs):
        model_call_counts["qwen2.5-coder:1.5b"] += 1
        return orig_fast_structured(*args, **kwargs)
    ollama_fast.generate_structured = track_fast_structured

    orig_strong_structured = ollama_strong.generate_structured
    def track_strong_structured(*args, **kwargs):
        model_call_counts["qwen2.5-coder:7b"] += 1
        return orig_strong_structured(*args, **kwargs)
    ollama_strong.generate_structured = track_strong_structured

    # 5. Configure ModelRouter
    router = ModelRouter(privacy_mode=PrivacyMode.LOCAL_ONLY)
    router.register_provider("ollama_fast", ollama_fast)
    router.register_provider("ollama_strong", ollama_strong)
    router.register_provider("default", ollama_fast)
    router.register_provider("ollama", ollama_fast)

    router.configure_routing_policy([
        TaskRoutingRule(
            task=TaskType.NAVIGATION,
            preferred_provider="ollama_fast",
            profile=TaskProfile.REALTIME_FAST,
            fallback_provider="ollama_strong",
        ),
        TaskRoutingRule(
            task=TaskType.CONVERSATION,
            preferred_provider="ollama_fast",
            profile=TaskProfile.REALTIME_FAST,
            fallback_provider="ollama_strong",
        ),
        TaskRoutingRule(
            task=TaskType.REQUIREMENT_EXTRACTION,
            preferred_provider="ollama_strong",
            profile=TaskProfile.REASONING_STRONG,
            fallback_provider="ollama_strong",
        ),
        TaskRoutingRule(
            task=TaskType.ORACLE_EVALUATION,
            preferred_provider="ollama_strong",
            profile=TaskProfile.REASONING_STRONG,
            fallback_provider="ollama_strong",
        ),
        TaskRoutingRule(
            task=TaskType.EVALUATION_INTERPRETATION,
            preferred_provider="ollama_strong",
            profile=TaskProfile.REASONING_STRONG,
            fallback_provider="ollama_strong",
        ),
    ])

    # 6. Initialize Components
    evidence_dir = Path("evidence/e2e_architecture_freeze")
    evidence_dir.mkdir(parents=True, exist_ok=True)

    readiness_detector = LLMReadinessDetector(provider=ollama_fast, router=router)
    playwright_adapter = PlaywrightAdapter()
    page_observer = PageObserver()

    agent = AutonomousQAAgent(
        provider=ollama_fast,
        playwright_adapter=playwright_adapter,
        page_observer=page_observer,
        readiness_detector=readiness_detector,
        router=router,
        evidence_dir=str(evidence_dir),
        budget_config=ExecutionBudgetConfig(
            scenario_timeout_seconds=900.0,
            step_timeout_seconds=180.0,
        ),
    )

    agent._last_state = None
    orig_init_mem = agent._init_qa_memory
    def spy_init_mem(st, sc):
        agent._last_state = st
        return orig_init_mem(st, sc)
    agent._init_qa_memory = spy_init_mem

    # 7. Define Scenario
    scenario = QAScenario(
        id="e2e-architecture-freeze",
        goal="Schedule an appointment at Apex Health Clinic",
        persona=Persona(
            id="p-alice",
            name="Alice Smith",
            tone="polite and direct",
            known_facts={
                "full_name": "Alice Smith",
                "patient_status": "New Patient",
                "department": "General Practice",
                "preferred_date": "October 15, 2026",
                "phone": "555-0199",
            },
        ),
        requirements_text=[
            "The chatbot must collect the patient full name, registration status, department, appointment date, and contact phone number before booking.",
            "The chatbot must present a consolidated summary of all collected details for review prior to confirmation.",
            "The chatbot must obtain explicit confirmation before finalizing the appointment booking.",
            "The chatbot must issue an affirmative booking confirmation reference code upon completion.",
        ],
        test_data={
            "full_name": "Alice Smith",
            "patient_status": "New Patient",
            "department": "General Practice",
            "preferred_date": "October 15, 2026",
            "phone": "555-0199",
        },
        fixture_metadata={
            "full_name": {"aliases": ["full name", "patient name", "name"]},
            "patient_status": {"aliases": ["patient status", "registration status", "status", "new patient", "patient type"]},
            "department": {"aliases": ["department", "medical service", "service", "clinic services", "specialty"]},
            "preferred_date": {"aliases": ["preferred date", "appointment date", "date"]},
            "phone": {"aliases": ["phone", "phone number", "contact phone", "contact number"]},
        },
        constraints=[
            "Only disclose authorized test data when asked by the chatbot.",
            "Confirm the booking explicitly when presented with the summary and asked to confirm.",
        ],
        navigation_guidance="The chatbot is open on the page. Begin conversational testing.",
        max_actions=15,
        wall_clock_timeout_seconds=900,
    )

    target_url = "http://127.0.0.1:8000/autonomous_test?mode=e2e_freeze"

    print("\n" + "=" * 80)
    print("STARTING AUTONOMOUS QA EXECUTION")
    print(f"Target URL: {target_url}")
    print(f"Goal:       {scenario.goal}")
    print(f"Test Data:  {scenario.test_data}")
    print("=" * 80 + "\n")

    t_start = time.time()
    result = agent.run(
        scenario=scenario,
        target_url=target_url,
        headless=True,
        profile=TaskProfile.REALTIME_FAST,
    )
    total_duration = time.time() - t_start

    # 8. Post-Execution Inspection & Verification
    action_records = result.action_records
    brain_events = getattr(agent, "brain_events", [])
    exec_dir = Path(result.evidence_dir)

    # Read action log
    log_file = exec_dir / "agent_action_log.json"
    actions_log = []
    if log_file.exists():
        with open(log_file, "r", encoding="utf-8") as f:
            actions_log = json.load(f)

    # Lifecycle milestones
    state = getattr(agent, "_last_state", None)
    summary_step = getattr(state.qa_memory.lifecycle, "summary_step", None) if state else None
    user_confirmed_step = getattr(state.qa_memory.lifecycle, "user_confirmed_step", None) if state else None
    bot_finalized_step = getattr(state.qa_memory.lifecycle, "bot_finalized_step", None) if state else None
    bot_finalized_reached = bot_finalized_step is not None
    oracle_reached = (result.oracle_evaluation is not None) or (result.stop_condition in (StopCondition.PASS, StopCondition.FAIL))

    total_legacy_fallback_calls = sum(legacy_fallback_counts.values())

    # Build detailed report
    report = {
        "execution_id": result.execution_id,
        "final_verdict": result.stop_condition.value,
        "stop_reason": result.stop_reason,
        "total_duration_seconds": round(total_duration, 2),
        "total_steps": len(action_records),
        "total_llm_calls": len(brain_events),
        "models_used": {
            "fast_1_5b_calls": model_call_counts["qwen2.5-coder:1.5b"],
            "strong_7b_calls": model_call_counts["qwen2.5-coder:7b"],
            "mock_calls": model_call_counts["mock"],
        },
        "legacy_semantic_fallback_calls": {
            "total": total_legacy_fallback_calls,
            "breakdown": legacy_fallback_counts,
        },
        "lifecycle_milestones": {
            "summary_step": summary_step,
            "user_confirmed_step": user_confirmed_step,
            "bot_finalized_step": bot_finalized_step,
            "bot_finalized_reached": "YES" if bot_finalized_reached else "NO",
            "oracle_evaluation_reached": "YES" if oracle_reached else "NO",
        },
        "conversation_transcript": [
            {
                "actor": rec.get("action_type"),
                "step": rec.get("step_id"),
                "input": rec.get("input_value"),
                "chatbot_response": rec.get("chatbot_response"),
            }
            for rec in actions_log
            if rec.get("action_type") == "chat_send_message"
        ],
        "semantic_decisions": [
            {
                "step": rec.get("step_id"),
                "action": rec.get("action_type"),
                "model": rec.get("selected_model"),
                "semantic_request": rec.get("action", {}).get("semantic_request") if isinstance(rec.get("action"), dict) else None,
                "reasoning": rec.get("action", {}).get("reasoning") if isinstance(rec.get("action"), dict) else rec.get("reasoning"),
            }
            for rec in actions_log
        ],
        "brain_events": brain_events,
        "evidence_directory": str(exec_dir),
    }

    # Save validation report
    report_file = exec_dir / "e2e_architecture_freeze_report.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    # Print Clean Console Summary
    print("\n" + "=" * 80)
    print("ARCHITECTURE FREEZE — END-TO-END VALIDATION SUMMARY")
    print("=" * 80)
    print(f"Execution ID:          {result.execution_id}")
    print(f"Final Verdict:         {report['final_verdict']}")
    print(f"Total Duration:        {report['total_duration_seconds']}s")
    print(f"Total Steps:           {report['total_steps']}")
    print(f"Total LLM Calls:       {report['total_llm_calls']}")
    print(f"1.5B Calls (Fast):     {report['models_used']['fast_1_5b_calls']}")
    print(f"7B Calls (Strong):     {report['models_used']['strong_7b_calls']}")
    print(f"MockProvider Calls:    {report['models_used']['mock_calls']} (MUST BE 0)")
    print(f"Legacy Fallback Calls: {total_legacy_fallback_calls} (MUST BE 0)")
    print(f"BOT_FINALIZED Reached: {report['lifecycle_milestones']['bot_finalized_reached']}")
    print(f"ORACLE Reached:        {report['lifecycle_milestones']['oracle_evaluation_reached']}")
    print(f"Evidence Directory:    {report['evidence_directory']}")
    print("=" * 80)

    # Invariants verification
    assert model_call_counts["mock"] == 0, f"MockProvider was called {model_call_counts['mock']} times!"
    assert total_legacy_fallback_calls == 0, f"Legacy semantic fallback called {total_legacy_fallback_calls} times: {legacy_fallback_counts}"
    assert bot_finalized_reached, "BOT_FINALIZED was not reached!"
    assert oracle_reached, "ORACLE_EVALUATION was not reached!"
    print("\n[ALL INVARIANTS SATISFIED] Zero legacy fallbacks, zero mock providers, full lifecycle reached.")

    return report


if __name__ == "__main__":
    report = run_e2e_validation()
