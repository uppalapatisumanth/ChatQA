import argparse
import json
import logging
import sys
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

from backend.app.domain.models.evidence import VerdictStatus
from backend.app.domain.models.agent_state import StopCondition
from backend.app.domain.models.execution_budget import ExecutionBudgetConfig
from backend.app.infrastructure.llm.interface import LLMProvider
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.llm.adapters.ollama_adapter import OllamaAdapter
from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
from backend.app.infrastructure.llm.adapters.openrouter_adapter import OpenRouterAdapter
from backend.app.configuration.credentials import (
    load_project_env,
    get_credential,
    mask_credential,
    GEMINI_MODEL,
)
from backend.app.infrastructure.llm.router import ModelRouter, PrivacyMode, TaskType, TaskProfile
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.storage.evidence_store import EvidenceStore
from backend.app.application.agent.ai_user import AIUserAgent
from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.application.evaluation.interpreter import SemanticInterpreter
from backend.app.application.evaluation.verifier import DeterministicVerifier
from backend.app.application.evaluation.defect_synthesizer import DefectSynthesizer
from backend.app.application.navigation.candidate_ranker import ElementCandidateRanker
from backend.app.application.navigation.readiness_detector import LLMReadinessDetector
from backend.app.application.navigation.chatbot_discovery import ChatbotDiscoveryAgent
from backend.app.application.navigation.recovery import NavigationRecoveryEngine
from backend.app.application.navigation.overlay_handler import OverlayHandlingAgent
from backend.app.application.navigation.agent import NavigationAgent
from backend.app.application.navigation.orchestrator import NavigationOrchestrator
from backend.app.application.orchestrator.runner import ConversationOrchestrator
from knowledge.clinic.clinic_data import (
    CLINIC_APPOINTMENT_REQUIREMENT,
    SCENARIO_HAPPY_PATH,
    SCENARIO_DEFECT_PROBE,
)



def run_cli():
    parser = argparse.ArgumentParser(description="ChatQA Pro Autonomous QA Runner")
    parser.add_argument(
        "--scenario",
        choices=["happy", "defect"],
        default="happy",
        help="Scenario to execute (happy=compliant, defect=missing phone probe)",
    )
    parser.add_argument(
        "--provider",
        choices=["ollama", "gemini", "mock"],
        default="ollama",
        help="LLM Provider to use (ollama, gemini, or mock)",
    )
    parser.add_argument(
        "--privacy",
        choices=["LOCAL_ONLY", "APPROVED_CLOUD_ONLY", "MIXED"],
        default="MIXED",
        help="Privacy enforcement mode",
    )
    parser.add_argument(
        "--profile",
        choices=["REALTIME_FAST", "REASONING_STRONG", "LOCAL_PRIVATE", "LOW_COST"],
        default="REALTIME_FAST",
        help="Task routing profile",
    )
    parser.add_argument(
        "--gemini-key",
        default=None,
        help="Google Gemini API key (optional; defaults to GEMINI_API_KEY env var)",
    )
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8088/login?variant=A",
        help="Target URL (e.g. entry /login or direct chat widget)",
    )
    parser.add_argument(
        "--autonomous",
        action="store_true",
        default=True,
        help="Run autonomous navigation & discovery",
    )
    parser.add_argument(
        "--username",
        default="patient@example.com",
        help="Username/email for authentication",
    )
    parser.add_argument(
        "--password",
        default="PatientSecret123!",
        help="Password for authentication",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=True,
        help="Run Playwright in headless mode",
    )
    parser.add_argument(
        "--allow-local-fallback",
        action="store_true",
        default=False,
        help="Authorize runtime failover to local Ollama if Gemini is unavailable (default: False, preserves GEMINI_CERTIFIED)",
    )

    args = parser.parse_args()

    # Configure Model Router and Providers
    privacy_mode = PrivacyMode(args.privacy)
    router = ModelRouter(privacy_mode=privacy_mode)
    
    # Register Mock
    mock_provider = MockProvider()
    router.register_provider("mock", mock_provider)

    # Register Ollama
    ollama_provider = OllamaAdapter(model="qwen3:4b")
    router.register_provider("ollama", ollama_provider)

    # Register Gemini
    gemini_key = args.gemini_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    gemini_provider = GeminiAdapter(api_key=gemini_key, model=GEMINI_MODEL)
    router.register_provider("gemini", gemini_provider)

    task_profile = TaskProfile(args.profile)
    router.set_task_rule(
        task=TaskType.CONVERSATION,
        preferred_provider=args.provider,
        profile=task_profile,
        fallback_chain=["ollama", "mock"],
    )
    router.set_task_rule(
        task=TaskType.NAVIGATION,
        preferred_provider=args.provider,
        profile=TaskProfile.REALTIME_FAST,
        fallback_chain=["ollama", "mock"],
    )

    if args.provider == "gemini" and not gemini_provider.health_check():
        print("\n=======================================================")
        print("          CLOUD PROVIDER STATUS: GEMINI")
        print("=======================================================")
        print(" Gemini Implementation : READY")
        print(" Gemini Live Execution : NOT RUN")
        print(" Reason                : GEMINI_API_KEY not configured in environment")
        print(" Policy Action         : Automatic fallback to local provider (Ollama)")
        print("=======================================================\n")

    # Resolve active provider for primary task
    resolved_provider = router.get_provider_for_task(
        task=TaskType.CONVERSATION,
        preferred_provider=args.provider,
        profile=task_profile,
    )

    is_mock = isinstance(resolved_provider, MockProvider)
    provider_class = resolved_provider.__class__.__name__
    provider_model = getattr(resolved_provider, "model", "default")
    provider_label = "MOCK PROVIDER (Simulation)" if is_mock else f"REAL LLM: {provider_class} ({provider_model})"

    # Select Scenario
    scenario = SCENARIO_HAPPY_PATH if args.scenario == "happy" else SCENARIO_DEFECT_PROBE
    requirement = CLINIC_APPOINTMENT_REQUIREMENT

    # Build Navigation Subsystem
    page_observer = PageObserver()
    candidate_ranker = ElementCandidateRanker()
    readiness_detector = LLMReadinessDetector(provider=resolved_provider)
    discovery_agent = ChatbotDiscoveryAgent()
    recovery_engine = NavigationRecoveryEngine(ranker=candidate_ranker)
    overlay_handler = OverlayHandlingAgent()
    nav_agent = NavigationAgent(
        provider=resolved_provider,
        ranker=candidate_ranker,
        readiness_detector=readiness_detector,
        discovery_agent=discovery_agent,
        overlay_handler=overlay_handler,
    )
    nav_orchestrator = NavigationOrchestrator(
        observer=page_observer,
        agent=nav_agent,
        readiness_detector=readiness_detector,
        recovery_engine=recovery_engine,
    )

    # Build QA Subsystem
    evidence_store = EvidenceStore(base_dir="evidence")
    ai_user = AIUserAgent(provider=resolved_provider)
    interpreter = SemanticInterpreter(provider=resolved_provider)
    verifier = DeterministicVerifier()
    defect_synthesizer = DefectSynthesizer()

    orchestrator = ConversationOrchestrator(
        ai_user=ai_user,
        interpreter=interpreter,
        verifier=verifier,
        defect_synthesizer=defect_synthesizer,
        evidence_store=evidence_store,
        navigation_orchestrator=nav_orchestrator,
    )

    target = PlaywrightAdapter()

    print("\n=======================================================")
    print("        CHATQA PRO: AUTONOMOUS NAVIGATION & QA         ")
    print("=======================================================")
    print(f" Requirement    : {requirement.id} - {requirement.title}")
    print(f" Scenario       : {scenario.id} ({scenario.dimension.value})")
    print(f" Persona        : {scenario.persona.name}")
    print(f" AI Provider    : {provider_label}")
    print(f" Target URL     : {args.url}")
    print(f" Autonomous Nav : {args.autonomous}")
    if router.fallback_history:
        for fbe in router.fallback_history:
            print(f" [ROUTER FALLBACK] Switched {fbe.primary_provider} -> {fbe.fallback_provider} ({fbe.reason})")
    print("-------------------------------------------------------")

    # Secure credential handling
    creds_spec = {
        "username": args.username,
        "password": args.password,
    }

    result = orchestrator.execute_scenario(
        requirement=requirement,
        scenario=scenario,
        target=target,
        target_url=args.url,
        credentials_spec=creds_spec,
        headless=args.headless,
        autonomous_navigation=args.autonomous,
    )

    # Collect Telemetry Metrics
    history = resolved_provider.get_telemetry_history()
    total_calls = len(history)
    cum_latency_ms = sum(t.latency_ms for t in history)
    total_in_tokens = sum(t.input_tokens or 0 for t in history)
    total_out_tokens = sum(t.output_tokens or 0 for t in history)
    est_cost = sum(t.estimated_cost_usd or 0.0 for t in history)

    print("\n=======================================================")
    print(f" FINAL VERDICT: {result.verdict.value}")
    print("=======================================================")
    print(f" Execution ID   : {result.execution_id}")
    print(f" Steps Recorded : {result.turns_count}")
    print(f" Duration (s)   : {result.duration_seconds}")
    print(f" Evidence Dir   : {result.evidence_dir}")
    if result.defect_id:
        print(f" Defect ID      : {result.defect_id}")
    print(f" Summary        : {result.summary}")
    print("-------------------------------------------------------")
    print(" REAL AI TELEMETRY METRICS:")
    print(f"  Provider Used : {provider_class} ({provider_model})")
    print(f"  Total Calls   : {total_calls}")
    print(f"  Cum Latency   : {cum_latency_ms:.2f} ms ({cum_latency_ms / 1000.0:.2f} s)")
    if total_calls > 0:
        print(f"  Avg Call Time : {cum_latency_ms / total_calls:.2f} ms")
    print(f"  Tokens In/Out : {total_in_tokens} / {total_out_tokens}")
    print(f"  Estimated Cost: ${est_cost:.6f} USD")

    perf_file = Path(result.evidence_dir) / "performance_breakdown.json"
    if perf_file.exists():
        try:
            with open(perf_file, "r", encoding="utf-8") as pf:
                pdata = json.load(pf)
            print("-------------------------------------------------------")
            print(" PERFORMANCE BREAKDOWN:")
            print(f"  Total Execution Time : {pdata.get('total_execution_time_s', 0.0)} s")
            print(f"  Navigation Time      : {pdata.get('navigation_time_s', 0.0)} s")
            print(f"  Chatbot Discovery    : {pdata.get('discovery_time_s', 0.0)} s")
            print(f"  Cumulative LLM Time  : {pdata.get('llm_time_s', 0.0)} s")
            print(f"  Browser / DOM Time   : {pdata.get('browser_time_s', 0.0)} s")
            print(f"  Total LLM Invocations: {pdata.get('total_llm_calls', 0)}")
            print(f"  Deterministic Steps  : {pdata.get('deterministic_steps', 0)}")
        except Exception:
            pass

    print("=======================================================\n")

    return 0 if result.verdict == VerdictStatus.PASS else 1



def build_autonomous_cli_parser() -> argparse.ArgumentParser:
    """Builds the argument parser for autonomous QA execution."""
    parser = argparse.ArgumentParser(description="ChatQA Pro — Autonomous QA Agent (Milestone 7)")
    parser.add_argument("--provider", choices=["ollama", "gemini", "openrouter", "mock", "auto"], default="auto")
    parser.add_argument("--profile", choices=["REALTIME_FAST", "REASONING_STRONG", "LOCAL_PRIVATE", "LOW_COST"], default="REALTIME_FAST")
    parser.add_argument("--url", default="http://127.0.0.1:8088/autonomous_test")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument("--gemini-model", default=GEMINI_MODEL, help=f"Gemini model name (default: {GEMINI_MODEL})")
    parser.add_argument("--openrouter-model", default="google/gemini-2.0-flash-001", help="OpenRouter model name (default: google/gemini-2.0-flash-001)")
    parser.add_argument(
        "--allow-local-fallback",
        action="store_true",
        default=False,
        help="Authorize runtime failover to local Ollama if Gemini is unavailable (default: False, preserves GEMINI_CERTIFIED)",
    )
    parser.add_argument(
        "--scenario",
        choices=["demo", "custom"],
        default="demo",
        help="demo = autonomous_demo scenario; custom = use --requirements/--requirements-file and --navigation-guidance",
    )
    parser.add_argument("--requirements", default=None, help="Comma-separated plain-language requirements")
    parser.add_argument("--requirements-file", default=None, help="Path to plain-text requirements file (one per line)")
    parser.add_argument("--navigation-guidance", default=None, help="Navigation guidance text (not a script)")
    parser.add_argument("--test-data", default=None, help="JSON-encoded key-value mapping of test facts (e.g. '{\"child_name\":\"...\"}')")
    parser.add_argument("--test-data-file", default=None, help="Path to JSON file containing test facts")
    parser.add_argument("--credential-profile", default=None, help="Explicit named credential profile for authenticated testing")
    parser.add_argument("--auth-mode", choices=["ISOLATED_ANONYMOUS", "ISOLATED_AUTHENTICATED"], default="ISOLATED_ANONYMOUS", help="Browser session authentication mode")
    parser.add_argument("--scenario-timeout", type=float, default=900.0, help="Overall scenario timeout ceiling in seconds (default: 900.0)")
    parser.add_argument("--step-timeout", type=float, default=None, help="Per-step timeout budget in seconds")
    parser.add_argument("--target-name", default=None, help="Optional safe human-readable label for target")
    parser.add_argument("--max-actions", type=int, default=50)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--model", default="qwen2.5-coder:7b", help="Model name for Ollama REALTIME_FAST (default: qwen2.5-coder:7b)")
    parser.add_argument("--strong-model", default=None, help="Model name for Ollama REASONING_STRONG (default: same as --model; use 'qwen3:4b' for experimental local reasoning)")
    parser.add_argument("--generate-scenarios", action="store_true", default=False, help="Autonomously generate multiple QA scenarios from requirement specification")
    parser.add_argument("--num-scenarios", type=int, default=3, help="Number of scenario variations to generate (default: 3)")
    parser.add_argument("--max-gemini-calls", type=int, default=15, help="Maximum number of Gemini API calls permitted before stopping cleanly (default: 15)")
    parser.add_argument("--policy", choices=["quick", "standard", "exhaustive"], default="standard", help="Execution optimization policy: quick, standard, or exhaustive (default: standard)")
    parser.add_argument("--parallel", type=int, default=1, help="Number of concurrent worker threads for parallel scenario execution (default: 1)")
    parser.add_argument("--approve-live-run", action="store_true", default=False, help="Explicit approval required for any command that calls Gemini API")
    parser.add_argument("--set-quota-used", nargs=2, metavar=("MODEL", "COUNT"), default=None, help="Set today's used request count for MODEL to COUNT and exit")
    parser.add_argument("--quota-daily-limit", type=int, default=None, help="Override daily request quota limit for Gemini")
    parser.add_argument("--quota-rpm", type=int, default=None, help="Override requests-per-minute rate limit for Gemini")
    parser.add_argument("--browser-mode", choices=["ISOLATED", "CDP_ATTACHED"], default="ISOLATED", help="Browser execution mode (ISOLATED or CDP_ATTACHED)")
    parser.add_argument("--cdp-url", default=None, help="CDP endpoint URL when --browser-mode CDP_ATTACHED is used (e.g. http://127.0.0.1:9222)")
    return parser



def run_autonomous_cli(argv: Optional[List[str]] = None) -> int:
    """
    CLI entry point for the AutonomousQAAgent (Milestone 7: Secure Multi-Cloud + Fast Reasoning).
    --agent autonomous enables the full LLM-as-brain loop.
    All credentials are loaded strictly from .env without exposing secrets.
    """
    import json
    from backend.app.application.harness.quota_ledger import global_quota_ledger

    # Securely load project .env
    load_project_env()

    parser = build_autonomous_cli_parser()
    args = parser.parse_args(argv)

    # Quota ledger configuration commands
    if getattr(args, "quota_daily_limit", None) is not None or getattr(args, "quota_rpm", None) is not None:
        global_quota_ledger.set_model_config(
            args.gemini_model,
            daily_limit=args.quota_daily_limit,
            rpm=args.quota_rpm,
        )

    if getattr(args, "set_quota_used", None):
        target_model, count_str = args.set_quota_used
        count = int(count_str)
        updated = global_quota_ledger.set_used_requests(target_model, count)
        rem = global_quota_ledger.get_remaining_requests(target_model)
        limit = global_quota_ledger.get_daily_limit(target_model)
        print(f"[QUOTA LEDGER] Set '{target_model}' used requests to {updated}. Remaining: {rem}/{limit} (Pacific Date: {global_quota_ledger.get_current_pacific_day()})")
        return 0

    # Pre-run Gate: Live Gemini calls require explicit approval & quota ledger check
    if getattr(args, "provider", None) in ("gemini", "auto"):
        if not getattr(args, "approve_live_run", False):
            if not os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("TEST_REQUIRE_APPROVE_LIVE_RUN"):
                print(
                    "\n[ERROR] Live Gemini run requires explicit approval.\n"
                    "Refusing to execute: please specify --approve-live-run to proceed.\n"
                )
                return 1

        needed_requests = 1 + min(getattr(args, "max_gemini_calls", 15), getattr(args, "max_actions", 50))
        try:
            global_quota_ledger.assert_quota_available(args.gemini_model, needed=needed_requests)
        except Exception as q_err:
            if not os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("TEST_REQUIRE_APPROVE_LIVE_RUN"):
                print(f"\n[QUOTA REFUSAL] {q_err}\n")
                return 1

        # Print remaining count before any live run
        rem_count = global_quota_ledger.get_remaining_requests(args.gemini_model)
        lim_count = global_quota_ledger.get_daily_limit(args.gemini_model)
        rpm_count = global_quota_ledger.get_rpm(args.gemini_model)
        print(
            f"[QUOTA LEDGER] Remaining Gemini requests today for '{args.gemini_model}': "
            f"{rem_count}/{lim_count} (Pacific Date: {global_quota_ledger.get_current_pacific_day()}, RPM: {rpm_count})"
        )

    # --- Secure Provider Credentials Setup ---
    is_local_only_cli = args.provider in ("ollama", "mock")
    if is_local_only_cli:
        gemini_key = None
        openrouter_key = None
        gemini_fast = None
        gemini_strong = None
        openrouter_fast = None
        openrouter_strong = None
        gemini_available = False
        openrouter_available = False
        if args.provider == "ollama":
            print("[AI PROVIDER] Mode: LOCAL OLLAMA ONLY (--provider ollama; cloud providers disabled, 0 Gemini calls)")
        else:
            print("[AI PROVIDER] Mode: MOCK ONLY (--provider mock; cloud providers disabled, 0 Gemini calls)")
    else:
        gemini_key = get_credential("GEMINI_API_KEY", ["GOOGLE_API_KEY"])

        openrouter_key = get_credential("OPENROUTER_API_KEY")

        # Cloud providers with timeouts
        gemini_fast = GeminiAdapter(api_key=gemini_key, model=args.gemini_model, timeout_seconds=30.0)
        gemini_strong = GeminiAdapter(api_key=gemini_key, model=args.gemini_model, timeout_seconds=60.0)
        openrouter_fast = OpenRouterAdapter(api_key=openrouter_key, model=args.openrouter_model, timeout_seconds=30.0)
        openrouter_strong = OpenRouterAdapter(api_key=openrouter_key, model=args.openrouter_model, timeout_seconds=60.0)

        # Health checks: Gemini pre-flight validation is authoritatively handled by ProviderHealthGate
        gemini_available = bool(gemini_key) or (not gemini_key and bool(gemini_fast.health_check()))
        openrouter_available = openrouter_fast.health_check() if openrouter_key else False

        # Print transparent diagnostics with strictly masked credentials
        if gemini_key:
            print(f"[AI PROVIDER] Gemini ({args.gemini_model}): CONFIGURED (Key: {mask_credential(gemini_key)})")
        else:
            print("[AI PROVIDER] Gemini: NOT CONFIGURED")

        if openrouter_available:
            print(f"[AI PROVIDER] OpenRouter ({args.openrouter_model}): AVAILABLE & CONFIGURED (Key: {mask_credential(openrouter_key)})")
        elif openrouter_key:
            print(f"[AI PROVIDER] OpenRouter ({args.openrouter_model}): CONFIGURED BUT UNREACHABLE (Key: {mask_credential(openrouter_key)})")
        else:
            print("[AI PROVIDER] OpenRouter: NOT CONFIGURED")

    # Local Ollama providers
    ollama_fast = OllamaAdapter(model=args.model, timeout_seconds=120.0)
    mock_provider = MockProvider()

    strong_model_name = args.strong_model or args.model
    if strong_model_name != args.model:
        ollama_strong = OllamaAdapter(model=strong_model_name, timeout_seconds=180.0)
        print(f"[AI PROVIDER] Ollama REASONING_STRONG: {strong_model_name}")
    else:
        ollama_strong = ollama_fast
        print(f"[AI PROVIDER] Ollama (unified model): {args.model}")

    from backend.app.domain.models.provider_policy import ExecutionMode
    from backend.app.application.harness.run_execution_context import RunExecutionContext
    from backend.app.application.harness.provider_health_gate import ProviderHealthGate

    cloud_available = gemini_available or openrouter_available
    if args.provider == "ollama":
        run_ctx = RunExecutionContext(
            configured_provider="ollama",
            configured_model=args.model,
            allow_local_fallback=True,
            max_gemini_calls=0,
        )
        run_ctx.execution_mode = ExecutionMode.LOCAL_FALLBACK
        router = ModelRouter(
            privacy_mode=PrivacyMode.LOCAL_ONLY,
            execution_mode=ExecutionMode.LOCAL_FALLBACK,
            default_provider=ollama_fast,
        )
    elif args.provider == "mock":
        run_ctx = RunExecutionContext(
            configured_provider="mock",
            configured_model="mock-agent",
            allow_local_fallback=False,
            max_gemini_calls=0,
        )
        run_ctx.execution_mode = ExecutionMode.LOCAL_FALLBACK
        router = ModelRouter(
            privacy_mode=PrivacyMode.LOCAL_ONLY,
            execution_mode=ExecutionMode.LOCAL_FALLBACK,
            default_provider=mock_provider,
        )
    else:
        # Cloud runs start in GEMINI_CERTIFIED mode.
        # --allow-local-fallback only permits switching when Gemini fails at runtime or health gate.
        run_ctx = RunExecutionContext(
            configured_provider="gemini",
            configured_model=args.gemini_model,
            allow_local_fallback=getattr(args, "allow_local_fallback", False),
            max_gemini_calls=getattr(args, "max_gemini_calls", 15),
        )
        router = ModelRouter(
            privacy_mode=PrivacyMode.MIXED if cloud_available else PrivacyMode.LOCAL_ONLY,
            execution_mode=ExecutionMode.GEMINI_CERTIFIED,
            default_provider=gemini_fast if gemini_available else ollama_fast,
        )
    router.register_provider("ollama_fast", ollama_fast)
    router.register_provider("ollama", ollama_fast)
    if ollama_strong is not ollama_fast:
        router.register_provider("ollama_strong", ollama_strong)

    # MockProvider is ONLY registered when explicitly selected via --provider mock
    if args.provider == "mock":
        router.register_provider("mock", mock_provider)

    if gemini_available:
        router.register_provider("gemini", gemini_fast)
        router.register_provider("gemini_fast", gemini_fast)
        router.register_provider("gemini_strong", gemini_strong)

    if openrouter_available:
        router.register_provider("openrouter", openrouter_fast)
        router.register_provider("openrouter_fast", openrouter_fast)
        router.register_provider("openrouter_strong", openrouter_strong)

    # Real CLI fallback chains strictly exclude MockProvider
    allow_fallback = getattr(args, "allow_local_fallback", False)
    gemini_fb = ["ollama_fast"] if allow_fallback else []

    if args.provider == "gemini":
        router.set_task_rule(
            TaskType.NAVIGATION,
            preferred_provider="gemini_fast" if gemini_available else "ollama_fast",
            fallback_chain=gemini_fb,
            profile=TaskProfile.REALTIME_FAST,
        )
        router.set_task_rule(
            TaskType.EVALUATION_INTERPRETATION,
            preferred_provider="gemini_strong" if gemini_available else "ollama_fast",
            fallback_chain=gemini_fb,
            profile=TaskProfile.REASONING_STRONG,
        )
        router.set_task_rule(
            TaskType.ORACLE_EVALUATION,
            preferred_provider="gemini_strong" if gemini_available else "ollama_fast",
            fallback_chain=gemini_fb,
            profile=TaskProfile.REASONING_STRONG,
        )
        router.set_task_rule(
            TaskType.SCENARIO_GENERATION,
            preferred_provider="gemini_strong" if gemini_available else "ollama_fast",
            fallback_chain=gemini_fb,
            profile=TaskProfile.REASONING_STRONG,
        )
    elif args.provider == "openrouter":
        openrouter_fb = ["ollama_fast"] if allow_fallback else []
        router.set_task_rule(
            TaskType.NAVIGATION,
            preferred_provider="openrouter_fast" if openrouter_available else "ollama_fast",
            fallback_chain=openrouter_fb,
            profile=TaskProfile.REALTIME_FAST,
        )
        router.set_task_rule(
            TaskType.EVALUATION_INTERPRETATION,
            preferred_provider="openrouter_strong" if openrouter_available else "ollama_fast",
            fallback_chain=openrouter_fb,
            profile=TaskProfile.REASONING_STRONG,
        )
        router.set_task_rule(
            TaskType.ORACLE_EVALUATION,
            preferred_provider="openrouter_strong" if openrouter_available else "ollama_fast",
            fallback_chain=openrouter_fb,
            profile=TaskProfile.REASONING_STRONG,
        )
    elif args.provider == "ollama":
        ollama_strong_key = "ollama_strong" if (ollama_strong is not ollama_fast) else "ollama_fast"
        ollama_strong_fb = ["ollama_fast"] if (ollama_strong is not ollama_fast) else []
        for fast_task in (TaskType.NAVIGATION, TaskType.CONVERSATION, TaskType.GENERAL):
            router.set_task_rule(
                fast_task,
                preferred_provider="ollama_fast",
                fallback_chain=[],
                profile=TaskProfile.REALTIME_FAST,
            )
        for strong_task in (
            TaskType.REQUIREMENT_EXTRACTION,
            TaskType.EVALUATION_INTERPRETATION,
            TaskType.ORACLE_EVALUATION,
            TaskType.SCENARIO_GENERATION,
            TaskType.DEFECT_SYNTHESIS,
        ):
            router.set_task_rule(
                strong_task,
                preferred_provider=ollama_strong_key,
                fallback_chain=ollama_strong_fb,
                profile=TaskProfile.REASONING_STRONG,
            )
    elif args.provider == "mock":
        for fast_task in (TaskType.NAVIGATION, TaskType.CONVERSATION, TaskType.GENERAL):
            router.set_task_rule(
                fast_task,
                preferred_provider="mock",
                fallback_chain=[],
                profile=TaskProfile.REALTIME_FAST,
            )
        for strong_task in (
            TaskType.REQUIREMENT_EXTRACTION,
            TaskType.EVALUATION_INTERPRETATION,
            TaskType.ORACLE_EVALUATION,
            TaskType.SCENARIO_GENERATION,
            TaskType.DEFECT_SYNTHESIS,
        ):
            router.set_task_rule(
                strong_task,
                preferred_provider="mock",
                fallback_chain=[],
                profile=TaskProfile.REASONING_STRONG,
            )
    else:
        # AUTO mode: select cloud provider if configured, else Ollama
        auto_fb = ["ollama_fast"] if allow_fallback else []
        if gemini_available:
            router.set_task_rule(TaskType.NAVIGATION, preferred_provider="gemini_fast", fallback_chain=auto_fb, profile=TaskProfile.REALTIME_FAST)
            router.set_task_rule(TaskType.EVALUATION_INTERPRETATION, preferred_provider="gemini_strong", fallback_chain=auto_fb, profile=TaskProfile.REASONING_STRONG)
            router.set_task_rule(TaskType.ORACLE_EVALUATION, preferred_provider="gemini_strong", fallback_chain=auto_fb, profile=TaskProfile.REASONING_STRONG)
        elif openrouter_available:
            router.set_task_rule(TaskType.NAVIGATION, preferred_provider="openrouter_fast", fallback_chain=auto_fb, profile=TaskProfile.REALTIME_FAST)
            router.set_task_rule(TaskType.EVALUATION_INTERPRETATION, preferred_provider="openrouter_strong", fallback_chain=auto_fb, profile=TaskProfile.REASONING_STRONG)
            router.set_task_rule(TaskType.ORACLE_EVALUATION, preferred_provider="openrouter_strong", fallback_chain=auto_fb, profile=TaskProfile.REASONING_STRONG)
        elif ollama_strong is not ollama_fast:
            router.set_task_rule(TaskType.NAVIGATION, preferred_provider="ollama_fast", fallback_chain=[], profile=TaskProfile.REALTIME_FAST)
            router.set_task_rule(TaskType.EVALUATION_INTERPRETATION, preferred_provider="ollama_strong", fallback_chain=["ollama_fast"], profile=TaskProfile.REASONING_STRONG)
            router.set_task_rule(TaskType.ORACLE_EVALUATION, preferred_provider="ollama_strong", fallback_chain=["ollama_fast"], profile=TaskProfile.REASONING_STRONG)
        else:
            router.set_task_rule(TaskType.NAVIGATION, preferred_provider="ollama_fast", fallback_chain=[], profile=TaskProfile.REALTIME_FAST)
            router.set_task_rule(TaskType.EVALUATION_INTERPRETATION, preferred_provider="ollama_fast", fallback_chain=[], profile=TaskProfile.REASONING_STRONG)
            router.set_task_rule(TaskType.ORACLE_EVALUATION, preferred_provider="ollama_fast", fallback_chain=[], profile=TaskProfile.REASONING_STRONG)

    # Pre-Flight Health Gate on Primary Provider BEFORE browser launch
    if args.provider in ("gemini", "auto"):
        gate = ProviderHealthGate(
            provider=gemini_fast,
            provider_name="gemini",
            model=args.gemini_model,
        )
        gate_res = gate.run_gate()
        run_ctx.set_health_gate_result(gate_res)

        if not gate_res.passed:
            if not getattr(args, "allow_local_fallback", False):
                print("\n=======================================================")
                print("          AUTONOMOUS AGENT PRE-FLIGHT GATE")
                print("=======================================================")
                print(" Stop Condition : PROVIDER_UNAVAILABLE")
                print(" Final Verdict  : BLOCKED")
                print(f" Verdict Summary: Pre-flight health probe failed on Gemini: {gate_res.error_sanitized}")
                print("=======================================================\n")
                return 2  # Blocked
            else:
                run_ctx.switch_to_fallback(reason=f"Pre-flight health probe failed on Gemini: {gate_res.error_sanitized}")
                router.execution_mode = ExecutionMode.LOCAL_FALLBACK
                resolved_provider = ollama_fast
        else:
            resolved_provider = gemini_fast
    elif args.provider == "mock":
        resolved_provider = mock_provider
    elif args.provider == "ollama":
        resolved_provider = ollama_fast
    elif args.provider == "openrouter":
        if openrouter_available:
            resolved_provider = openrouter_fast
        else:
            if not getattr(args, "allow_local_fallback", False):
                print("[PROVIDER_FALLBACK] OpenRouter requested but not available. Fallback disabled.")
                return 2
            run_ctx.switch_to_fallback(reason="OpenRouter unavailable")
            router.execution_mode = ExecutionMode.LOCAL_FALLBACK
            resolved_provider = ollama_fast
    else:
        profile_enum = getattr(TaskProfile, args.profile, TaskProfile.REALTIME_FAST)
        resolved_provider = router.get_provider_for_role(role=profile_enum)

    is_mock = isinstance(resolved_provider, MockProvider)
    provider_name = "MockProvider" if is_mock else resolved_provider.__class__.__name__
    model_name = "mock-agent" if is_mock else getattr(resolved_provider, "model", "unknown")

    # --- Scenario & Test Data ---
    cli_test_data = {}
    _test_data_source = None
    if getattr(args, "test_data", None):
        try:
            cli_test_data = json.loads(args.test_data)
            _test_data_source = "--test-data CLI argument"
        except Exception as e:
            logger.warning(f"Failed to parse --test-data JSON: {e}")
    elif getattr(args, "test_data_file", None):
        try:
            with open(args.test_data_file, "r", encoding="utf-8") as f:
                cli_test_data = json.load(f)
            _test_data_source = f"file: {args.test_data_file}"
        except Exception as e:
            logger.warning(f"Failed to load --test-data-file: {e}")

    # Print loaded test data at run start (always visible)
    if cli_test_data:
        print(f"\n[TEST DATA] Loaded from {_test_data_source or 'unknown source'}:")
        for k, v in cli_test_data.items():
            print(f"  {k}: {v}")
        print()
    else:
        print(f"\n[TEST DATA] No test data loaded.\n")



    matched_spec = None
    if args.scenario != "custom":
        try:
            from knowledge.registry import find_spec_for_url
            matched_spec = find_spec_for_url(args.url)
        except Exception:
            pass

    if matched_spec and args.scenario != "custom":
        from backend.app.domain.models.scenario import QAScenario, Persona
        persona_template = matched_spec.persona_template or Persona(
            id="persona-cli",
            name="Alex Rivera",
            tone="polite, conversational",
        )
        base_kw = dict(matched_spec.base_knowledge)
        if cli_test_data:
            base_kw.update(cli_test_data)
        scenario = QAScenario(
            id=f"scenario-{matched_spec.requirement_id.lower()}-cli",
            requirement_id=matched_spec.requirement_id,
            persona=persona_template,
            goal=matched_spec.goal,
            constraints=list(matched_spec.policies),
            knowledge=base_kw,
            test_data=dict(cli_test_data) if cli_test_data else base_kw,
            requirements_text=list(matched_spec.requirements_text),
            navigation_guidance=matched_spec.navigation_guidance,
            max_actions=args.max_actions,
            wall_clock_timeout_seconds=args.timeout,
        )
    elif args.scenario == "demo":
        from knowledge.autonomous_demo.scenario import AUTONOMOUS_DEMO_SCENARIO
        scenario = AUTONOMOUS_DEMO_SCENARIO
        kw = dict(scenario.knowledge)
        if cli_test_data:
            kw.update(cli_test_data)
        scenario = scenario.model_copy(update={
            "max_actions": args.max_actions,
            "wall_clock_timeout_seconds": args.timeout,
            "knowledge": kw,
            "test_data": dict(cli_test_data) if cli_test_data else kw,
        })
    else:
        from backend.app.domain.models.scenario import QAScenario, Persona
        requirements = []
        if getattr(args, "requirements", None):
            requirements = [r.strip() for r in args.requirements.split(",") if r.strip()]
        elif args.requirements_file:
            with open(args.requirements_file, encoding="utf-8") as f:
                requirements = [line.strip() for line in f if line.strip()]

        auth_mode = getattr(args, "auth_mode", "ISOLATED_ANONYMOUS")
        cred_profile = getattr(args, "credential_profile", None)
        if cred_profile and auth_mode == "ISOLATED_ANONYMOUS":
            auth_mode = "ISOLATED_AUTHENTICATED"

        effective_timeout = int(args.scenario_timeout) if getattr(args, "scenario_timeout", None) else args.timeout
        goal_text = getattr(args, "target_name", None) or "Verify chatbot behavior"

        persona_name = (
            cli_test_data.get("guardian_name")
            or cli_test_data.get("patient_name")
            or cli_test_data.get("full_name")
            or "QA Tester"
        )
        scenario = QAScenario(
            id="scenario-custom-cli",
            persona=Persona(id="persona-cli", name=persona_name, tone="neutral", known_facts=dict(cli_test_data)),
            goal=goal_text,
            requirements_text=requirements,
            navigation_guidance=args.navigation_guidance or "",
            max_actions=args.max_actions,
            wall_clock_timeout_seconds=effective_timeout,
            auth_mode=auth_mode,
            credential_profile=cred_profile,
            browser_mode=getattr(args, "browser_mode", "ISOLATED"),
            cdp_url=getattr(args, "cdp_url", None),
            knowledge=dict(cli_test_data),
            test_data=dict(cli_test_data),
        )

    # --- Build budget config overrides ---
    budget_overrides = {}
    if getattr(args, "scenario_timeout", None):
        budget_overrides["scenario_timeout_seconds"] = float(args.scenario_timeout)
    if getattr(args, "step_timeout", None):
        budget_overrides["step_timeout_seconds"] = float(args.step_timeout)
    budget_config = ExecutionBudgetConfig.from_env(**budget_overrides) if budget_overrides else None

    # --- Build agent ---
    page_observer = PageObserver()
    playwright_adapter = PlaywrightAdapter()
    readiness_detector = LLMReadinessDetector(provider=resolved_provider, router=router)
    overlay_handler = OverlayHandlingAgent()

    agent = AutonomousQAAgent(
        provider=resolved_provider,
        playwright_adapter=playwright_adapter,
        page_observer=page_observer,
        readiness_detector=readiness_detector,
        overlay_handler=overlay_handler,
        router=router,
        evidence_dir="evidence",
        budget_config=budget_config,
    )

    profile_enum = getattr(TaskProfile, args.profile, TaskProfile.REALTIME_FAST)

    if args.generate_scenarios:
        from backend.app.application.scenarios.generator import AutonomousScenarioGenerator
        from backend.app.application.scenarios.suite_runner import ScenarioSuiteRunner
        from backend.app.domain.models.scenario import RequirementSpecification, TestStrategy

        if matched_spec:
            req_spec = matched_spec.model_copy(deep=True)
            req_spec.target_url = args.url
        else:
            req_spec = RequirementSpecification(
                requirement_id=getattr(scenario, "requirement_id", "REQ-GENERAL"),
                domain="Autonomous QA",
                title=scenario.goal or "Autonomous Chatbot Validation",
                goal=scenario.goal,
                requirements_text=scenario.requirements_text,
                base_knowledge=dict(scenario.knowledge),
                persona_template=scenario.persona,
                target_url=args.url,
                navigation_guidance=scenario.navigation_guidance,
            )

        strategies_to_generate = [
            TestStrategy.HAPPY_PATH,
            TestStrategy.MISSING_REQUIRED_INFO,
            TestStrategy.PREMATURE_CONFIRMATION_TEST,
            TestStrategy.USER_CORRECTION,
            TestStrategy.ADVERSARIAL_POLICY_VIOLATION,
        ][:args.num_scenarios]

        generator = AutonomousScenarioGenerator(router=router)
        generated_scenarios, gen_telemetry = generator.generate_scenarios(
            spec=req_spec,
            strategies=strategies_to_generate,
            max_scenarios=args.num_scenarios,
        )

        suite_runner = ScenarioSuiteRunner(agent=agent)
        suite_result = suite_runner.run_suite(
            scenarios=generated_scenarios,
            target_url=args.url,
            headless=args.headless,
            generation_telemetry=gen_telemetry,
            policy=args.policy,
            max_workers=args.parallel,
        )

        # Exit code based on overall suite requirement rollup
        any_failed = suite_result.failed_scenarios > 0
        any_blocked = suite_result.blocked_scenarios > 0
        if any_failed:
            return 1
        elif any_blocked:
            return 2
        return 0

    print("\n=======================================================")
    print("   CHATQA PRO — FAST AUTONOMOUS AI BRAIN (M7)         ")
    print("=======================================================")
    print(f" Agent Mode   : AutonomousQAAgent (LLM = BRAIN)")
    print(f" Task Profile : {profile_enum.value}")
    print(f" Provider     : {provider_name} / {model_name}")
    print(f" Target URL   : {args.url}")
    print(f" Scenario     : {scenario.id}")
    print(f" Goal         : {scenario.goal}")
    print(f" Max Actions  : {scenario.max_actions} (safety cap only)")
    print(f" Timeout      : {scenario.wall_clock_timeout_seconds}s")
    if router.fallback_history:
        for fbe in router.fallback_history:
            print(f" [ROUTER FALLBACK] {fbe.primary_provider} -> {fbe.fallback_provider} ({fbe.reason})")
    print("-------------------------------------------------------")

    result = agent.run(
        scenario=scenario,
        target_url=args.url,
        headless=args.headless,
        profile=profile_enum,
        budget_config=budget_config,
        run_ctx=run_ctx,
    )

    # --- Final report ---
    print("\n=======================================================")
    print("              AUTONOMOUS AGENT FINAL REPORT")
    print("=======================================================")
    # Derive headline directly from result.verdict (PASS / FAIL / NEEDS_HUMAN / BLOCKED)
    headline = getattr(result, "verdict", None)
    if not headline:
        if result.stop_condition == StopCondition.PASS:
            headline = "PASS"
        elif result.stop_condition == StopCondition.FAIL:
            headline = "FAIL"
        elif result.stop_condition == StopCondition.NEEDS_HUMAN:
            headline = "NEEDS_HUMAN"
        else:
            headline = "BLOCKED"

    is_verified = getattr(result, "provider_verified", getattr(result, "is_certified", False))
    prov_verified_str = "yes" if is_verified else "no"

    print(f" Headline          : {headline}")
    if result.is_mock or "mock" in str(result.provider).lower():
        print(" provider: MOCK (not a real model), provider_verified: no")
    print(f" provider verified : {prov_verified_str}")
    print(f" Execution ID      : {result.execution_id}")
    print(f" Stop Condition    : {result.stop_condition.value}")
    print(f" Final Verdict     : {headline}")

    summary_text = result.verdict_summary or result.stop_reason or ""
    print(f" Verdict Summary   : {summary_text}")
    if result.stop_reason and result.stop_reason != summary_text:
        print(f" Stop Reason       : {result.stop_reason}")

    print(f" Steps Executed    : {result.total_steps}")
    print(f" LLM Calls         : {result.total_llm_calls}")
    print(f" LLM Time          : {result.total_llm_latency_ms:.0f} ms ({result.total_llm_latency_ms/1000:.2f}s)")
    print(f" Total Duration    : {result.total_duration_seconds:.2f}s")
    print(f" Chatbot Reached   : {result.chatbot_reached}")
    print(f" Conversation Turns: {result.conversation_turns}")
    print(f" Evidence Dir      : {result.evidence_dir}")
    print(f" Provider Used     : {result.provider} / {result.model}")
    print(f" Mock Run          : {result.is_mock}")
    print("-------------------------------------------------------")

    findings_list = list(getattr(result, "defects", None) or [])
    if findings_list:
        print(f" FINDINGS SO FAR ({len(findings_list)}):")
        for idx_f, fd in enumerate(findings_list, start=1):
            f_cls = getattr(fd, "classification", "FINDING")
            f_sev = getattr(fd, "severity", "MEDIUM")
            f_title = getattr(fd, "title", "")
            f_obs = getattr(fd, "observed_behavior", "")
            print(f"  {idx_f}. [{f_cls} | {f_sev}] {f_title}")
            if f_obs:
                print(f"     {f_obs[:300]}")
        print("-------------------------------------------------------")
    
    if result.performance_breakdown:
        pb = result.performance_breakdown
        print(" SUBSYSTEM TIMING BREAKDOWN:")
        print(f"  Total Duration       : {pb.get('total_execution_time_s', 0.0):.2f} s")
        print(f"  LLM Inference Total  : {pb.get('llm_time_s', 0.0):.2f} s")
        print(f"  Browser Actions      : {pb.get('browser_time_s', 0.0):.2f} s")
        print(f"  Response Waiting     : {pb.get('response_wait_s', 0.0):.2f} s")
        print(f"  Prompt Construction  : {pb.get('prompt_construction_s', 0.0):.3f} s")
        print(f"  Parsing Time         : {pb.get('parsing_s', 0.0):.3f} s")
        print(f"  Schema Validation    : {pb.get('validation_s', 0.0):.3f} s")
        print(f"  Evidence I/O         : {pb.get('evidence_io_s', 0.0):.3f} s")
        print("-------------------------------------------------------")

    if getattr(result, "conversation_history", None):
        print("\n=======================================================")
        print("              FULL CONVERSATION TRANSCRIPT")
        print("=======================================================")
        for turn in result.conversation_history:
            print(f" [{turn.actor}] ({turn.timestamp}):\n  {turn.message}\n")
        print("-------------------------------------------------------")

    if run_ctx and run_ctx.call_records:
        print("\n=======================================================")
        print("         PER-STEP PROVIDER / LATENCY BREAKDOWN")
        print("=======================================================")
        for idx, rec in enumerate(run_ctx.call_records, start=1):
            print(f" Step {idx:02d} | Provider: {rec.provider} | Model: {rec.model} | Task: {rec.task} | Latency: {rec.latency_ms:.1f}ms | Success: {rec.success}")
        print(f" Total Gemini Requests: {run_ctx.gemini_request_count}")
        print("-------------------------------------------------------")

    if result.evidence_notes:
        print(" EVIDENCE NOTES:")
        for note in result.evidence_notes:
            print(f"   {note}")
    print("=======================================================\n")

    return 0 if result.stop_condition == StopCondition.PASS else 1


def main():
    """
    Smart entry point: routes to autonomous agent or legacy runner based on --agent flag.
    Usage:
      python -m backend.app.interfaces.cli              -> legacy runner
      python -m backend.app.interfaces.cli --agent autonomous -> AutonomousQAAgent
    """
    if "--agent" in sys.argv and "autonomous" in sys.argv:
        sys.argv = [a for a in sys.argv if a not in ("--agent", "autonomous")]
        sys.exit(run_autonomous_cli())
    else:
        sys.exit(run_cli())


if __name__ == "__main__":
    main()

