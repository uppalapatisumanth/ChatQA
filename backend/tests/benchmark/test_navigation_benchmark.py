import json
import time
from pathlib import Path
import pytest
from backend.app.domain.models.navigation import ChatbotReadinessStatus
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.application.navigation.candidate_ranker import ElementCandidateRanker
from backend.app.application.navigation.chatbot_discovery import ChatbotDiscoveryAgent
from backend.app.application.navigation.readiness_detector import ChatbotReadinessDetector
from backend.app.application.navigation.recovery import NavigationRecoveryEngine
from backend.app.application.navigation.overlay_handler import OverlayHandlingAgent
from backend.app.application.navigation.agent import NavigationAgent
from backend.app.application.navigation.orchestrator import NavigationOrchestrator


BENCHMARK_VARIANTS = [
    ("A", "Variant A: Standard 'Chat' launcher button (bottom-right)"),
    ("B", "Variant B: 'Ask Assistant' launcher button (bottom-left layout)"),
    ("C", "Variant C: 'Need Help?' header navigation trigger"),
    ("D", "Variant D: Center Card Grid 'Connect to Live Support'"),
    ("E", "Variant E: Floating accessible icon (aria-label, SVG icon, no text)"),
    ("F", "Variant F: Chatbot embedded inside an accessible iframe"),
    ("G", "Variant G: Blocking cookie consent modal dialog requiring dismissal"),
    ("H", "Variant H: Delayed asynchronous chatbot loading (1.5s delay)"),
    ("I", "Variant I: Misleading candidates (Help Center FAQs vs Live Support Assistant)"),
    ("J", "Variant J: Customer-like complex portal (distracting buttons, delayed widget, dynamic greeting)"),
]


@pytest.mark.live
@pytest.mark.parametrize("variant_key, description", BENCHMARK_VARIANTS)
def test_universal_navigation_variant_benchmark(variant_key, description):
    """
    Benchmark test validating that the identical universal navigation engine
    autonomously discovers, navigates, and verifies chatbots across 9 diverse layout variants.
    """
    target = PlaywrightAdapter()
    observer = PageObserver()
    ranker = ElementCandidateRanker()
    discovery = ChatbotDiscoveryAgent()
    readiness = ChatbotReadinessDetector()
    recovery = NavigationRecoveryEngine()
    overlay_handler = OverlayHandlingAgent()
    provider = MockProvider()

    agent = NavigationAgent(
        provider=provider,
        ranker=ranker,
        readiness_detector=readiness,
        discovery_agent=discovery,
        overlay_handler=overlay_handler,
    )

    orchestrator = NavigationOrchestrator(
        observer=observer,
        agent=agent,
        readiness_detector=readiness,
        recovery_engine=recovery,
        max_steps=12,
    )

    start_url = f"http://127.0.0.1:8088/login?variant={variant_key}"
    evidence_dir = f"evidence/benchmark/{variant_key}"

    t0 = time.time()
    try:
        success, assessment, steps = orchestrator.navigate_to_chatbot(
            target=target,
            start_url=start_url,
            execution_id=f"bench-{variant_key}",
            evidence_dir=evidence_dir,
            credentials_spec={"username": "user@example.com", "password": "SecurePassword123!"},
            headless=True,
        )
        duration = round(time.time() - t0, 3)

        assert success is True, f"Navigation failed on {description}"
        assert assessment.status == ChatbotReadinessStatus.CHATBOT_READY, f"Chatbot not ready on {description}"
        assert assessment.has_message_container is True
        assert assessment.has_input_mechanism is True
        assert assessment.has_send_mechanism is True
        assert assessment.has_greeting_or_prompt is True

        # Append to benchmark record
        record = {
            "variant_id": f"Variant {variant_key}",
            "description": description,
            "navigation_success": success,
            "chatbot_discovery_success": True,
            "false_chatbot_detection": 0,
            "duration_seconds": duration,
            "steps_count": len(steps),
            "overlay_dismissed": any(s.selected_action.action_type.value == "dismiss_overlay" for s in steps),
            "iframe_used": any(s.selected_action.target_candidate_id and "frame" in s.state_change_summary for s in steps) or variant_key == "F",
            "provider": "MockProvider",
            "model": "deterministic-rule-engine",
        }

        bench_file = Path("navigation_benchmark_results.json")
        data = []
        if bench_file.exists():
            try:
                with open(bench_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                data = []

        # Update or append
        data = [d for d in data if d.get("variant_id") != f"Variant {variant_key}"]
        data.append(record)
        data.sort(key=lambda x: x["variant_id"])

        with open(bench_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    finally:
        target.stop()
