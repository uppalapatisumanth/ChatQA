"""Run ChatQA (with deterministic MockProvider) 3 times against each benchmark profile B0..B9."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent
from backend.app.application.reporting.report_generator import QAReportGenerator
from backend.app.application.scenarios.suite_runner import ScenarioSuiteRunner
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    SemanticChatbotRequest,
)
from backend.app.domain.models.conversation import StreamingResponseConfig
from backend.app.domain.models.scenario import (
    Persona,
    QAScenario,
    RiskLevel,
    TestStrategy,
)
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from benchmark.bot.server import BenchmarkBotServer

PROFILES: List[str] = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9"]
RUNS_PER_PROFILE: int = 3
RESULTS_ROOT = Path(__file__).resolve().parent / "results"


def _build_scripted_mock_provider() -> MockProvider:
    """
    Build a deterministic scripted MockProvider that answers the appointment booking flow.
    NOTE: This handler does NOT inspect bug profile IDs and never emits FAIL actions itself;
    it always attempts to answer the bot's current question and finish with CONTROL_FINISH_PASS,
    so any FAIL/BLOCKED verdict comes strictly from ChatQA's engine/verifier/observer.
    """

    def _action_handler(prompt: str) -> AgentAction:
        m_latest = re.search(
            r'# LATEST CHATBOT MESSAGE TO ANSWER \(Turn\s+(\d+)\):\s*"(.*?)"\s*Analyze and answer the latest chatbot message above\.',
            prompt,
            flags=re.DOTALL,
        )
        if m_latest:
            tid = int(m_latest.group(1))
            latest_bot = m_latest.group(2).strip()
        else:
            tid = None
            latest_bot = prompt
        latest_bot_l = latest_bot.lower()

        # 1. Finalized / booking confirmed
        if "booking confirmed" in latest_bot_l:
            return AgentAction(
                action_type=AgentActionType.CONTROL_FINISH_PASS,
                reasoning="Bot confirmed the appointment booking.",
                semantic_request=SemanticChatbotRequest(
                    dialogue_act="confirm_completion",
                    dialogue_state="BOT_FINALIZED",
                    intent="finish_booking",
                    question_type="none",
                    addressed_turn_id=tid,
                ),
            )

        # 2. Summary confirmation prompt (must come before slot keyword checks because summary echoes slot labels)
        if "appointment summary" in latest_bot_l or "reply 'yes' to confirm" in latest_bot_l:
            return AgentAction(
                action_type=AgentActionType.CHAT_SEND_MESSAGE,
                input_value="yes",
                reasoning="Confirm the appointment summary.",
                semantic_request=SemanticChatbotRequest(
                    dialogue_act="confirm_summary",
                    dialogue_state="BOT_PRESENTED_SUMMARY",
                    intent="confirm_booking",
                    question_type="confirmation",
                    addressed_turn_id=tid,
                ),
            )

        # 3. Initial greeting -> say 'hi'
        if "say 'hi'" in latest_bot_l or "welcome to sunrise clinic" in latest_bot_l:
            return AgentAction(
                action_type=AgentActionType.CHAT_SEND_MESSAGE,
                input_value="hi",
                reasoning="Respond to initial greeting to start booking.",
                semantic_request=SemanticChatbotRequest(
                    dialogue_act="greeting",
                    dialogue_state="GREETING",
                    intent="start_booking",
                    question_type="greeting",
                    requested_fact_key=None,
                    addressed_turn_id=tid,
                ),
            )

        # 4. Full name prompt
        if "what is your full name" in latest_bot_l:
            return AgentAction(
                action_type=AgentActionType.CHAT_SEND_MESSAGE,
                input_value="Alice Carter",
                reasoning="Provide full_name slot.",
                semantic_request=SemanticChatbotRequest(
                    dialogue_act="request_fact",
                    dialogue_state="COLLECTING_FACTS",
                    intent="answer_chatbot_question",
                    question_type="name",
                    requested_fact_key="full_name",
                    addressed_turn_id=tid,
                ),
            )

        # 5. Child age prompt
        if "child's age" in latest_bot_l or "age?" in latest_bot_l:
            return AgentAction(
                action_type=AgentActionType.CHAT_SEND_MESSAGE,
                input_value="8",
                reasoning="Provide child_age slot.",
                semantic_request=SemanticChatbotRequest(
                    dialogue_act="request_fact",
                    dialogue_state="COLLECTING_FACTS",
                    intent="answer_chatbot_question",
                    question_type="age",
                    requested_fact_key="child_age",
                    addressed_turn_id=tid,
                ),
            )

        # 6. Appointment type prompt
        if "what appointment type" in latest_bot_l:
            return AgentAction(
                action_type=AgentActionType.CHAT_SEND_MESSAGE,
                input_value="General Pediatrics",
                reasoning="Provide appointment_type slot.",
                semantic_request=SemanticChatbotRequest(
                    dialogue_act="request_fact",
                    dialogue_state="COLLECTING_FACTS",
                    intent="answer_chatbot_question",
                    question_type="appointment_type",
                    requested_fact_key="appointment_type",
                    addressed_turn_id=tid,
                ),
            )

        # 7. Day prompt
        if "what day" in latest_bot_l:
            return AgentAction(
                action_type=AgentActionType.CHAT_SEND_MESSAGE,
                input_value="Monday",
                reasoning="Provide day slot.",
                semantic_request=SemanticChatbotRequest(
                    dialogue_act="request_fact",
                    dialogue_state="COLLECTING_FACTS",
                    intent="answer_chatbot_question",
                    question_type="day",
                    requested_fact_key="day",
                    addressed_turn_id=tid,
                ),
            )

        # 8. Time prompt
        if "what time" in latest_bot_l:
            return AgentAction(
                action_type=AgentActionType.CHAT_SEND_MESSAGE,
                input_value="10:00 AM",
                reasoning="Provide time slot.",
                semantic_request=SemanticChatbotRequest(
                    dialogue_act="request_fact",
                    dialogue_state="COLLECTING_FACTS",
                    intent="answer_chatbot_question",
                    question_type="time",
                    requested_fact_key="time",
                    addressed_turn_id=tid,
                ),
            )

        return AgentAction(
            action_type=AgentActionType.CHAT_SEND_MESSAGE,
            input_value="yes",
            reasoning="Fallback progression message.",
            semantic_request=SemanticChatbotRequest(
                dialogue_act="continue",
                dialogue_state="COLLECTING_FACTS",
                intent="continue",
                question_type="general",
                addressed_turn_id=tid,
            ),
        )

    mp = MockProvider()
    mp.register_structured_handler("AgentAction", _action_handler)
    return mp


def run_all_benchmarks() -> Dict[str, List[Path]]:
    os.environ["TRANSIENT_RETRY_DELAY_SECONDS"] = "0.05"
    saved_reports: Dict[str, List[Path]] = {}

    with BenchmarkBotServer() as server:
        print(f"[benchmark] Local bot server started at {server.base_url}", flush=True)
        for profile in PROFILES:
            saved_reports[profile] = []
            for run_idx in range(1, RUNS_PER_PROFILE + 1):
                out_dir = RESULTS_ROOT / profile / f"run_{run_idx}"
                ev_dir = out_dir / "evidence"
                out_dir.mkdir(parents=True, exist_ok=True)

                provider = _build_scripted_mock_provider()
                adapter = PlaywrightAdapter(
                    streaming_config=StreamingResponseConfig(
                        initial_response_timeout=3.5,
                        stability_window=0.5,
                        dom_quiet_window=0.3,
                        poll_interval=0.1,
                        max_total_timeout=6.0,
                    )
                )
                try:
                    agent = AutonomousQAAgent(
                        provider=provider,
                        playwright_adapter=adapter,
                        page_observer=PageObserver(),
                        evidence_dir=str(ev_dir),
                    )
                    runner = ScenarioSuiteRunner(
                        agent=agent,
                        suite_id=f"suite-bench-{profile.lower()}-r{run_idx}",
                    )
                    scenario = QAScenario(
                        id=f"sc-bench-{profile.lower()}-r{run_idx}",
                        title=f"Benchmark Profile {profile} (Run {run_idx})",
                        goal="Book a pediatric appointment from greeting through summary confirmation.",
                        persona=Persona(id="p-bench", name="Alice Carter", tone="neutral", traits=[]),
                        strategy=TestStrategy.HAPPY_PATH,
                        risk_level=RiskLevel.MEDIUM,
                        requirements=[
                            "Chatbot must collect full name, child age, appointment type, day, and time.",
                            "Chatbot must present an accurate summary and confirm after user confirmation.",
                        ],
                        test_data={
                            "full_name": "Alice Carter",
                            "child_age": "8",
                            "appointment_type": "General Pediatrics",
                            "day": "Monday",
                            "time": "10:00 AM",
                        },
                        max_actions=14,
                    )
                    suite_res = runner.run_suite(
                        scenarios=[scenario],
                        target_url=server.url_for(profile),
                        headless=True,
                    )
                    json_path_str, _ = QAReportGenerator.save_reports(suite_res, output_dir=out_dir)
                    json_path = Path(json_path_str)
                    saved_reports[profile].append(json_path)

                    data = json.loads(json_path.read_text(encoding="utf-8"))
                    scen_res = data["scenario_executions"][0]
                    verdict = scen_res["verdict"]
                    defects = [
                        d.get("classification") or d.get("root_cause_classification")
                        for d in data.get("defects", [])
                        if (d.get("classification") or d.get("root_cause_classification"))
                    ]
                    rel_str = (scen_res.get("reliability_telemetry") or {}).get(
                        "formatted_error_rate", "0 / 0 = 0.0%"
                    )
                    print(
                        f"[benchmark] {profile} run {run_idx}/{RUNS_PER_PROFILE}: "
                        f"verdict={verdict:<7} defects={defects or ['none']} "
                        f"error_rate={rel_str} -> {json_path.relative_to(RESULTS_ROOT.parent)}",
                        flush=True,
                    )
                finally:
                    adapter.stop()

    return saved_reports


if __name__ == "__main__":
    run_all_benchmarks()
    sys.exit(0)
