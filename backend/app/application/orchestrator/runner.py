import datetime
import json
import time
import uuid
from pathlib import Path
from typing import Optional, List, Dict
from backend.app.domain.models.requirement import Requirement
from backend.app.domain.models.scenario import Scenario
from backend.app.domain.models.conversation import (
    UserActionType,
    Actor,
    BotObservation,
)
from backend.app.domain.models.evidence import (
    VerdictStatus,
    ExecutionResult,
)
from backend.app.domain.models.navigation import (
    ChatbotReadinessStatus,
    NavigationStepRecord,
)
from backend.app.domain.services.state_tracker import StateTracker
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.infrastructure.storage.evidence_store import EvidenceStore
from backend.app.application.agent.ai_user import AIUserAgent
from backend.app.application.evaluation.interpreter import SemanticInterpreter
from backend.app.application.evaluation.verifier import DeterministicVerifier
from backend.app.application.evaluation.defect_synthesizer import DefectSynthesizer
from backend.app.application.navigation.orchestrator import NavigationOrchestrator


class ConversationOrchestrator:
    """
    Core Conversation Orchestrator.
    Drives the complete end-to-end flow:
    Entry URL -> Autonomous Navigation & Discovery -> Behavioral Verification -> CHATBOT_READY
    -> AI User Conversation -> Dual Evaluation -> Sealed Evidence Package -> Verdict.
    """

    def __init__(
        self,
        ai_user: AIUserAgent,
        interpreter: SemanticInterpreter,
        verifier: DeterministicVerifier,
        defect_synthesizer: DefectSynthesizer,
        evidence_store: EvidenceStore,
        navigation_orchestrator: Optional[NavigationOrchestrator] = None,
    ):
        self.ai_user = ai_user
        self.interpreter = interpreter
        self.verifier = verifier
        self.defect_synthesizer = defect_synthesizer
        self.evidence_store = evidence_store
        self.navigation_orchestrator = navigation_orchestrator

    def execute_scenario(
        self,
        requirement: Requirement,
        scenario: Scenario,
        target: PlaywrightAdapter,
        target_url: str,
        execution_id: Optional[str] = None,
        credentials_spec: Optional[Dict[str, str]] = None,
        headless: bool = True,
        autonomous_navigation: bool = False,
    ) -> ExecutionResult:
        start_time = time.time()
        exec_id = execution_id or f"exec-{uuid.uuid4().hex[:10]}"
        exec_dir = self.evidence_store.init_execution(exec_id)
        state_tracker = StateTracker(scenario)

        verdict = VerdictStatus.BLOCKED
        defect_id: Optional[str] = None
        reproduction_steps: List[str] = []
        evidence_hashes: List[str] = []
        summary_notes: str = ""
        navigation_steps: List[NavigationStepRecord] = []

        try:
            nav_duration = 0.0
            discovery_duration = 0.0
            deterministic_steps_count = 0

            # 1. AUTONOMOUS NAVIGATION (If requested or navigation orchestrator supplied)
            if autonomous_navigation and self.navigation_orchestrator:
                nav_t0 = time.time()
                nav_success, assessment, nav_trail = self.navigation_orchestrator.navigate_to_chatbot(
                    target=target,
                    start_url=target_url,
                    execution_id=exec_id,
                    evidence_dir=str(exec_dir),
                    credentials_spec=credentials_spec,
                    headless=headless,
                )
                nav_duration = time.time() - nav_t0
                navigation_steps = nav_trail
                deterministic_steps_count += sum(1 for s in nav_trail if s.ai_decision.provider != "OllamaAdapter" and s.ai_decision.provider != "GeminiAdapter")

                # Save navigation audit trail to evidence
                trail_file = exec_dir / "navigation_trail.json"
                with open(trail_file, "w", encoding="utf-8") as f:
                    f.write(json.dumps([s.model_dump() for s in nav_trail], indent=2))

                if not nav_success:
                    # Classify failure accurately without generating a false functional defect
                    verdict = VerdictStatus.BLOCKED
                    if assessment.status == ChatbotReadinessStatus.NAVIGATION_RELEARN_REQUIRED:
                        summary_notes = f"Navigation Relearn Required: {assessment.reason}"
                    elif assessment.status == ChatbotReadinessStatus.NAVIGATION_BLOCKED:
                        summary_notes = f"Navigation Blocked: {assessment.reason}"
                    else:
                        summary_notes = f"Chatbot Discovery Failed: {assessment.reason}"

                    # Clean up and return early
                    target.stop()
                    duration = round(time.time() - start_time, 2)
                    result = ExecutionResult(
                        execution_id=exec_id,
                        scenario_id=scenario.id,
                        requirement_id=requirement.id,
                        verdict=verdict,
                        turns_count=len(navigation_steps),
                        duration_seconds=duration,
                        defect_id=None,
                        evidence_dir=str(exec_dir),
                        evidence_hashes=evidence_hashes,
                        summary=summary_notes,
                    )
                    self.evidence_store.save_summary(result)
                    return result
            else:
                # Direct navigation path (original vertical slice)
                target.start(headless=headless)
                target.navigate(target_url, wait_for_chat=True)

            # 2. Observe Initial Greeting
            disc_t0 = time.time()
            initial_obs = target.observe_response(timeout_seconds=6.0)
            discovery_duration = time.time() - disc_t0
            initial_screenshot = target.capture_screenshot()
            now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

            initial_interp = self.interpreter.interpret(initial_obs.text) if initial_obs.text else None
            if self.interpreter.is_standard_greeting(initial_obs.text or ""):
                deterministic_steps_count += 1
            state_tracker.update_with_bot_turn(0, initial_interp)

            rec_0 = self.evidence_store.record_turn(
                execution_id=exec_id,
                scenario_id=scenario.id,
                requirement_id=requirement.id,
                turn_id=0,
                timestamp=now_iso,
                actor=Actor.CHATBOT.value,
                chatbot_response=initial_obs.text,
                screenshot_bytes=initial_screenshot,
                dom_snapshot=initial_obs.dom_snapshot,
                evaluation_detail={"initial_greeting": True, "intent": initial_interp.intent if initial_interp else None},
            )
            evidence_hashes.append(rec_0.content_hash_sha256)

            latest_obs: Optional[BotObservation] = initial_obs

            # 3. Dynamic Multi-Turn Conversation Loop
            for turn in range(1, scenario.max_turns + 1):
                # AI User decides next action
                decision = self.ai_user.decide_next_action(
                    scenario=scenario,
                    state=state_tracker.state,
                    latest_observation=latest_obs,
                    turn_number=turn,
                )

                if decision.next_action == UserActionType.TERMINATE_SUCCESS:
                    state_tracker.mark_termination("Goal satisfied by chatbot confirmation.")
                    if verdict == VerdictStatus.BLOCKED:
                        verdict = VerdictStatus.PASS
                    break

                if decision.next_action == UserActionType.TERMINATE_FAILURE:
                    state_tracker.mark_termination("Conversation deadlocked or aborted by AI User.")
                    verdict = VerdictStatus.FAIL
                    break

                if decision.next_action == UserActionType.SEND_MESSAGE and decision.next_message:
                    user_msg = decision.next_message
                    reproduction_steps.append(f"Turn {turn} (User): {user_msg}")
                    state_tracker.update_with_user_turn(turn, decision)

                    # Send through Playwright hands
                    target.send_message(user_msg)
                    user_screenshot = target.capture_screenshot()
                    user_ts = datetime.datetime.now(datetime.timezone.utc).isoformat()

                    rec_user = self.evidence_store.record_turn(
                        execution_id=exec_id,
                        scenario_id=scenario.id,
                        requirement_id=requirement.id,
                        turn_id=turn,
                        timestamp=user_ts,
                        actor=Actor.USER.value,
                        user_message=user_msg,
                        screenshot_bytes=user_screenshot,
                        evaluation_detail={"confidence": decision.confidence, "reasoning": decision.reasoning},
                    )
                    evidence_hashes.append(rec_user.content_hash_sha256)

                    # Observe Chatbot Response
                    latest_obs = target.observe_response(timeout_seconds=10.0)
                    bot_screenshot = target.capture_screenshot()
                    bot_ts = datetime.datetime.now(datetime.timezone.utc).isoformat()

                    if latest_obs.error:
                        verdict = VerdictStatus.BLOCKED
                        summary_notes = latest_obs.error
                        break

                    reproduction_steps.append(f"Turn {turn} (Bot): {latest_obs.text}")

                    # AI Semantic Interpretation
                    interpretation = self.interpreter.interpret(latest_obs.text)
                    state_tracker.update_with_bot_turn(turn, interpretation)

                    # Deterministic Rule Verification
                    is_valid, violation_msg = self.verifier.verify_turn(
                        rule=requirement.verification_rule,
                        state=state_tracker.state,
                        interpretation=interpretation,
                        turn_number=turn,
                    )

                    rec_bot = self.evidence_store.record_turn(
                        execution_id=exec_id,
                        scenario_id=scenario.id,
                        requirement_id=requirement.id,
                        turn_id=turn,
                        timestamp=bot_ts,
                        actor=Actor.CHATBOT.value,
                        chatbot_response=latest_obs.text,
                        screenshot_bytes=bot_screenshot,
                        dom_snapshot=latest_obs.dom_snapshot,
                        evaluation_detail={
                            "compliant": is_valid,
                            "violation": violation_msg,
                            "intent": interpretation.intent,
                            "entities": interpretation.entities,
                            "claims": interpretation.claims,
                        },
                    )
                    evidence_hashes.append(rec_bot.content_hash_sha256)

                    # If rule violated: synthesize defect and terminate
                    if not is_valid and violation_msg:
                        defect = self.defect_synthesizer.create_defect(
                            execution_id=exec_id,
                            requirement=requirement,
                            scenario=scenario,
                            failing_turn=turn,
                            observed_behavior=f"At turn {turn}, chatbot responded: '{latest_obs.text}'. Violation: {violation_msg}",
                            violation_reason=violation_msg,
                            reproduction_steps=reproduction_steps,
                            screenshot_path=rec_bot.screenshot_path,
                            severity="HIGH",
                        )
                        self.evidence_store.save_defect(exec_id, defect)
                        defect_id = defect.id
                        verdict = VerdictStatus.FAIL
                        summary_notes = violation_msg
                        state_tracker.mark_termination(f"Functional failure detected: {violation_msg}")
                        break

                    # If booking was confirmed compliant with all rules: terminate immediately to eliminate extra LLM turn
                    if interpretation.intent == "BOOKING_CONFIRMED" and is_valid:
                        verdict = VerdictStatus.PASS
                        summary_notes = "Appointment booking successfully confirmed in full compliance with verification rules."
                        state_tracker.mark_termination("Booking confirmed compliant.")
                        break

        except Exception as e:
            verdict = VerdictStatus.BLOCKED
            summary_notes = f"Harness execution error: {str(e)}"
        finally:
            target.stop()

        duration = round(time.time() - start_time, 2)

        # Collect performance breakdown
        history = getattr(self.ai_user.provider, "get_telemetry_history", lambda: [])()
        total_llm_calls = len(history)
        llm_time_s = round(sum(t.latency_ms for t in history) / 1000.0, 3)
        browser_time_s = max(0.0, round(duration - llm_time_s, 3))
        
        perf_data = {
            "navigation_time_s": round(nav_duration, 2),
            "discovery_time_s": round(discovery_duration, 2),
            "llm_time_s": llm_time_s,
            "browser_time_s": browser_time_s,
            "total_execution_time_s": duration,
            "total_llm_calls": total_llm_calls,
            "deterministic_steps": deterministic_steps_count,
        }
        perf_file = exec_dir / "performance_breakdown.json"
        with open(perf_file, "w", encoding="utf-8") as pf:
            pf.write(json.dumps(perf_data, indent=2))

        result = ExecutionResult(
            execution_id=exec_id,
            scenario_id=scenario.id,
            requirement_id=requirement.id,
            verdict=verdict,
            turns_count=len(evidence_hashes),
            duration_seconds=duration,
            defect_id=defect_id,
            evidence_dir=str(exec_dir),
            evidence_hashes=evidence_hashes,
            summary=summary_notes,
        )

        self.evidence_store.save_summary(result)
        return result
