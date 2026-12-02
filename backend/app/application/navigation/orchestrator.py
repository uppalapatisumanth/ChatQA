import os
import re
import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple, Union
from backend.app.domain.models.navigation import (
    PageState,
    NavigationAction,
    NavigationActionType,
    AIDecisionRecord,
    ChatbotReadinessStatus,
    ChatbotReadinessAssessment,
    NavigationStepRecord,
    ScreenClassification,
    ChatReadinessState,
    NavigationReadinessDecision,
)
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.application.navigation.agent import NavigationAgent
from backend.app.application.navigation.readiness_detector import (
    LLMReadinessDetector,
    ChatbotReadinessDetector,
    validate_navigation_decision,
)
from backend.app.application.navigation.recovery import NavigationRecoveryEngine
from backend.app.infrastructure.storage.hasher import compute_sha256


class NavigationOrchestrator:
    """
    Autonomous Navigation Orchestrator.
    Drives the human-like navigation loop:
    Observe -> Understand -> Decide -> Execute -> Observe Again -> Adapt -> Ready.
    """

    def __init__(
        self,
        observer: PageObserver,
        agent: NavigationAgent,
        readiness_detector: Optional[Union[LLMReadinessDetector, ChatbotReadinessDetector]] = None,
        recovery_engine: Optional[NavigationRecoveryEngine] = None,
        max_steps: int = 10,
    ):
        self.observer = observer
        self.agent = agent
        self.readiness_detector = readiness_detector or getattr(agent, "readiness_detector", None) or LLMReadinessDetector(provider=agent.provider)
        self.recovery_engine = recovery_engine or NavigationRecoveryEngine()
        self.max_steps = max_steps

    def resolve_credentials(self, credentials_spec: Optional[Dict[str, str]]) -> Dict[str, str]:
        """
        Securely resolves credential references like ${VAR_NAME} from environment variables.
        Credentials are never logged or stored in plain text.
        """
        if not credentials_spec:
            return {}

        resolved = {}
        for key, val in credentials_spec.items():
            if isinstance(val, str) and val.startswith("${") and val.endswith("}"):
                env_var = val[2:-1]
                resolved[key] = os.environ.get(env_var, f"dummy_{key}_val")
            else:
                resolved[key] = val
        return resolved

    def navigate_to_chatbot(
        self,
        target: PlaywrightAdapter,
        start_url: str,
        execution_id: str,
        evidence_dir: str,
        credentials_spec: Optional[Dict[str, str]] = None,
        headless: bool = True,
    ) -> Tuple[bool, ChatbotReadinessAssessment, List[NavigationStepRecord]]:
        """
        Autonomously discovers and navigates to the customer's chatbot.
        """
        resolved_creds = self.resolve_credentials(credentials_spec)
        steps_trail: List[NavigationStepRecord] = []
        screenshots_dir = Path(evidence_dir) / "navigation_screenshots"
        screenshots_dir.mkdir(parents=True, exist_ok=True)

        # 1. Start browser & navigate to initial customer URL
        target.start(headless=headless)
        target.navigate(start_url, wait_for_chat=False)

        previous_url = start_url

        for step in range(1, self.max_steps + 1):
            ts = datetime.datetime.now(datetime.timezone.utc).isoformat()

            # A. OBSERVE: Extract structured PageState
            page_state = self.observer.observe(target.page)

            # B. CHECK READINESS: Is the chatbot already accessible & verified?
            if isinstance(self.readiness_detector, LLMReadinessDetector):
                nav_decision = self.readiness_detector.assess_readiness(page_state)
                is_valid, _ = validate_navigation_decision(nav_decision, page_state)
                assessment = nav_decision.to_legacy_assessment()
                is_ready = is_valid and (
                    nav_decision.screen_classification == ScreenClassification.CHAT_ACTIVE
                    or nav_decision.chat_readiness == ChatReadinessState.READY
                )
                readiness_provider = self.agent.provider.__class__.__name__
                readiness_model = getattr(self.agent.provider, "model", "llm-readiness")
                summary_msg = f"CHATBOT_READY: {nav_decision.reasoning}"
            else:
                assessment = self.readiness_detector.assess_readiness(page_state)
                is_ready = (assessment.status == ChatbotReadinessStatus.CHATBOT_READY)
                readiness_provider = "ChatbotReadinessDetector"
                readiness_model = "deterministic-4-pillars"
                summary_msg = "CHATBOT_READY: all 4 pillars verified."

            if is_ready:
                # Capture screenshot
                screenshot_bytes = target.capture_screenshot()
                shot_path = str((screenshots_dir / f"step_{step:02d}_ready.png").as_posix())
                with open(shot_path, "wb") as f:
                    f.write(screenshot_bytes)

                # Dynamically configure target selectors from discovered candidates, including iframes
                input_cand = next((c for c in page_state.interactive_elements if c.id == assessment.input_candidate_id), None)
                frame_url = input_cand.frame_url if input_cand and input_cand.is_in_frame else None
                frame_name = input_cand.frame_name if input_cand and input_cand.is_in_frame else None

                input_sel = f"[data-chatqa-id='{assessment.input_candidate_id}']" if assessment.input_candidate_id else "textarea, [role='textbox'], input[type='text']"
                send_sel = f"[data-chatqa-id='{assessment.send_candidate_id}']" if assessment.send_candidate_id else "button[type='submit'], [role='button']"
                target.set_chat_selectors(
                    input_selector=input_sel,
                    send_btn_selector=send_sel,
                    frame_url=frame_url,
                    frame_name=frame_name,
                )

                finish_decision = AIDecisionRecord(
                    provider=readiness_provider,
                    model=readiness_model,
                    is_mock=isinstance(self.agent.provider, MockProvider),
                    task="CHATBOT_READINESS",
                    request_timestamp=ts,
                    latency_seconds=0.001,
                    decision_summary=summary_msg,
                    confidence=1.0,
                )

                step_record = NavigationStepRecord(
                    step_id=step,
                    timestamp=ts,
                    page_url=page_state.url,
                    page_title=page_state.title,
                    observed_screen_type=page_state.inferred_screen_type,
                    candidate_count=len(page_state.interactive_elements),
                    candidate_summary=[
                        {"id": c.id, "text": c.text or c.accessible_name, "role": c.role}
                        for c in page_state.interactive_elements[:8]
                    ],
                    selected_action=NavigationAction(action_type=NavigationActionType.FINISH, reason="Chatbot ready"),
                    ai_decision=finish_decision,
                    execution_success=True,
                    screenshot_path=shot_path,
                    state_change_summary="Chatbot interface confirmed active and conversational.",
                )
                steps_trail.append(step_record)
                return True, assessment, steps_trail

            # C. DECIDE: Agent reasons over PageState and selects action
            action, ai_decision = self.agent.decide_next_action(
                page_state=page_state,
                step_number=step,
                credentials=resolved_creds,
            )

            # D. EXECUTE: Playwright performs mechanical action
            success = target.execute_navigation_action(action, page_state)

            # Capture transition screenshot
            screenshot_bytes = target.capture_screenshot()
            shot_path = str((screenshots_dir / f"step_{step:02d}_{action.action_type.value}.png").as_posix())
            with open(shot_path, "wb") as f:
                f.write(screenshot_bytes)

            # E. OBSERVE AGAIN & ADAPT (Recovery if action failed)
            state_change_msg = f"Executed {action.action_type.value}"
            if not success:
                # Attempt recovery
                recovered_action, recovery_status, recovery_msg = self.recovery_engine.attempt_recovery(
                    current_state=page_state,
                    failed_action=action,
                    intended_goal="reach_and_open_chatbot",
                )
                if recovered_action:
                    action = recovered_action
                    success = target.execute_navigation_action(action, page_state)
                    state_change_msg = f"Recovered: {recovery_msg}"
                else:
                    step_record = NavigationStepRecord(
                        step_id=step,
                        timestamp=ts,
                        page_url=page_state.url,
                        page_title=page_state.title,
                        observed_screen_type=page_state.inferred_screen_type,
                        candidate_count=len(page_state.interactive_elements),
                        candidate_summary=[
                            {"id": c.id, "text": c.text or c.accessible_name, "role": c.role}
                            for c in page_state.interactive_elements[:8]
                        ],
                        selected_action=action,
                        ai_decision=ai_decision,
                        execution_success=False,
                        screenshot_path=shot_path,
                        state_change_summary=f"Recovery failed: {recovery_msg}",
                    )
                    steps_trail.append(step_record)
                    fail_assessment = ChatbotReadinessAssessment(
                        status=recovery_status,
                        reason=recovery_msg,
                    )
                    return False, fail_assessment, steps_trail

            # Record step in audit trail
            step_record = NavigationStepRecord(
                step_id=step,
                timestamp=ts,
                page_url=page_state.url,
                page_title=page_state.title,
                observed_screen_type=page_state.inferred_screen_type,
                candidate_count=len(page_state.interactive_elements),
                candidate_summary=[
                    {"id": c.id, "text": c.text or c.accessible_name, "role": c.role}
                    for c in page_state.interactive_elements[:8]
                ],
                selected_action=NavigationAction(
                    action_type=action.action_type,
                    target_candidate_id=action.target_candidate_id,
                    input_value="[REDACTED]" if action.action_type == NavigationActionType.TYPE else None,
                    reason=action.reason,
                    confidence=action.confidence,
                ),
                ai_decision=ai_decision,
                execution_success=success,
                screenshot_path=shot_path,
                state_change_summary=state_change_msg,
            )
            steps_trail.append(step_record)

        # Max steps reached without readiness
        final_state = self.observer.observe(target.page)
        if isinstance(self.readiness_detector, LLMReadinessDetector):
            final_decision = self.readiness_detector.assess_readiness(final_state)
            final_assess = final_decision.to_legacy_assessment()
        else:
            final_assess = self.readiness_detector.assess_readiness(final_state)
        return False, final_assess, steps_trail
