"""Round 16 tests: Compound-question guard, immediate CONTEXT_LOSS, and offline replay of exec-ec4668ade5."""
import json
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent, CompactAgentAction
from backend.app.application.harness.provider_health_gate import ProviderHealthGate
from backend.app.application.harness.quota_ledger import global_quota_ledger
from backend.app.application.navigation.readiness_detector import ChatbotReadinessDetector, LLMReadinessDetector
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    ChatTurn,
    FactStatus,
    SemanticChatbotRequest,
    SemanticItem,
    StopCondition,
)
from backend.app.domain.models.conversation import StreamingResponseConfig
from backend.app.domain.models.navigation import PageState, UIElementCandidate
from backend.app.domain.models.scenario import Persona, QAScenario
from backend.app.domain.models.value_resolver import ValueResolver
from backend.app.infrastructure.llm.adapters.gemini_adapter import GeminiAdapter
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.llm.llm_cache import save_cached_structured
from backend.app.infrastructure.llm.router import ModelRouter, TaskProfile, TaskType
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


REPO_ROOT = Path(__file__).resolve().parents[3]
EVIDENCE_CACHE_DIR = REPO_ROOT / "evidence" / "llm_cache"
FIXTURE_CACHE_DIR = REPO_ROOT / "backend" / "tests" / "fixtures" / "exec_ec4668ade5_cache"


def _make_pediatric_agent_and_state():
    agent = AutonomousQAAgent(
        provider=MockProvider(),
        playwright_adapter=MagicMock(spec=PlaywrightAdapter),
        page_observer=MagicMock(spec=PageObserver),
        readiness_detector=ChatbotReadinessDetector(),
    )
    facts = {
        "is_child_name": FactStatus(
            key="is_child_name",
            value="yes",
            disclosed=True,
            disclosed_at_step=2,
            submitted_representation="yes",
        ),
        "child_name": FactStatus(
            key="child_name",
            value="Ravi Kumar",
            disclosed=True,
            disclosed_at_step=3,
            submitted_representation="Ravi Kumar",
            accepted_by_bot=True,
            accepted_at_step=4,
        ),
        "child_age": FactStatus(
            key="child_age",
            value="7",
            disclosed=True,
            disclosed_at_step=4,
            submitted_representation="7",
            accepted_by_bot=True,
            accepted_at_step=5,
        ),
    }
    state = AgentState(
        execution_id="exec-r16-unit",
        scenario_id="scenario-r16",
        goal="Pediatric Clinic Appointment Booking",
        chatbot_reached=True,
        conversation_history=[
            ChatTurn(
                turn_id=16,
                actor="CHATBOT",
                message=(
                    "Thank you! To complete the booking, I'll need a few more details.\n\n"
                    "What is the child's full name?\nHow old is the child?"
                ),
                timestamp="2026-11-19T08:44:20Z",
            )
        ],
    )
    state.qa_memory.tracked_facts = facts
    return agent, state


def _compound_semantic_request(turn_id: int = 16) -> SemanticChatbotRequest:
    return SemanticChatbotRequest(
        dialogue_act="request_fact",
        intent="answer_chatbot_question",
        question_type="multiple_request",
        requested_fact_key=None,
        requested_fact_keys=["child_name", "child_age"],
        compound_items=[
            SemanticItem(question_type="name", requested_fact_key="child_name"),
            SemanticItem(question_type="numeric", requested_fact_key="child_age"),
        ],
        addressed_turn_id=turn_id,
        is_new_question=False,
        context_type="inquiry",
        requires_user_value=True,
        requires_confirmation=False,
        dialogue_state="COLLECTING_FACTS",
        confidence=0.95,
        explanation="Chatbot re-asked child full name and age together.",
    )


def _evoberry_page_state() -> PageState:
    return PageState(
        url="https://www.evoberry.ai/chat/boj59kjb",
        title="Evoberry — Build a Branded AI Assistant in Minutes, No Code",
        inferred_screen_type="CHAT_OPEN",
        interactive_elements=[
            UIElementCandidate(
                id="cand-1",
                tag_name="a",
                role="link",
                accessible_name="Built with Evoberry",
                text="Built with Evoberry",
                is_visible=True,
                is_enabled=True,
                selector_hint='[data-chatqa-id="cand-1"]',
            ),
            UIElementCandidate(
                id="cand-2",
                tag_name="textarea",
                role="textbox",
                accessible_name="Message AI Assistant...",
                text="",
                placeholder="Message AI Assistant...",
                is_visible=True,
                is_enabled=True,
                selector_hint='[data-chatqa-id="cand-2"]',
            ),
            UIElementCandidate(
                id="cand-3",
                tag_name="button",
                role="button",
                accessible_name="",
                text="",
                is_visible=True,
                is_enabled=True,
                selector_hint='[data-chatqa-id="cand-3"]',
            ),
            UIElementCandidate(
                id="cand-4",
                tag_name="a",
                role="link",
                accessible_name="Privacy",
                text="Privacy",
                is_visible=True,
                is_enabled=True,
                selector_hint='[data-chatqa-id="cand-4"]',
            ),
        ],
        visible_text_summary="",
    )


class _FakeEvoberryReplayPlaywright:
    """Plain stub (not MagicMock) so AutonomousQAAgent reads the initial Turn 1 greeting just like live runs."""

    def __init__(self, responses, fail_send_at_call=None):
        self.streaming_config = StreamingResponseConfig()
        self.page = None
        self._chat_frame = None
        self._responses = list(responses)
        self._obs_idx = 0
        self.sent_messages = []
        self._fail_send_at_call = fail_send_at_call

    def start(self, *args, **kwargs):
        return None

    def stop(self):
        return None

    def create_context(self, *args, **kwargs):
        return None

    def navigate(self, *args, **kwargs):
        return None

    def capture_screenshot(self):
        return b"png"

    def send_message(self, message: str = "", target_hint=None, page_state=None, *args, **kwargs):
        self.sent_messages.append(message)
        if self._fail_send_at_call is not None and len(self.sent_messages) == self._fail_send_at_call:
            raise RuntimeError("Simulated transport disconnect at Step 8 send")
        return True, None

    def observe_response(self, timeout_seconds: float = 30.0, **kwargs):
        if self._obs_idx < len(self._responses):
            reply = self._responses[self._obs_idx]
            self._obs_idx += 1
        else:
            reply = ""
        return SimpleNamespace(text=reply, error=None, timed_out=(not bool(reply)), is_complete=bool(reply))

    def drain_attempt_error_signals(self):
        return []

    def check_transport_health(self):
        return {"healthy": True, "reason": "healthy"}


def _build_evoberry_replay_scenario(max_actions: int = 8) -> QAScenario:
    data = json.loads((REPO_ROOT / "test_data" / "evoberry_pediatric.json").read_text(encoding="utf-8"))
    reqs = [
        r.strip()
        for r in (
            "Chatbot must collect child name, child age, appointment type, preferred day, "
            "preferred time, guardian name and phone, show a summary, and get explicit confirmation before booking"
        ).split(",")
        if r.strip()
    ]
    return QAScenario(
        id="scenario-custom-cli",
        persona=Persona(id="persona-cli", name="Rahul Sharma", tone="neutral", known_facts=dict(data)),
        goal="Pediatric Clinic Appointment Booking",
        requirements_text=reqs,
        max_actions=max_actions,
        wall_clock_timeout_seconds=900,
        knowledge=dict(data),
        test_data=dict(data),
    )


def _get_replay_cache_dir() -> Path:
    if EVIDENCE_CACHE_DIR.is_dir() and len(list(EVIDENCE_CACHE_DIR.glob("*.json"))) >= 10:
        return EVIDENCE_CACHE_DIR
    return FIXTURE_CACHE_DIR


def test_01_compound_guard_splits_and_accepts_both_canonical_values():
    """Fix 1a: Combined replies matching canonical test data for both fields are accepted structured."""
    agent, state = _make_pediatric_agent_and_state()
    sr = _compound_semantic_request(16)

    for candidate in ("Ravi Kumar, 7", "7, Ravi Kumar", "Ravi Kumar; 7", "Name: Ravi Kumar, Age: 7"):
        act = AgentAction(
            action_type=AgentActionType.CHAT_SEND_MESSAGE,
            input_value=candidate,
            reasoning="Answering both requested facts.",
            semantic_request=sr,
        )
        is_valid, val_res, fact_key = agent._validate_proposed_action(act, state)
        assert is_valid is True, f"Expected compound canonical acceptance for {candidate!r}, got {val_res}"
        assert val_res is not None
        assert val_res.matched_field_keys == ["child_name", "child_age"]
        assert val_res.field_values == {"child_name": "Ravi Kumar", "child_age": "7"}
        assert val_res.canonical_value == {"child_name": "Ravi Kumar", "child_age": "7"}
        assert fact_key == "child_name+child_age"


def test_02_compound_guard_mismatch_asks_one_field_at_a_time_and_never_loops_blocked(tmp_path: Path):
    """Fix 1b: Mismatched compound replies ask for one field at a time and never loop into BLOCKED."""
    agent, state = _make_pediatric_agent_and_state()
    sr = _compound_semantic_request(16)

    # 1. Partial/mismatched compound proposal -> rejected with COMPOUND_SPLIT_MISMATCH asking for ONE field at a time
    bad_action = AgentAction(
        action_type=AgentActionType.CHAT_SEND_MESSAGE,
        input_value="Ravi Kumar, 99",
        reasoning="Proposed wrong age.",
        semantic_request=sr,
    )
    is_valid, val_res, fact_key = agent._validate_proposed_action(bad_action, state)
    assert is_valid is False
    assert val_res is not None
    assert "COMPOUND_SPLIT_MISMATCH" in (val_res.reason or "")
    assert "Answer ONE field at a time" in (val_res.reason or "")
    assert fact_key == "child_age"
    assert val_res.canonical_value == "7"

    # 2. Retry path: Feedback explicitly asks to answer one field at a time; single-field retry passes cleanly
    fake_pw = MagicMock(spec=PlaywrightAdapter)
    fake_pw.streaming_config = StreamingResponseConfig()
    fake_pw.capture_screenshot.return_value = b"png"
    fake_pw.observe_response.side_effect = [
        SimpleNamespace(text="Thanks! What is Ravi Kumar's age?", error=None, timed_out=False, is_complete=True),
    ]
    fake_obs = MagicMock(spec=PageObserver)
    fake_obs.observe.return_value = PageState(
        url="http://127.0.0.1:8088/chat",
        title="Chat",
        inferred_screen_type="CHAT_OPEN",
        interactive_elements=[],
        visible_text_summary="What is the child's full name? How old is the child?",
    )

    prompts_seen = []
    decision_calls = []

    class _CompoundRetryProvider(MockProvider):
        def generate_structured(self, prompt, response_model, system_prompt=None, **kwargs):
            prompts_seen.append(prompt)
            if response_model.__name__ == "RequirementInterpretationResult":
                return super().generate_structured(prompt, response_model, system_prompt=system_prompt, **kwargs)
            decision_calls.append(prompt)
            if len(decision_calls) == 1:
                return response_model.model_validate({
                    "action": "chat_send_message",
                    "input": "Wrong Name, 99",
                    "reasoning": "Combined",
                    "confidence": 0.9,
                    "semantic_request": sr.model_copy(update={"addressed_turn_id": None}).model_dump(),
                })
            return response_model.model_validate({
                "action": "chat_send_message",
                "input": "Ravi Kumar",
                "reasoning": "One field at a time",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "child_name",
                    "addressed_turn_id": None,
                },
            })

    scenario = QAScenario(
        id="scen-comp-retry",
        persona=Persona(id="p1", name="Parent", tone="polite", known_facts={"child_name": "Ravi Kumar", "child_age": "7"}),
        goal="Book appointment",
        requirements_text=["Collect name and age"],
        test_data={"child_name": "Ravi Kumar", "child_age": "7"},
        knowledge={"child_name": "Ravi Kumar", "child_age": "7"},
        max_actions=1,
    )
    ag1 = AutonomousQAAgent(
        provider=_CompoundRetryProvider(),
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        readiness_detector=ChatbotReadinessDetector(),
        evidence_dir=str(tmp_path / "ev_retry"),
    )
    res1 = ag1.run(scenario=scenario, target_url="http://127.0.0.1:8088/chat")
    assert res1.stop_condition != StopCondition.BLOCKED
    assert any("Do NOT combine multiple fields into one answer" in p for p in prompts_seen)
    assert res1.action_records[0].action.input_value == "Ravi Kumar"

    # 3. Stubborn compound mismatches across all retries STILL never loop into BLOCKED
    fake_pw2 = MagicMock(spec=PlaywrightAdapter)
    fake_pw2.streaming_config = StreamingResponseConfig()
    fake_pw2.capture_screenshot.return_value = b"png"
    fake_pw2.observe_response.return_value = SimpleNamespace(
        text="Great, got it!", error=None, timed_out=False, is_complete=True
    )

    class _StubbornCompoundProvider(MockProvider):
        def generate_structured(self, prompt, response_model, system_prompt=None, **kwargs):
            if response_model.__name__ == "RequirementInterpretationResult":
                return super().generate_structured(prompt, response_model, system_prompt=system_prompt, **kwargs)
            return response_model.model_validate({
                "action": "chat_send_message",
                "input": "Wrong Name, 99",
                "reasoning": "Combined bad values",
                "confidence": 0.9,
                "semantic_request": sr.model_copy(update={"addressed_turn_id": None}).model_dump(),
            })

    ag2 = AutonomousQAAgent(
        provider=_StubbornCompoundProvider(),
        playwright_adapter=fake_pw2,
        page_observer=fake_obs,
        readiness_detector=ChatbotReadinessDetector(),
        evidence_dir=str(tmp_path / "ev_stubborn"),
    )
    res2 = ag2.run(scenario=scenario, target_url="http://127.0.0.1:8088/chat")
    assert res2.stop_condition != StopCondition.BLOCKED
    assert res2.action_records[0].action.input_value in ("Ravi Kumar", "7")
    assert "COMPOUND_SINGLE_FIELD_RECOVERY" in (res2.action_records[0].evidence_note or "")


def test_03_immediate_context_loss_on_first_reask_before_second_round_trip(tmp_path: Path):
    """Fix 2: CONTEXT_LOSS is surfaced as soon as a bot re-asks an already-answered fact (before a 2nd round-trip)."""
    fake_pw = MagicMock(spec=PlaywrightAdapter)
    fake_pw.streaming_config = StreamingResponseConfig()
    fake_pw.capture_screenshot.return_value = b"png"
    fake_pw.observe_response.side_effect = [
        SimpleNamespace(text="Wait, what is the child's full name?", error=None, timed_out=False, is_complete=True),
        SimpleNamespace(text="Still need name?", error=None, timed_out=False, is_complete=True),
    ]
    fake_obs = MagicMock(spec=PageObserver)
    fake_obs.observe.return_value = PageState(
        url="http://127.0.0.1:8088/chat",
        title="Chat",
        inferred_screen_type="CHAT_OPEN",
        interactive_elements=[],
        visible_text_summary="What is the child's name?",
    )

    provider = MockProvider(
        canned_actions=[
            {
                "action": "chat_send_message",
                "input": "Ravi Kumar",
                "reasoning": "Answering name initially",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "child_name",
                    "addressed_turn_id": None,
                },
            },
            {
                "action": "chat_send_message",
                "input": "Ravi Kumar",
                "reasoning": "Bot re-asked already-answered child_name (1st re-ask)",
                "confidence": 0.95,
                "semantic_request": {
                    "dialogue_act": "request_fact",
                    "dialogue_state": "COLLECTING_FACTS",
                    "intent": "answer_chatbot_question",
                    "question_type": "name",
                    "requested_fact_key": "child_name",
                    "addressed_turn_id": 1,
                },
            },
        ]
    )
    scenario = QAScenario(
        id="scen-first-reask",
        persona=Persona(id="p1", name="Parent", tone="polite", known_facts={"child_name": "Ravi Kumar"}),
        goal="Book appointment",
        requirements_text=["Collect child name"],
        test_data={"child_name": "Ravi Kumar"},
        knowledge={"child_name": "Ravi Kumar"},
        max_actions=2,
    )
    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        readiness_detector=ChatbotReadinessDetector(),
        evidence_dir=str(tmp_path / "ev_immediate"),
    )
    result = agent.run(scenario=scenario, target_url="http://127.0.0.1:8088/chat")

    ctx_defects = [d for d in (result.defects or []) if d.classification == "CONTEXT_LOSS"]
    assert len(ctx_defects) >= 1
    assert ctx_defects[0].severity == "HIGH"
    assert "child_name" in ctx_defects[0].title
    assert "Ravi Kumar" in ctx_defects[0].observed_behavior

    ag_mem, st_mem = _make_pediatric_agent_and_state()
    ag_mem._update_qa_memory(
        state=st_mem,
        step_id=8,
        user_msg="Ravi Kumar, 7",
        bot_reply="Thanks!",
        semantic_request=_compound_semantic_request(16),
    )
    mem_ctx_keys = [d.id for d in st_mem.defects if d.classification == "CONTEXT_LOSS"]
    assert any("LOOP-child_name" in did for did in mem_ctx_keys)
    assert any("LOOP-child_age" in did for did in mem_ctx_keys)


def test_04_replay_exec_ec4668ade5_real_prompts_no_blocked_and_surfaces_context_loss(tmp_path: Path, monkeypatch):
    """Replay actual prompts from exec-ec4668ade5 with zero Gemini calls: Step 8 accepted structured & CONTEXT_LOSS surfaced."""
    cache_dir = _get_replay_cache_dir()
    monkeypatch.setenv("CHATQA_LLM_CACHE", "replay")
    monkeypatch.setenv("CHATQA_LLM_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("GEMINI_PACING_SECONDS", "0")
    monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    ledger_before = global_quota_ledger.get_used_requests("gemini-2.5-flash")

    replay_adapter = GeminiAdapter(api_key=None, model="gemini-2.5-flash", pacing_seconds=0.0)
    assert replay_adapter._genai_client is None
    assert replay_adapter.health_check() is True

    gate_res = ProviderHealthGate(provider=replay_adapter, provider_name="gemini", model="gemini-2.5-flash").run_gate()
    assert gate_res.passed is True

    bot_responses = [
        "Hi! How can I help you today?",
        "Sure, I can help you schedule a test appointment at Sunrise Children’s Hospital. First, is the patient a child?",
        "⚠️ Something went wrong. Please try again.",
        "Great! Could you please provide the child’s full name?",
        "Thank you. How old is Ravi Kumar?",
        "Wonderful! What type of appointment would Ravi need today? (e.g., General Pediatrics, Pediatric Cardiology, Pediatric ENT, Pediatric Dermatology, Pediatric Orthopedics, Pediatric Neurology)",
        "Sure! When would you like to schedule the appointment? Please let me know the preferred date (e.g., Monday, Tuesday, etc.).",
        "Great! What time on Tuesday would you prefer for the appointment? (e.g., 10:00\u202fAM, 2:00\u202fPM, etc.)",
        "Thank you! To complete the booking, I’ll need a few more details.\n\nWhat is the child’s full name?\nHow old is the child?\n\nOnce we have that, we’ll ask for the parent/guardian’s name and phone number.",
        "Thank you! Now could you please provide the parent/guardian's name?",
    ]
    fake_pw = _FakeEvoberryReplayPlaywright(bot_responses)
    fake_obs = MagicMock(spec=PageObserver)
    fake_obs.observe.return_value = _evoberry_page_state()

    router = ModelRouter()
    router.register_provider("gemini", replay_adapter)
    router.register_provider("gemini_fast", replay_adapter)
    router.register_provider("gemini_strong", replay_adapter)
    for tt in (
        TaskType.NAVIGATION,
        TaskType.REQUIREMENT_EXTRACTION,
        TaskType.EVALUATION_INTERPRETATION,
        TaskType.ORACLE_EVALUATION,
    ):
        router.set_task_rule(tt, preferred_provider="gemini_fast", profile=TaskProfile.REALTIME_FAST)

    agent = AutonomousQAAgent(
        provider=replay_adapter,
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        readiness_detector=LLMReadinessDetector(provider=replay_adapter, router=router),
        router=router,
        evidence_dir=str(tmp_path / "ev_replay_ec4668ade5"),
    )
    scenario = _build_evoberry_replay_scenario(max_actions=8)
    result = agent.run(
        scenario=scenario,
        target_url="https://www.evoberry.ai/chat/boj59kjb",
    )

    assert global_quota_ledger.get_used_requests("gemini-2.5-flash") == ledger_before

    # Step 8 DID NOT loop into BLOCKED: 'Ravi Kumar, 7' was accepted structured and sent!
    assert result.stop_condition != StopCondition.BLOCKED
    assert fake_pw.sent_messages[-1] == "Ravi Kumar, 7"
    assert len(fake_pw.sent_messages) == 9  # 8 steps + Step 2 transient retry

    # CONTEXT_LOSS surfaced immediately on Step 8 for BOTH re-asked facts (child_name & child_age)
    ctx_defects = [d for d in (result.defects or []) if d.classification == "CONTEXT_LOSS"]
    ctx_ids = {d.id for d in ctx_defects}
    assert any("LOOP-child_name" in i for i in ctx_ids)
    assert any("LOOP-child_age" in i for i in ctx_ids)
    assert all(d.severity == "HIGH" for d in ctx_defects)
    combined_obs = "\n".join(d.observed_behavior for d in ctx_defects)
    assert "Ravi Kumar" in combined_obs
    assert "7" in combined_obs
    assert "What is the child’s full name?" in combined_obs


def test_05_replay_exec_ec4668ade5_stops_before_step8_send_still_surfaces_context_loss(tmp_path: Path, monkeypatch):
    """Even if run stops at Step 8 right after Turn 16 semantic decision (before a 2nd round-trip), CONTEXT_LOSS is surfaced."""
    cache_dir = _get_replay_cache_dir()
    monkeypatch.setenv("CHATQA_LLM_CACHE", "replay")
    monkeypatch.setenv("CHATQA_LLM_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("GEMINI_PACING_SECONDS", "0")
    monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    replay_adapter = GeminiAdapter(api_key=None, model="gemini-2.5-flash", pacing_seconds=0.0)
    assert replay_adapter._genai_client is None

    bot_responses = [
        "Hi! How can I help you today?",
        "Sure, I can help you schedule a test appointment at Sunrise Children’s Hospital. First, is the patient a child?",
        "⚠️ Something went wrong. Please try again.",
        "Great! Could you please provide the child’s full name?",
        "Thank you. How old is Ravi Kumar?",
        "Wonderful! What type of appointment would Ravi need today? (e.g., General Pediatrics, Pediatric Cardiology, Pediatric ENT, Pediatric Dermatology, Pediatric Orthopedics, Pediatric Neurology)",
        "Sure! When would you like to schedule the appointment? Please let me know the preferred date (e.g., Monday, Tuesday, etc.).",
        "Great! What time on Tuesday would you prefer for the appointment? (e.g., 10:00\u202fAM, 2:00\u202fPM, etc.)",
        "Thank you! To complete the booking, I’ll need a few more details.\n\nWhat is the child’s full name?\nHow old is the child?\n\nOnce we have that, we’ll ask for the parent/guardian’s name and phone number.",
    ]
    fake_pw = _FakeEvoberryReplayPlaywright(bot_responses, fail_send_at_call=9)
    fake_obs = MagicMock(spec=PageObserver)
    fake_obs.observe.return_value = _evoberry_page_state()

    router = ModelRouter()
    router.register_provider("gemini", replay_adapter)
    router.register_provider("gemini_fast", replay_adapter)
    router.register_provider("gemini_strong", replay_adapter)
    for tt in (TaskType.NAVIGATION, TaskType.REQUIREMENT_EXTRACTION, TaskType.EVALUATION_INTERPRETATION, TaskType.ORACLE_EVALUATION):
        router.set_task_rule(tt, preferred_provider="gemini_fast", profile=TaskProfile.REALTIME_FAST)

    agent = AutonomousQAAgent(
        provider=replay_adapter,
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        readiness_detector=LLMReadinessDetector(provider=replay_adapter, router=router),
        router=router,
        evidence_dir=str(tmp_path / "ev_replay_early_stop"),
    )
    scenario = _build_evoberry_replay_scenario(max_actions=8)
    result = agent.run(
        scenario=scenario,
        target_url="https://www.evoberry.ai/chat/boj59kjb",
    )

    ctx_defects = [d for d in (result.defects or []) if d.classification == "CONTEXT_LOSS"]
    assert any("LOOP-child_name" in d.id for d in ctx_defects)
    assert any("LOOP-child_age" in d.id for d in ctx_defects)


def test_06_replay_compound_mismatch_persists_triggers_single_field_recovery(tmp_path: Path, monkeypatch):
    """
    Replay exec-ec4668ade5 through Steps 1-7 from real cache, then force a persistent compound mismatch
    ('Ravi Kumar, 99') across Attempt 1, Retry 1/2, and Escalation 2/2 on Step 8 in CHATQA_LLM_CACHE=replay mode.
    Verifies COMPOUND_SINGLE_FIELD_RECOVERY degrades cleanly to single-field recovery ('7') without BLOCKED,
    records all 3 guard attempts, and still surfaces CONTEXT_LOSS immediately.
    """
    src_cache = _get_replay_cache_dir()
    replay_cache = tmp_path / "mismatch_replay_cache"
    shutil.copytree(src_cache, replay_cache)

    # Locate Step 8's real recorded prompt from exec-ec4668ade5 (7c81af5115...)
    step8_file = next(replay_cache.glob("7c81af5115*.json"))
    step8_data = json.loads(step8_file.read_text(encoding="utf-8"))
    base_prompt = step8_data["prompt"]
    sys_prompt = step8_data["system_prompt"]

    # Build persistent mismatched CompactAgentAction ('Ravi Kumar, 99': child_name matches, child_age mismatches)
    mismatch_resp = CompactAgentAction.model_validate({
        "action": "chat_send_message",
        "target": None,
        "input": "Ravi Kumar, 99",
        "reasoning": "Combined compound response with bad age to force persistent guard mismatch.",
        "confidence": 0.9,
        "semantic_request": step8_data["response"]["semantic_request"],
    })

    monkeypatch.setenv("CHATQA_LLM_CACHE_DIR", str(replay_cache))
    save_cached_structured(
        model="gemini-2.5-flash",
        prompt=base_prompt,
        response_model=CompactAgentAction,
        result=mismatch_resp,
        system_prompt=sys_prompt,
    )

    age_cands = ValueResolver.get_deterministic_candidates("7")
    expected_reason = (
        "COMPOUND_SPLIT_MISMATCH: Combined reply 'Ravi Kumar, 99' did not match canonical test data "
        "for all requested fields ['child_name', 'child_age']. Answer ONE field at a time "
        "(starting with 'child_age': canonical '7')."
    )
    expected_feedback = (
        f"VALIDATION REJECTION: {expected_reason} "
        f"Do NOT combine multiple fields into one answer. "
        f"Answer ONLY ONE field at a time using canonical value '7' "
        f"for field 'child_age' (valid candidates: {age_cands}) and set "
        f"semantic_request.requested_fact_key='child_age'."
    )
    feedback_block = f"\n[CRITICAL PRE-EXECUTION ACTION VALIDATION FEEDBACK]\n{expected_feedback}"

    retry_prompt = base_prompt.replace("\n# CURRENT PAGE", f"{feedback_block}\n\n# CURRENT PAGE", 1)
    esc_prompt = retry_prompt.replace("STEP 8 - TASK: NORMAL_CHAT_RESPONSE", "STEP 8 - TASK: COMPLEX_REASONING", 1)

    for p_retry in (retry_prompt, esc_prompt):
        save_cached_structured(
            model="gemini-2.5-flash",
            prompt=p_retry,
            response_model=CompactAgentAction,
            result=mismatch_resp,
            system_prompt=sys_prompt,
        )

    monkeypatch.setenv("CHATQA_LLM_CACHE", "replay")
    monkeypatch.setenv("GEMINI_PACING_SECONDS", "0")
    monkeypatch.setenv("TRANSIENT_RETRY_DELAY_SECONDS", "0")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)

    ledger_before = global_quota_ledger.get_used_requests("gemini-2.5-flash")

    replay_adapter = GeminiAdapter(api_key=None, model="gemini-2.5-flash", pacing_seconds=0.0)
    assert replay_adapter._genai_client is None

    bot_responses = [
        "Hi! How can I help you today?",
        "Sure, I can help you schedule a test appointment at Sunrise Children’s Hospital. First, is the patient a child?",
        "⚠️ Something went wrong. Please try again.",
        "Great! Could you please provide the child’s full name?",
        "Thank you. How old is Ravi Kumar?",
        "Wonderful! What type of appointment would Ravi need today? (e.g., General Pediatrics, Pediatric Cardiology, Pediatric ENT, Pediatric Dermatology, Pediatric Orthopedics, Pediatric Neurology)",
        "Sure! When would you like to schedule the appointment? Please let me know the preferred date (e.g., Monday, Tuesday, etc.).",
        "Great! What time on Tuesday would you prefer for the appointment? (e.g., 10:00\u202fAM, 2:00\u202fPM, etc.)",
        "Thank you! To complete the booking, I’ll need a few more details.\n\nWhat is the child’s full name?\nHow old is the child?\n\nOnce we have that, we’ll ask for the parent/guardian’s name and phone number.",
        "Got 7, thanks! Could you please provide the parent/guardian's name?",
    ]
    fake_pw = _FakeEvoberryReplayPlaywright(bot_responses)
    fake_obs = MagicMock(spec=PageObserver)
    fake_obs.observe.return_value = _evoberry_page_state()

    router = ModelRouter()
    router.register_provider("gemini", replay_adapter)
    router.register_provider("gemini_fast", replay_adapter)
    router.register_provider("gemini_strong", replay_adapter)
    for tt in (TaskType.NAVIGATION, TaskType.REQUIREMENT_EXTRACTION, TaskType.EVALUATION_INTERPRETATION, TaskType.ORACLE_EVALUATION):
        router.set_task_rule(tt, preferred_provider="gemini_fast", profile=TaskProfile.REALTIME_FAST)

    agent = AutonomousQAAgent(
        provider=replay_adapter,
        playwright_adapter=fake_pw,
        page_observer=fake_obs,
        readiness_detector=LLMReadinessDetector(provider=replay_adapter, router=router),
        router=router,
        evidence_dir=str(tmp_path / "ev_replay_recovery"),
    )
    scenario = _build_evoberry_replay_scenario(max_actions=8)
    result = agent.run(scenario=scenario, target_url="https://www.evoberry.ai/chat/boj59kjb")

    # Zero Gemini quota spent
    assert global_quota_ledger.get_used_requests("gemini-2.5-flash") == ledger_before

    # All 3 Step 8 calls ran through retries/escalation, then COMPOUND_SINGLE_FIELD_RECOVERY prevented BLOCKED
    assert result.stop_condition != StopCondition.BLOCKED
    assert result.stop_condition == StopCondition.SAFETY_CAP_REACHED
    assert fake_pw.sent_messages[-1] == "7"
    step8_rec = result.action_records[-1]
    assert step8_rec.step_id == 8
    assert step8_rec.action.input_value == "7"
    assert step8_rec.action.semantic_request.requested_fact_key == "child_age"
    assert "COMPOUND_SINGLE_FIELD_RECOVERY" in (step8_rec.evidence_note or "")
    assert "Answered single canonical field 'child_age' after compound retries" in (step8_rec.evidence_note or "")

    # BRAIN events on Step 8 show INITIAL + RETRY + ESCALATION before recovery
    step8_brain = [e for e in agent.brain_events if e.get("step") == 8]
    assert [e.get("event_type") for e in step8_brain] == ["INITIAL", "RETRY", "ESCALATION"]

    # CONTEXT_LOSS still surfaced immediately for both re-asked facts
    ctx_ids = {d.id for d in (result.defects or []) if d.classification == "CONTEXT_LOSS"}
    assert any("LOOP-child_name" in i for i in ctx_ids)
    assert any("LOOP-child_age" in i for i in ctx_ids)
