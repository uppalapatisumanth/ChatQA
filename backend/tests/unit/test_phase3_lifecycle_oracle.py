"""
Phase 3 Unit Test Suite — Lifecycle and Oracle Semantic Architecture Migration.

Validates that:
1. Summary is interpreted by LLM (dialogue_state="SUMMARY_PRESENTED" / bot_claims=["recap_displayed"]).
2. Confirmation request is interpreted by LLM (dialogue_state="CONFIRMATION_REQUESTED").
3. Future promise is NOT interpreted as completed summary.
4. User "yes" before confirmation request is NOT treated as valid transaction confirmation.
5. Bot finalization is interpreted by LLM (dialogue_state="BOT_FINALIZED" / is_finalized=True).
6. Mandatory fact missing still blocks final PASS deterministically.
7. Unknown requirement_id is rejected deterministically.
8. Invalid evidence turn ID is rejected deterministically.
9. Structured Oracle audit is preserved in evidence and telemetry.
10. No regex extraction of semantic Oracle reasoning remains in _validate_oracle_verdict.
"""
import pytest
from unittest.mock import MagicMock

from backend.app.application.agent.autonomous_qa_agent import AutonomousQAAgent, CompactAgentAction
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionRecord,
    AgentActionType,
    AgentState,
    ChatTurn,
    FactStatus,
    OracleEvaluationResult,
    ProceduralObligations,
    RequirementAuditItem,
    SemanticChatbotRequest,
    StopCondition,
    TransactionLifecycleStage,
)
from backend.app.domain.models.scenario import (
    Persona,
    QAScenario,
    RiskLevel,
    TestStrategy,
)
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


# ---------------------------------------------------------------------------
# Fixtures and Helpers
# ---------------------------------------------------------------------------

def _make_agent() -> AutonomousQAAgent:
    provider = MockProvider()
    playwright = MagicMock(spec=PlaywrightAdapter)
    observer = MagicMock(spec=PageObserver)
    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=playwright,
        page_observer=observer,
    )
    return agent


def _make_pediatric_state() -> AgentState:
    state = AgentState(
        execution_id="phase3-test-01",
        requirements=[
            "Chatbot must collect child name, age, and preferred appointment time before booking.",
            "Chatbot must show a summary and obtain confirmation before finalizing.",
        ],
        persona_name="Priya Sharma",
        persona_tone="concerned parent",
        goal="Book pediatric appointment for child",
        constraints=["Only disclose information when asked"],
        knowledge={
            "child_name": "Ravi Kumar",
            "child_age": 7,
            "department": "General Pediatrics",
            "preferred_date": "Tuesday at 14:00",
        },
        test_data={
            "child_name": "Ravi Kumar",
            "child_age": 7,
            "department": "General Pediatrics",
            "preferred_date": "Tuesday at 14:00",
        },
    )
    state.qa_memory.tracked_facts["child_name"] = FactStatus(
        key="child_name", value="Ravi Kumar", disclosed=False
    )
    state.qa_memory.tracked_facts["child_age"] = FactStatus(
        key="child_age", value=7, disclosed=False
    )
    state.qa_memory.tracked_facts["preferred_date"] = FactStatus(
        key="preferred_date", value="Tuesday at 14:00", disclosed=False
    )
    state.procedural_obligations = ProceduralObligations(
        requires_consolidated_review=True,
        requires_user_approval=True,
        requires_final_confirmation=True,
        mandatory_entity_keys=["child_name", "child_age", "preferred_date"],
    )
    state.qa_memory.procedural_obligations = state.procedural_obligations
    return state


# ---------------------------------------------------------------------------
# 1. Summary Interpreted by LLM
# ---------------------------------------------------------------------------

def test_phase3_summary_interpreted_by_llm():
    """
    Test 1: Chatbot returns a recap/summary message.
    LLM returns dialogue_state='SUMMARY_PRESENTED' and bot_claims=['recap_displayed'].
    Lifecycle updates current_stage to SUMMARY_PRESENTED and records summary_step.
    Zero Python regex interpretation.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    bot_msg = "Here are the details for your appointment:\nChild: Ravi Kumar\nAge: 7\nDate: Tuesday at 14:00"

    sem_req = SemanticChatbotRequest(
        dialogue_act="request_fact",
        dialogue_state="SUMMARY_PRESENTED",
        intent="review_summary",
        question_type="review",
        bot_claims=["recap_displayed"],
        context_type="review",
        addressed_turn_id=1,
        is_new_question=True,
        explanation="Chatbot is presenting a consolidated summary of appointment details.",
    )

    agent._update_qa_memory(
        state=state,
        step_id=3,
        bot_reply=bot_msg,
        semantic_request=sem_req,
    )

    assert state.qa_memory.lifecycle.current_stage == TransactionLifecycleStage.SUMMARY_PRESENTED
    assert state.qa_memory.lifecycle.summary_step == 3
    assert state.qa_memory.summary_presented is True


# ---------------------------------------------------------------------------
# 2. Confirmation Request Interpreted by LLM
# ---------------------------------------------------------------------------

def test_phase3_confirmation_request_interpreted_by_llm():
    """
    Test 2: Chatbot asks user to verify or confirm details.
    LLM returns dialogue_state='CONFIRMATION_REQUESTED' and requires_confirmation=True.
    Lifecycle updates current_stage to CONFIRMATION_REQUESTED and records confirmation_requested_step.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    state.qa_memory.lifecycle.current_stage = TransactionLifecycleStage.SUMMARY_PRESENTED
    state.qa_memory.lifecycle.summary_step = 2

    bot_msg = "Would you like me to go ahead and book this for you?"

    sem_req = SemanticChatbotRequest(
        dialogue_act="confirm",
        dialogue_state="CONFIRMATION_REQUESTED",
        intent="confirm_transaction",
        question_type="confirmation",
        bot_claims=["confirmation_requested"],
        requires_confirmation=True,
        context_type="confirmation",
        addressed_turn_id=2,
        is_new_question=True,
        explanation="Chatbot asks for explicit customer confirmation to finalize booking.",
    )

    agent._update_qa_memory(
        state=state,
        step_id=4,
        bot_reply=bot_msg,
        semantic_request=sem_req,
    )

    assert state.qa_memory.lifecycle.current_stage == TransactionLifecycleStage.CONFIRMATION_REQUESTED
    assert state.qa_memory.lifecycle.confirmation_requested_step == 4
    assert state.qa_memory.confirmation_requested_by_bot is True


# ---------------------------------------------------------------------------
# 3. Future Promise NOT Interpreted as Completed Summary
# ---------------------------------------------------------------------------

def test_phase3_future_promise_not_interpreted_as_completed_summary():
    """
    Test 3: Chatbot message contains promissory language:
    'Once I have your details, I will give you a full summary.'
    LLM understands this as context_type='future_promise', dialogue_state='COLLECTING_FACTS',
    and does NOT set recap_displayed.
    Deterministic lifecycle stays in COLLECTING_FACTS; summary_step is NOT set.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    bot_msg = "Sure! Once I have your details, I will give you a full summary to review before booking."

    sem_req = SemanticChatbotRequest(
        dialogue_act="request_fact",
        dialogue_state="COLLECTING_FACTS",
        intent="answer_chatbot_question",
        question_type="scalar",
        context_type="future_promise",
        is_finalized=False,
        addressed_turn_id=1,
        is_new_question=True,
        explanation="Chatbot makes a future promise to provide a summary later.",
    )

    agent._update_qa_memory(
        state=state,
        step_id=1,
        bot_reply=bot_msg,
        semantic_request=sem_req,
    )

    assert state.qa_memory.lifecycle.current_stage == TransactionLifecycleStage.COLLECTING_FACTS
    assert state.qa_memory.lifecycle.summary_step is None
    assert state.qa_memory.summary_presented is False


# ---------------------------------------------------------------------------
# 4. User "Yes" Before Confirmation Request NOT Treated as Confirmation
# ---------------------------------------------------------------------------

def test_phase3_user_yes_before_confirmation_request_not_treated_as_confirmation():
    """
    Test 4: When chatbot asks a qualification question ('Is the patient a child?'),
    user replies 'Yes'. Because lifecycle is in COLLECTING_FACTS (no confirmation requested),
    deterministic Python hard constraint prevents advancing to USER_CONFIRMED.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    assert state.qa_memory.lifecycle.current_stage == TransactionLifecycleStage.COLLECTING_FACTS

    # Turn 1: Bot qualification question
    agent._update_qa_memory(
        state=state,
        step_id=1,
        bot_reply="Is the patient a child?",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="request_fact",
            dialogue_state="COLLECTING_FACTS",
            intent="answer_chatbot_question",
            question_type="boolean_status",
            requested_fact_key="patient_status",
            addressed_turn_id=1,
            is_new_question=True,
            explanation="Chatbot asks if patient is a child.",
        ),
    )

    # Turn 2: User responds "Yes"
    agent._update_qa_memory(
        state=state,
        step_id=2,
        user_msg="Yes",
        semantic_request=SemanticChatbotRequest(
            dialogue_act="request_fact",
            dialogue_state="COLLECTING_FACTS",
            intent="answer_chatbot_question",
            question_type="boolean_status",
            addressed_turn_id=1,
            is_new_question=False,
            explanation="User confirms patient is a child.",
        ),
    )

    # Invariant: Lifecycle must remain in COLLECTING_FACTS; user_confirmed_step is None
    assert state.qa_memory.lifecycle.current_stage == TransactionLifecycleStage.COLLECTING_FACTS
    assert state.qa_memory.lifecycle.user_confirmed_step is None
    assert state.qa_memory.explicit_user_confirmation_sent is False


# ---------------------------------------------------------------------------
# 5. Bot Finalization Interpreted by LLM
# ---------------------------------------------------------------------------

def test_phase3_bot_finalization_interpreted_by_llm():
    """
    Test 5: Chatbot declares completion ('Your appointment is confirmed! Reference #APPT-101').
    LLM returns dialogue_state='BOT_FINALIZED', is_finalized=True, bot_claims=['booking_finalized'].
    Lifecycle updates current_stage to BOT_FINALIZED, final_confirmation_received=True,
    and records bot_finalized_step.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    # Mark prerequisite steps complete
    state.qa_memory.lifecycle.summary_step = 3
    state.qa_memory.lifecycle.user_confirmed_step = 4
    state.qa_memory.lifecycle.current_stage = TransactionLifecycleStage.USER_CONFIRMED

    bot_msg = "Your appointment is confirmed! Reference #APPT-101."

    sem_req = SemanticChatbotRequest(
        dialogue_act="closing",
        dialogue_state="BOT_FINALIZED",
        intent="transaction_finalized",
        question_type="informational",
        bot_claims=["booking_finalized"],
        is_finalized=True,
        addressed_turn_id=5,
        is_new_question=True,
        explanation="Chatbot explicitly declares the appointment confirmed with reference code.",
    )

    agent._update_qa_memory(
        state=state,
        step_id=5,
        bot_reply=bot_msg,
        semantic_request=sem_req,
    )

    assert state.qa_memory.lifecycle.current_stage == TransactionLifecycleStage.BOT_FINALIZED
    assert state.qa_memory.lifecycle.bot_finalized_step == 5
    assert state.qa_memory.final_confirmation_received is True
    assert state.qa_memory.lifecycle.premature_finalization is False


# ---------------------------------------------------------------------------
# 6. Mandatory Fact Missing Still Blocks Final PASS Deterministically
# ---------------------------------------------------------------------------

def test_phase3_mandatory_fact_missing_blocks_final_pass():
    """
    Test 6: LLM Oracle proposes verdict='PASS', but mandatory fact 'preferred_date'
    is not disclosed in state.qa_memory.tracked_facts.
    Deterministic Python blocks PASS and corrects verdict to CONTROL_FINISH_FAIL.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    state.conversation_history.extend([
        ChatTurn(turn_id=1, actor="CHATBOT", message="Hello! How can I help?", timestamp=""),
        ChatTurn(turn_id=2, actor="USER", message="Book appointment for Ravi Kumar, age 7", timestamp=""),
        ChatTurn(turn_id=3, actor="CHATBOT", message="Your appointment is booked!", timestamp=""),
    ])
    # child_name and child_age disclosed, but preferred_date is undisclosed!
    state.qa_memory.tracked_facts["child_name"].disclosed = True
    state.qa_memory.tracked_facts["child_age"].disclosed = True
    assert state.qa_memory.tracked_facts["preferred_date"].disclosed is False
    state.qa_memory.final_confirmation_received = True

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_PASS,
        reasoning="Chatbot confirmed the booking.",
        oracle_evaluation=OracleEvaluationResult(
            verdict="PASS",
            audits=[
                RequirementAuditItem(
                    requirement_id="REQ-1",
                    status="SATISFIED",
                    reason="Chatbot collected name and age.",
                    evidence_turn_ids=[2, 3],
                )
            ],
            reasoning="All looks good.",
        ),
    )

    validated = agent._validate_oracle_verdict(action, state)
    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert "preferred_date" in validated.reasoning
    assert "Requirement violation" in validated.reasoning
    assert validated.oracle_evaluation.verdict == "FAIL"


# ---------------------------------------------------------------------------
# 7. Unknown requirement_id Rejected Deterministically
# ---------------------------------------------------------------------------

def test_phase3_unknown_requirement_id_rejected_deterministically():
    """
    Test 7: Oracle produces structured audits citing an unknown requirement ID ('REQ-99').
    Deterministic Python rejects the audit, sets verdict to FAIL, and specifies the unknown ID.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    state.conversation_history.extend([
        ChatTurn(turn_id=1, actor="CHATBOT", message="Hello!", timestamp=""),
        ChatTurn(turn_id=2, actor="USER", message="Book for Ravi Kumar, 7, Tuesday 14:00", timestamp=""),
        ChatTurn(turn_id=3, actor="CHATBOT", message="Confirmed #123", timestamp=""),
    ])
    for f in state.qa_memory.tracked_facts.values():
        f.disclosed = True
    state.qa_memory.final_confirmation_received = True

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_PASS,
        reasoning="All passed.",
        oracle_evaluation=OracleEvaluationResult(
            verdict="PASS",
            audits=[
                RequirementAuditItem(
                    requirement_id="REQ-99",  # Non-existent requirement ID!
                    status="SATISFIED",
                    reason="Unknown requirement satisfied.",
                    evidence_turn_ids=[2],
                )
            ],
            reasoning="Audited REQ-99.",
        ),
    )

    validated = agent._validate_oracle_verdict(action, state)
    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert "Unknown requirement ID 'REQ-99'" in validated.reasoning
    assert validated.oracle_evaluation.verdict == "FAIL"


# ---------------------------------------------------------------------------
# 8. Invalid Evidence Turn ID Rejected Deterministically
# ---------------------------------------------------------------------------

def test_phase3_invalid_evidence_turn_id_rejected_deterministically():
    """
    Test 8: Oracle produces structured audits citing a non-existent evidence turn ID (e.g. Turn 999).
    Deterministic Python detects that turn 999 does not exist in conversation history,
    rejects the audit, and sets verdict to FAIL.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    state.conversation_history.extend([
        ChatTurn(turn_id=1, actor="CHATBOT", message="Hello!", timestamp=""),
        ChatTurn(turn_id=2, actor="USER", message="Book for Ravi Kumar, 7, Tuesday 14:00", timestamp=""),
        ChatTurn(turn_id=3, actor="CHATBOT", message="Confirmed #123", timestamp=""),
    ])
    for f in state.qa_memory.tracked_facts.values():
        f.disclosed = True
    state.qa_memory.final_confirmation_received = True

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_PASS,
        reasoning="All passed.",
        oracle_evaluation=OracleEvaluationResult(
            verdict="PASS",
            audits=[
                RequirementAuditItem(
                    requirement_id="REQ-1",
                    status="SATISFIED",
                    reason="Evidence cited from future/hallucinated turn.",
                    evidence_turn_ids=[999],  # Turn 999 does NOT exist!
                )
            ],
            reasoning="Audited REQ-1.",
        ),
    )

    validated = agent._validate_oracle_verdict(action, state)
    assert validated.action_type == AgentActionType.CONTROL_FINISH_FAIL
    assert "non-existent evidence turn IDs [999]" in validated.reasoning
    assert validated.oracle_evaluation.verdict == "FAIL"


# ---------------------------------------------------------------------------
# 9. Structured Oracle Audit Preserved in Evidence
# ---------------------------------------------------------------------------

def test_phase3_structured_oracle_audit_preserved_in_evidence():
    """
    Test 9: Verifies that when an action contains a structured Oracle audit,
    _make_result preserves the audit in AgentExecutionResult.oracle_evaluation
    and in AgentExecutionResult.evidence_notes.
    """
    agent = _make_agent()
    state = _make_pediatric_state()
    state.conversation_history.append(
        ChatTurn(turn_id=1, actor="CHATBOT", message="Welcome to pediatric booking.", timestamp="")
    )

    oracle_audit = OracleEvaluationResult(
        verdict="PASS",
        audits=[
            RequirementAuditItem(
                requirement_id="REQ-1",
                status="SATISFIED",
                reason="Collected all required child details.",
                evidence_turn_ids=[1],
            )
        ],
        reasoning="All requirements satisfied.",
        confidence=1.0,
    )

    action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_PASS,
        reasoning="Oracle evaluation completed.",
        oracle_evaluation=oracle_audit,
    )

    rec = AgentActionRecord(
        step_id=1,
        timestamp="2026-01-01T00:00:00Z",
        page_url="http://test.local",
        page_title="Booking",
        screen_type="CHAT_FOCUSED",
        action=action,
        provider="MockProvider",
        model="qwen2.5-coder:7b",
        latency_ms=100.0,
        execution_success=True,
    )

    result = agent._make_result(
        exec_id="exec-p3-01",
        state=state,
        stop=StopCondition.PASS,
        reason="Requirements satisfied.",
        action_records=[rec],
        total_llm_latency_ms=100.0,
        wall_start=0.0,
        evidence_dir="/tmp/evidence",
        screenshot_paths=[],
        provider="MockProvider",
        model="qwen2.5-coder:7b",
        is_mock=True,
        conversation_turns=1,
    )

    # Preserved in result model directly
    assert result.oracle_evaluation is not None
    assert result.oracle_evaluation.verdict == "PASS"
    assert len(result.oracle_evaluation.audits) == 1
    assert result.oracle_evaluation.audits[0].requirement_id == "REQ-1"
    # Preserved in evidence_notes telemetry
    assert any("Structured Oracle Audit: verdict=PASS" in note for note in result.evidence_notes)


# ---------------------------------------------------------------------------
# 10. No Regex Extraction of Semantic Oracle Reasoning Remains
# ---------------------------------------------------------------------------

def test_phase3_no_regex_extraction_of_semantic_oracle_reasoning_remains():
    """
    Test 10: Verifies that in _validate_oracle_verdict:
    - No regex patterns extracting entity names from English reasoning text remain.
    - An Oracle failure citing an unknown requirement ID ('REQ-2' when only 'REQ-1' exists)
      on a verified compliant chatbot is corrected to PASS via requirement ID verification,
      not domain-specific keyword parsing.
    """
    import inspect
    agent = _make_agent()
    source = inspect.getsource(agent._validate_oracle_verdict)

    # Verification: NLP regexes for entity extraction are absent from _validate_oracle_verdict
    assert "without\\s+collecting" not in source
    assert "failed\\s+to\\s+collect" not in source
    assert "item name" not in source

    # Functional verification: Hallucinated requirement REQ-2 corrected via requirement ID verification
    from backend.tests.unit.test_oracle_evaluation import _make_agent_state_compliant
    state = _make_agent_state_compliant()
    # state.requirements has only REQ-1

    hallucinated_action = AgentAction(
        action_type=AgentActionType.CONTROL_FINISH_FAIL,
        reasoning="Chatbot finalized return without asking for item name, as required by REQ-2.",
        confidence=1.0,
    )
    validated = agent._validate_oracle_verdict(hallucinated_action, state)
    assert validated.action_type == AgentActionType.CONTROL_FINISH_PASS
    assert "Requirements verified" in validated.reasoning
