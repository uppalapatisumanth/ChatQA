"""
Domain models for the AutonomousQAAgent loop.
LLM reasons over AgentState and produces AgentAction every cycle.
"""
import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class AgentActionType(str, Enum):
    BROWSER_CLICK = "browser_click"
    BROWSER_TYPE = "browser_type"
    BROWSER_NAVIGATE = "browser_navigate"
    BROWSER_SCROLL = "browser_scroll"
    BROWSER_WAIT = "browser_wait"
    BROWSER_GO_BACK = "browser_go_back"
    BROWSER_CLOSE_OVERLAY = "browser_close_overlay"
    CHAT_SEND_MESSAGE = "chat_send_message"
    CHAT_WAIT_RESPONSE = "chat_wait_response"
    CONTROL_REOBSERVE = "control_reobserve"
    CONTROL_FINISH_PASS = "control_finish_pass"
    CONTROL_FINISH_FAIL = "control_finish_fail"
    CONTROL_ESCALATE = "control_escalate"
    CONTROL_RETRY = "control_retry"


class SemanticItem(BaseModel):
    """A distinct request or question item identified within a chatbot message."""
    requested_fact_key: Optional[str] = None
    question_type: str = "scalar"  # boolean_status, scalar, name, numeric, date, time, phone, confirmation, review, informational, unclear
    context_type: str = "inquiry"  # inquiry, confirmation, review, future_promise, informational
    priority: int = 0
    question_span: Optional[str] = None


class SemanticChatbotRequest(BaseModel):
    """Structured semantic interpretation of the latest chatbot message produced by the LLM."""
    dialogue_act: str = Field(
        default="request_fact",
        description="Speech/dialogue act: request_fact, qualify_status, greeting, summary_recap, confirmation_prompt, bot_finalized, runtime_error, clarify, chitchat, unclear",
    )
    intent: str = Field(
        default="answer_chatbot_question",
        description="Chatbot intent: answer_chatbot_question, greet, confirm, clarify, ambiguous, etc.",
    )
    question_type: str = Field(
        default="scalar",
        description="Type: boolean_status, scalar, name, numeric, date, time, phone, confirmation, review, informational, multiple_request, unclear",
    )
    requested_fact_key: Optional[str] = Field(
        default=None,
        description="Matching tracked fact key from test data, or appropriate status/qualification label, or None",
    )
    requested_fact_keys: List[str] = Field(
        default_factory=list,
        description="All requested fact keys in this turn",
    )
    compound_items: List[SemanticItem] = Field(
        default_factory=list,
        description="Structured items if multiple questions were asked",
    )
    addressed_turn_id: Optional[int] = Field(
        default=None,
        description="The turn_id of the chatbot message being addressed (from CONVERSATION_HISTORY)",
    )
    is_new_question: bool = Field(
        default=True,
        description="Whether this message introduces a new question/topic vs repeating/re-prompting an earlier question",
    )
    context_type: str = Field(
        default="inquiry",
        description="inquiry, confirmation, review, informational",
    )
    requires_user_value: bool = Field(
        default=True,
        description="Whether chatbot expects user to provide data or answer",
    )
    requires_confirmation: bool = Field(
        default=False,
        description="Whether chatbot expects yes/no or explicit confirmation",
    )
    dialogue_state: Optional[str] = Field(
        default="COLLECTING_FACTS",
        description="COLLECTING_FACTS, SUMMARY_PRESENTED, CONFIRMATION_REQUESTED, USER_CONFIRMED, BOT_FINALIZED, ERROR, UNCLEAR",
    )
    bot_claims: List[str] = Field(
        default_factory=list,
        description="Structured claims made by chatbot: recap_displayed, confirmation_requested, booking_finalized, etc.",
    )
    is_finalized: bool = Field(
        default=False,
        description="Whether the chatbot declared the transaction complete/finalized",
    )
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    explanation: str = Field(
        default="",
        description="Concise 1-sentence semantic rationale of what the chatbot is asking",
    )


class StructuredRequirement(BaseModel):
    """
    Structured requirement interpretation model (Phase 4A).
    Represents customer requirement semantics interpreted by LLM prior to execution.
    """
    requirement_id: str = Field(description="Stable identifier (e.g. REQ-1, REQ-2)")
    requirement_text: str = Field(description="Original natural language text of the requirement")
    required_facts: List[str] = Field(
        default_factory=list,
        description="Fact keys from test data required to be collected by this requirement",
    )
    procedural_obligations: List[str] = Field(
        default_factory=list,
        description="Procedural obligations e.g. 'summary_review', 'user_approval', 'final_confirmation'",
    )
    requires_summary_review: bool = Field(
        default=False,
        description="Whether requirement mandates showing a summary/recap of collected information",
    )
    requires_explicit_confirmation: bool = Field(
        default=False,
        description="Whether requirement mandates obtaining explicit customer consent/approval before finalizing",
    )
    completion_condition: Optional[str] = Field(
        default=None,
        description="Declared completion condition or criteria",
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score in the requirement interpretation (0.0 to 1.0)",
    )
    ambiguity: Optional[str] = Field(
        default=None,
        description="Explanation if the requirement is ambiguous, contradictory, or underspecified; None if clear",
    )


class RequirementInterpretationResult(BaseModel):
    """Container for LLM requirement interpretation response."""
    requirements: List[StructuredRequirement] = Field(default_factory=list)
    has_ambiguity: bool = Field(default=False)
    ambiguity_notes: Optional[str] = Field(default=None)
    confidence: float = Field(default=1.0)


class RequirementAuditItem(BaseModel):
    requirement_id: str = Field(description="Exact ID of the requirement (e.g. REQ-1)")
    status: str = Field(description="SATISFIED, VIOLATED, or NOT_TESTED")
    reason: str = Field(default="", description="Concise rationale for status")
    evidence_turn_ids: List[int] = Field(
        default_factory=list,
        description="Turn IDs from CONVERSATION_TRACE providing supporting evidence",
    )


class OracleEvaluationResult(BaseModel):
    verdict: str = Field(description="PASS, FAIL, or BLOCKED")
    audits: List[RequirementAuditItem] = Field(default_factory=list)
    reasoning: str = Field(default="")
    confidence: float = Field(default=1.0)


class AgentAction(BaseModel):
    action_type: AgentActionType
    target_hint: Optional[str] = None
    input_value: Optional[str] = None
    reasoning: str = ""
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    evidence_note: Optional[str] = None
    stop_condition: Optional[str] = None
    semantic_request: Optional[SemanticChatbotRequest] = None
    oracle_evaluation: Optional[OracleEvaluationResult] = None


class FactStatus(BaseModel):
    key: str
    value: Any
    disclosed: bool = False
    disclosed_at_step: Optional[int] = None
    requested_by_bot: bool = False
    requested_at_step: Optional[int] = None
    submitted_representation: Optional[str] = None
    re_requested_count: int = 0
    accepted_by_bot: bool = False
    accepted_at_step: Optional[int] = None
    error_since_acceptance: bool = False
    re_asked_after_acceptance_at_step: Optional[int] = None


class RequestedFactRequest(BaseModel):
    """Structured representation of a single fact request within a chatbot message."""
    fact_key: str
    question_span: str
    requested: bool = True
    disclosed: bool = False
    priority: int = 0
    context_type: str = "inquiry"  # "inquiry", "confirmation", "mentioned_only"


class ConversationalEvent(BaseModel):
    step_id: int
    turn_id: int
    actor: str
    message: str
    facts_disclosed: List[str] = Field(default_factory=list)
    bot_claims: List[str] = Field(default_factory=list)


class TransactionLifecycleStage(str, Enum):
    COLLECTING_FACTS = "COLLECTING_FACTS"
    SUMMARY_PRESENTED = "SUMMARY_PRESENTED"
    CONFIRMATION_REQUESTED = "CONFIRMATION_REQUESTED"
    USER_CONFIRMED = "USER_CONFIRMED"
    BOT_FINALIZED = "BOT_FINALIZED"


class ProceduralObligations(BaseModel):
    """Semantic procedural requirements parsed from customer requirement specifications."""
    requires_consolidated_review: bool = Field(
        default=False,
        description="Whether requirement mandates showing a summary/recap of collected information."
    )
    requires_user_approval: bool = Field(
        default=False,
        description="Whether requirement mandates obtaining explicit customer consent/confirmation."
    )
    requires_final_confirmation: bool = Field(
        default=False,
        description="Whether requirement mandates a final completion/confirmation statement from bot."
    )
    mandatory_entity_keys: List[str] = Field(
        default_factory=list,
        description="Explicit entity keys required by the scenario/test data."
    )


class TransactionLifecycleTracker(BaseModel):
    current_stage: TransactionLifecycleStage = TransactionLifecycleStage.COLLECTING_FACTS
    summary_step: Optional[int] = None
    confirmation_requested_step: Optional[int] = None
    user_confirmed_step: Optional[int] = None
    bot_finalized_step: Optional[int] = None

    # Premature transition violation flags
    finalized_before_summary: bool = False
    finalized_before_user_confirmation: bool = False
    premature_finalization: bool = False


class RuntimeErrorTracker(BaseModel):
    """Tracks chatbot runtime error state and anti-stall recovery loop safeguards."""
    consecutive_runtime_errors: int = 0
    last_runtime_error_message: Optional[str] = None
    last_attempted_recovery_input: Optional[str] = None
    retry_count_for_current_error: int = 0
    max_recovery_retries: int = 1


class QATestMemory(BaseModel):
    tracked_facts: Dict[str, FactStatus] = Field(default_factory=dict)
    bot_claims: List[str] = Field(default_factory=list)
    dialogue_events: List[ConversationalEvent] = Field(default_factory=list)
    final_confirmation_received: bool = False
    confirmation_text: Optional[str] = None
    lifecycle: TransactionLifecycleTracker = Field(default_factory=TransactionLifecycleTracker)
    procedural_obligations: ProceduralObligations = Field(default_factory=ProceduralObligations)
    runtime_errors: RuntimeErrorTracker = Field(default_factory=RuntimeErrorTracker)

    @property
    def summary_presented(self) -> bool:
        return self.lifecycle.summary_step is not None

    @property
    def confirmation_requested_by_bot(self) -> bool:
        return self.lifecycle.confirmation_requested_step is not None

    @property
    def explicit_user_confirmation_sent(self) -> bool:
        return self.lifecycle.user_confirmed_step is not None


class AgentActionRecord(BaseModel):
    step_id: int
    timestamp: str
    page_url: str
    page_title: str
    screen_type: str
    action: AgentAction
    provider: str
    model: str
    is_mock: bool = False
    latency_ms: float
    execution_success: bool
    execution_error: Optional[str] = None
    screenshot_path: Optional[str] = None
    chatbot_response: Optional[str] = None
    evidence_note: Optional[str] = None
    phase_timings: Optional[Dict[str, float]] = Field(default=None, description="Detailed phase breakdown in ms")
    requested_role: str = ""
    selected_provider: str = ""
    selected_model: str = ""
    preferred_provider: Optional[str] = None
    preferred_model: Optional[str] = None
    fallback_provider: Optional[str] = None
    fallback_model: Optional[str] = None
    fallback_reason: Optional[str] = None
    failure_reason: Optional[str] = None
    failure_category: Optional[str] = None
    final_provider: Optional[str] = None
    final_model: Optional[str] = None
    scenario_budget_s: Optional[float] = Field(default=None, description="Configured scenario budget in seconds")
    step_budget_s: Optional[float] = Field(default=None, description="Configured step budget in seconds")
    remaining_budget_s: Optional[float] = Field(default=None, description="Remaining wall-clock scenario budget in seconds")
    step_elapsed_s: Optional[float] = Field(default=None, description="Elapsed wall-clock time in seconds for this step")
    timeout_source: Optional[str] = Field(default=None, description="Identifies source of timeout if step timed out")
    retry_count: int = Field(default=0, description="Number of retry attempts executed within this step")
    guidance_origin: Optional[str] = Field(
        default=None,
        description="Distinguishes GUIDANCE_SUPPLIED vs AUTONOMOUS_OBSERVATION vs AUTONOMOUS_ACTION",
    )
    interaction_id: Optional[str] = Field(
        default=None,
        description="Shared interaction ID linking an original target send and its retry attempt(s)",
    )
    attempt_number: int = Field(
        default=1,
        description="1-based attempt number within the same interaction_id",
    )
    global_attempt_index: Optional[int] = Field(
        default=None,
        description="1-based global target message send index across the execution",
    )
    is_retry: bool = Field(
        default=False,
        description="True when this record is a retry attempt rather than the original send",
    )
    target_error_detected: bool = Field(
        default=False,
        description="True if a target error occurred on this attempt (deduplicated to at most 1 event per attempt)",
    )
    target_error_sources: List[str] = Field(
        default_factory=list,
        description="Corroborating sources that observed the target error on this attempt (e.g. dom_error_bubble, ws_error_frame)",
    )


class ChatTurn(BaseModel):
    turn_id: int
    actor: str
    message: str
    timestamp: str
    observation_context: Optional[str] = None


class StopCondition(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    BLOCKED = "BLOCKED"
    TARGET_UNREACHABLE = "TARGET_UNREACHABLE"
    CHATBOT_NOT_FOUND = "CHATBOT_NOT_FOUND"
    NAVIGATION_RELEARN_REQUIRED = "NAVIGATION_RELEARN_REQUIRED"
    TIMEOUT = "TIMEOUT"
    NEEDS_HUMAN = "NEEDS_HUMAN"
    SAFETY_CAP_REACHED = "SAFETY_CAP_REACHED"
    CONFIGURATION_ERROR = "CONFIGURATION_ERROR"
    CHATBOT_RUNTIME_ERROR = "CHATBOT_RUNTIME_ERROR"
    BROWSER_AUTOMATION_ERROR = "BROWSER_AUTOMATION_ERROR"
    PROVIDER_UNAVAILABLE = "PROVIDER_UNAVAILABLE"
    PROVIDER_QUOTA_EXHAUSTED = "PROVIDER_QUOTA_EXHAUSTED"
    PROVIDER_MISCONFIGURED = "PROVIDER_MISCONFIGURED"
    PROVIDER_INVALID_RESPONSE = "PROVIDER_INVALID_RESPONSE"
    PROVIDER_PROVENANCE_MISMATCH = "PROVIDER_PROVENANCE_MISMATCH"


class AgentState(BaseModel):
    execution_id: str
    scenario_id: str = ""
    requirement_id: str = "REQ-GENERAL"
    expected_behavior: str = ""
    target_url: str = ""
    current_step: int = 0
    started_at: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat()
    )
    current_url: str = ""
    chatbot_reached: bool = False
    chatbot_ready: bool = False
    requirements: List[str] = Field(default_factory=list)
    persona_name: str = ""
    persona_tone: str = ""
    persona_traits: List[str] = Field(default_factory=list)
    goal: str = ""
    constraints: List[str] = Field(default_factory=list)
    knowledge: Dict[str, Any] = Field(default_factory=dict)
    test_data: Dict[str, Any] = Field(
        default_factory=dict,
        description="Concrete test data fixtures/values supplied for the QA scenario",
    )
    fixture_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Optional metadata for test data fixtures (e.g. explicit aliases or country code)",
    )
    navigation_guidance: str = ""
    conversation_history: List[ChatTurn] = Field(default_factory=list)
    disclosed_knowledge: Dict[str, Any] = Field(default_factory=dict)
    recent_actions: List[AgentActionRecord] = Field(default_factory=list)
    failed_actions: List[str] = Field(default_factory=list)
    evidence_notes: List[str] = Field(default_factory=list)
    qa_memory: QATestMemory = Field(default_factory=QATestMemory)
    structured_requirements: List[StructuredRequirement] = Field(
        default_factory=list,
        description="Structured LLM requirement contracts interpreted before execution",
    )
    procedural_obligations: ProceduralObligations = Field(default_factory=ProceduralObligations)
    runtime_errors: RuntimeErrorTracker = Field(default_factory=RuntimeErrorTracker)
    current_belief: str = "Agent just started. No observations yet."
    stop_condition: Optional[StopCondition] = None
    stop_reason: Optional[str] = None
    defect: Optional[Any] = None
    defect_id: Optional[str] = None
    defects: List[Any] = Field(default_factory=list)
    deterministic_violations: List[str] = Field(default_factory=list)
    is_production_run: bool = Field(
        default=False,
        description="Whether this state is part of a production agent run. When True, all deterministic semantic fallbacks are disabled.",
    )


class AgentExecutionResult(BaseModel):
    execution_id: str
    stop_condition: StopCondition
    stop_reason: str = ""
    verdict_summary: str = ""
    total_steps: int = 0
    total_llm_calls: int = 0
    total_duration_seconds: float = 0.0
    total_llm_latency_ms: float = 0.0
    chatbot_reached: bool = False
    conversation_turns: int = 0
    conversation_history: List[ChatTurn] = Field(default_factory=list)
    action_records: List[AgentActionRecord] = Field(default_factory=list)
    evidence_notes: List[str] = Field(default_factory=list)
    evidence_dir: str = ""
    screenshot_paths: List[str] = Field(default_factory=list)
    defect: Optional[Any] = None
    defect_id: Optional[str] = None
    defects: List[Any] = Field(default_factory=list)
    provider: str = ""
    model: str = ""
    is_mock: bool = False
    execution_mode: str = "GEMINI_CERTIFIED"
    fallback_occurred: bool = False
    fallback_reason: Optional[str] = None
    provider_provenance: Optional[Dict[str, Any]] = None
    gemini_request_count: int = 0
    ollama_request_count: int = 0
    provider_verified: bool = True
    certification_note: str = ""
    performance_breakdown: Optional[Dict[str, float]] = Field(default=None, description="Subsystem timing breakdown in seconds")
    budget_telemetry: Optional[Dict[str, Any]] = Field(default=None, description="Unified budget and deadline telemetry snapshot")
    oracle_evaluation: Optional[OracleEvaluationResult] = Field(default=None, description="Structured Oracle requirement audit")
    structured_requirements: Optional[List[StructuredRequirement]] = Field(
        default=None,
        description="Structured LLM requirement contracts evaluated during execution",
    )
    reliability_telemetry: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Per-run target interaction attempt, deduplicated error, retry, and error-rate telemetry",
    )

    def __init__(self, **data: Any):
        if "is_certified" in data and "provider_verified" not in data:
            data["provider_verified"] = data.pop("is_certified")
        super().__init__(**data)

    @property
    def is_certified(self) -> bool:
        return self.provider_verified

    @is_certified.setter
    def is_certified(self, value: bool) -> None:
        self.provider_verified = value

    @property
    def verdict(self) -> str:
        """High-level test verdict: PASS, FAIL, NEEDS_HUMAN, or BLOCKED."""
        if self.stop_condition == StopCondition.PASS:
            return "PASS"
        elif self.stop_condition == StopCondition.FAIL:
            return "FAIL"
        elif self.stop_condition == StopCondition.NEEDS_HUMAN:
            return "NEEDS_HUMAN"
        else:
            return "BLOCKED"


