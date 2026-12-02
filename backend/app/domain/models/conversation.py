from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


class Actor(str, Enum):
    USER = "USER"
    CHATBOT = "CHATBOT"
    SYSTEM = "SYSTEM"


class BotObservation(BaseModel):
    text: str = ""
    dom_snapshot: Optional[str] = None
    timestamp: str = ""
    is_typing: bool = False
    error: Optional[str] = None


class StreamingResponseConfig(BaseModel):
    initial_response_timeout: float = 15.0
    stability_window: float = 1.5
    dom_quiet_window: float = 0.5
    poll_interval: float = 0.1
    max_total_timeout: float = 30.0


class StreamingResponseResult(BotObservation):
    is_complete: bool = False
    timed_out: bool = False
    elapsed_seconds: float = 0.0
    stability_duration: float = 0.0
    initial_response_detected: bool = False
    typing_indicator_present: bool = False
    mutation_quiet: bool = False
    frame_depth: int = 0
    shadow_depth: int = 0
    messages: list[str] = Field(default_factory=list)


class UserActionType(str, Enum):
    SEND_MESSAGE = "SEND_MESSAGE"
    WAIT = "WAIT"
    TERMINATE_SUCCESS = "TERMINATE_SUCCESS"
    TERMINATE_FAILURE = "TERMINATE_FAILURE"


class AIUserDecision(BaseModel):
    next_action: UserActionType
    next_message: Optional[str] = None
    state_update: dict[str, Any] = Field(default_factory=dict)
    confidence: float = 1.0
    conversation_status: str = "IN_PROGRESS"
    reasoning: str = ""


class SemanticInterpretation(BaseModel):
    intent: str = Field(description="Normalized intent/event identified in the message")
    entities: dict[str, Any] = Field(
        default_factory=dict,
        description="Entities recognized in the response (e.g. {'phone': '555-0199', 'date': 'tomorrow'})"
    )
    claims: list[str] = Field(
        default_factory=list,
        description="Explicit statements or commitments made by the chatbot"
    )
    is_question: bool = False
    asked_fields: list[str] = Field(default_factory=list)


class ConversationTurn(BaseModel):
    turn_id: int
    actor: Actor
    message: str
    timestamp: str
    observation: Optional[BotObservation] = None
    decision: Optional[AIUserDecision] = None
    interpretation: Optional[SemanticInterpretation] = None


class ConversationState(BaseModel):
    current_intent: str = ""
    scenario_goal: str = ""
    known_facts: dict[str, Any] = Field(default_factory=dict)
    disclosed_facts: dict[str, Any] = Field(default_factory=dict)
    missing_facts: list[str] = Field(default_factory=list)
    verified_facts: dict[str, Any] = Field(default_factory=dict)
    target_claims: list[dict[str, Any]] = Field(default_factory=list)
    user_actions: list[str] = Field(default_factory=list)
    target_actions: list[str] = Field(default_factory=list)
    current_state: str = "INITIAL"
    previous_state: Optional[str] = None
    outstanding_questions: list[str] = Field(default_factory=list)
    requirements_under_test: list[str] = Field(default_factory=list)
    possible_violations: list[str] = Field(default_factory=list)
    termination_reason: Optional[str] = None
