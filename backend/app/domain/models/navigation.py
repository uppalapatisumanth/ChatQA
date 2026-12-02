from enum import Enum
from typing import Any, Optional, List, Dict
from pydantic import BaseModel, Field, ConfigDict


class NavigationActionType(str, Enum):
    CLICK = "click"
    TYPE = "type"
    NAVIGATE = "navigate"
    WAIT = "wait"
    SCROLL = "scroll"
    DISMISS_OVERLAY = "dismiss_overlay"
    FINISH = "finish_navigation"


class ChatbotReadinessStatus(str, Enum):
    CHATBOT_READY = "CHATBOT_READY"
    CHATBOT_CANDIDATE = "CHATBOT_CANDIDATE"
    CHATBOT_NOT_READY = "CHATBOT_NOT_READY"
    NAVIGATION_BLOCKED = "NAVIGATION_BLOCKED"
    NAVIGATION_RELEARN_REQUIRED = "NAVIGATION_RELEARN_REQUIRED"
    CHATBOT_NOT_FOUND = "CHATBOT_NOT_FOUND"


class ResolutionTier(int, Enum):
    TIER_1_ACCESSIBLE_SEMANTIC = 1
    TIER_2_ACCESSIBILITY_ATTRIBUTES = 2
    TIER_3_VISIBLE_TEXT = 3
    TIER_4_STABLE_ATTRIBUTES = 4
    TIER_5_GEOMETRY_FALLBACK = 5
    UNRESOLVED = 0


class TargetResolutionResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    context: Any = None
    locator: Optional[str] = None
    locator_strategy: str = ""
    tier: ResolutionTier = ResolutionTier.UNRESOLVED
    confidence: float = 0.0
    is_in_frame: bool = False
    frame_depth: int = 0
    is_in_shadow: bool = False
    shadow_depth: int = 0
    resolution_reason: str = ""
    coordinates: Optional[Dict[str, float]] = None
    is_resolved: bool = False

    def __iter__(self):
        """Supports unpacking as (locator, context) for 100% backward compatibility."""
        return iter((self.locator, self.context))


class UIElementCandidate(BaseModel):
    id: str
    tag_name: str
    role: Optional[str] = None
    accessible_name: str = ""
    text: str = ""
    placeholder: Optional[str] = None
    input_type: Optional[str] = None
    current_value: Optional[str] = None
    is_visible: bool = True
    is_enabled: bool = True
    bounding_box: Optional[Dict[str, float]] = None
    viewport_relative: Optional[Dict[str, float]] = None
    selector_hint: str = ""
    semantic_purpose: str = "UNKNOWN"
    confidence: float = 0.5
    is_in_frame: bool = False
    frame_url: Optional[str] = None
    frame_name: Optional[str] = None
    frame_depth: int = 0
    is_in_shadow: bool = False
    shadow_depth: int = 0
    is_overlay: bool = False
    is_in_nav: bool = False


class PageState(BaseModel):
    url: str
    title: str
    headings: List[str] = Field(default_factory=list)
    visible_text_summary: str = ""
    interactive_elements: List[UIElementCandidate] = Field(default_factory=list)
    dialogs: List[str] = Field(default_factory=list)
    iframes: List[str] = Field(default_factory=list)
    inferred_screen_type: str = "UNKNOWN"
    chat_signals: List[str] = Field(default_factory=list)
    has_blocking_overlay: bool = False
    blocking_overlay_id: Optional[str] = None
    viewport: Dict[str, float] = Field(default_factory=dict)


class NavigationAction(BaseModel):
    action_type: NavigationActionType
    target_candidate_id: Optional[str] = None
    input_value: Optional[str] = None  # Raw or secret placeholder (${SECRET_NAME})
    reason: str = ""
    confidence: float = 1.0


class AIDecisionRecord(BaseModel):
    provider: str
    model: str
    is_mock: bool = False
    task: str
    request_timestamp: str
    latency_seconds: float
    decision_summary: str
    confidence: Optional[float] = None


class ChatbotReadinessAssessment(BaseModel):
    status: ChatbotReadinessStatus
    has_message_container: bool = False
    has_input_mechanism: bool = False
    has_send_mechanism: bool = False
    has_greeting_or_prompt: bool = False
    input_candidate_id: Optional[str] = None
    send_candidate_id: Optional[str] = None
    message_container_hint: Optional[str] = None
    reason: str = ""


class NavigationStepRecord(BaseModel):
    step_id: int
    timestamp: str
    page_url: str
    page_title: str
    observed_screen_type: str
    candidate_count: int
    candidate_summary: List[Dict[str, Any]] = Field(default_factory=list)
    selected_action: NavigationAction
    ai_decision: AIDecisionRecord
    execution_success: bool
    screenshot_path: Optional[str] = None
    state_change_summary: str = ""


class ScreenClassification(str, Enum):
    CHAT_ACTIVE = "CHAT_ACTIVE"
    CHAT_AVAILABLE = "CHAT_AVAILABLE"
    LOGIN_WALL = "LOGIN_WALL"
    PORTAL_DASHBOARD = "PORTAL_DASHBOARD"
    UNRELATED_PAGE = "UNRELATED_PAGE"
    CAPTCHA = "CAPTCHA"
    ERROR = "ERROR"
    UNCLEAR = "UNCLEAR"


class ChatReadinessState(str, Enum):
    READY = "READY"
    NOT_READY = "NOT_READY"
    UNCLEAR = "UNCLEAR"


class NavigationReadinessDecision(BaseModel):
    """
    LLM-first semantic navigation and page readiness contract (Phase 4B).
    Decides screen classification, chatbot readiness, and recommended action
    directly from page observation without NLP keyword heuristics.
    """
    screen_classification: ScreenClassification = Field(
        default=ScreenClassification.UNCLEAR,
        description="Semantic classification of visible screen/page",
    )
    chat_readiness: ChatReadinessState = Field(
        default=ChatReadinessState.UNCLEAR,
        description="Whether chatbot is ready, not ready, or unclear",
    )
    candidate_element_refs: List[str] = Field(
        default_factory=list,
        description="Element IDs or selector hints recognized on page by LLM",
    )
    selected_element_id: Optional[str] = Field(
        default=None,
        description="Element ID chosen for interaction",
    )
    recommended_action: str = Field(
        default="control_reobserve",
        description="browser_click, browser_type, browser_close_overlay, browser_navigate, browser_wait, control_reobserve, control_escalate, finish_navigation",
    )
    input_text: Optional[str] = Field(
        default=None,
        description="Text to type if recommended_action is browser_type",
    )
    confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Confidence score (0.0 to 1.0)",
    )
    reasoning: str = Field(
        default="",
        description="Concise semantic rationale for page classification and recommended action",
    )

    def to_legacy_assessment(self) -> ChatbotReadinessAssessment:
        if self.screen_classification == ScreenClassification.CHAT_ACTIVE:
            status = ChatbotReadinessStatus.CHATBOT_READY
        elif self.screen_classification == ScreenClassification.CHAT_AVAILABLE:
            status = ChatbotReadinessStatus.CHATBOT_CANDIDATE
        elif self.chat_readiness == ChatReadinessState.READY:
            status = ChatbotReadinessStatus.CHATBOT_READY
        elif self.screen_classification == ScreenClassification.LOGIN_WALL:
            status = ChatbotReadinessStatus.NAVIGATION_BLOCKED
        elif self.screen_classification == ScreenClassification.UNRELATED_PAGE:
            status = ChatbotReadinessStatus.CHATBOT_NOT_FOUND
        else:
            status = ChatbotReadinessStatus.CHATBOT_NOT_READY

        return ChatbotReadinessAssessment(
            status=status,
            has_message_container=(status == ChatbotReadinessStatus.CHATBOT_READY),
            has_input_mechanism=(status == ChatbotReadinessStatus.CHATBOT_READY),
            has_send_mechanism=(status == ChatbotReadinessStatus.CHATBOT_READY),
            has_greeting_or_prompt=(status == ChatbotReadinessStatus.CHATBOT_READY),
            input_candidate_id=self.selected_element_id,
            reason=self.reasoning,
        )
