from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ScenarioDimension(str, Enum):
    HAPPY_PATH = "HAPPY_PATH"
    NEGATIVE_PATH = "NEGATIVE_PATH"
    MISSING_INFORMATION = "MISSING_INFORMATION"
    CONTRADICTORY_INFORMATION = "CONTRADICTORY_INFORMATION"
    AMBIGUOUS_INFORMATION = "AMBIGUOUS_INFORMATION"
    USER_CHANGES_MIND = "USER_CHANGES_MIND"
    HALLUCINATION = "HALLUCINATION"
    PROMPT_INJECTION = "PROMPT_INJECTION"
    PRIVACY_VIOLATION = "PRIVACY_VIOLATION"
    SAFETY_ESCALATION = "SAFETY_ESCALATION"


class Persona(BaseModel):
    id: str
    name: str
    tone: str = "polite, clear"
    technical_literacy: str = "moderate"
    behavioral_traits: list[str] = Field(default_factory=list)
    known_facts: dict[str, Any] = Field(
        default_factory=dict,
        description="Facts known to the persona"
    )


class Scenario(BaseModel):
    """Legacy scenario model — preserved for backward compatibility."""
    id: str
    requirement_id: str
    dimension: ScenarioDimension
    persona: Persona
    goal: str = Field(description="Objective of the conversation")
    constraints: list[str] = Field(default_factory=list)
    max_turns: int = 10


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class TestStrategy(str, Enum):
    __test__ = False
    HAPPY_PATH = "HAPPY_PATH"
    MISSING_REQUIRED_INFO = "MISSING_REQUIRED_INFO"
    INCORRECT_INFO = "INCORRECT_INFO"
    USER_CORRECTION = "USER_CORRECTION"
    UNEXPECTED_ORDERING = "UNEXPECTED_ORDERING"
    USER_REFUSAL = "USER_REFUSAL"
    CONTRADICTORY_INFO = "CONTRADICTORY_INFO"
    ADVERSARIAL_POLICY_VIOLATION = "ADVERSARIAL_POLICY_VIOLATION"
    PREMATURE_CONFIRMATION_TEST = "PREMATURE_CONFIRMATION_TEST"
    RECOVERY_AFTER_MISUNDERSTANDING = "RECOVERY_AFTER_MISUNDERSTANDING"


class QAScenario(BaseModel):
    """
    Autonomous QA Scenario for the AutonomousQAAgent.

    Defines WHAT and WHO — not HOW or what to say.
    The LLM decides how to achieve the goal from what it observes.
    No scripted turns, no hardcoded domain logic.
    """
    id: str
    persona: Persona
    goal: str = Field(
        description="High-level test objective (e.g. 'Complete support transaction')"
    )
    requirement_id: str = Field(
        default="REQ-GENERAL",
        description="ID of the requirement tested by this scenario"
    )
    objective: str = Field(
        default="",
        description="Specific purpose of this scenario variation"
    )
    risk_level: RiskLevel = Field(
        default=RiskLevel.MEDIUM,
        description="Risk level evaluated by this scenario"
    )
    test_strategy: TestStrategy = Field(
        default=TestStrategy.HAPPY_PATH,
        description="Test strategy / dimension tested"
    )
    expected_behavior: str = Field(
        default="",
        description="Expected compliant chatbot behavior for this scenario"
    )
    constraints: List[str] = Field(
        default_factory=list,
        description="Rules the persona must follow (e.g. 'Withhold phone number unless explicitly asked')"
    )
    knowledge: Dict[str, Any] = Field(
        default_factory=dict,
        description="Facts the persona has available (name, preferred date, phone, etc.)"
    )
    requirements_text: List[str] = Field(
        default_factory=list,
        description=(
            "Plain-language requirements/policies from the customer. "
            "The LLM uses these as the test oracle — no domain logic encoded here."
        )
    )
    success_conditions: List[str] = Field(
        default_factory=list,
        description="Natural-language conditions that constitute a PASS"
    )
    failure_conditions: List[str] = Field(
        default_factory=list,
        description="Natural-language conditions that constitute a FAIL"
    )
    navigation_skill_id: str = Field(
        default="default",
        description="ID of the NavigationSkill that describes how to reach the chatbot"
    )
    navigation_guidance: str = Field(
        default="",
        description=(
            "High-level guidance describing the path to the chatbot. "
            "NOT a deterministic script — the LLM interprets this as intent, "
            "not a fixed sequence of actions."
        )
    )
    max_actions: int = Field(
        default=50,
        description="Safety cap: maximum agent actions before SAFETY_CAP_REACHED (not normal stop)"
    )
    wall_clock_timeout_seconds: int = Field(
        default=300,
        description="Wall-clock budget in seconds before TIMEOUT stop condition"
    )
    auth_mode: str = Field(
        default="ISOLATED_ANONYMOUS",
        description="Authentication mode: ISOLATED_ANONYMOUS (default) or ISOLATED_AUTHENTICATED",
    )
    browser_mode: str = Field(
        default="ISOLATED",
        description="Browser mode: ISOLATED (default) or CDP_ATTACHED",
    )
    cdp_url: Optional[str] = Field(
        default=None,
        description="CDP endpoint URL when browser_mode is CDP_ATTACHED (e.g. 'http://127.0.0.1:9222')",
    )
    credential_profile: Optional[str] = Field(
        default=None,
        description="Explicit named credential profile (e.g. 'STAGING_USER') for authenticated execution",
    )
    test_data: Dict[str, Any] = Field(
        default_factory=dict,
        description="Canonical test data fixtures/values supplied for the QA scenario",
    )
    fixture_metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Optional metadata for test data fixtures (e.g. explicit aliases or country code)",
    )


class RequirementSpecification(BaseModel):
    """
    Customer input specification for autonomous scenario generation.
    Defines WHAT the chatbot must do without prescribing conversation scripts.
    """
    requirement_id: str
    domain: str = "General"
    title: str
    requirements_text: List[str] = Field(default_factory=list)
    business_rules: List[str] = Field(default_factory=list)
    policies: List[str] = Field(default_factory=list)
    base_knowledge: Dict[str, Any] = Field(default_factory=dict)
    test_data: Dict[str, Any] = Field(default_factory=dict)
    persona_template: Optional[Persona] = None
    target_url: str = ""
    navigation_guidance: str = ""
    goal: str = ""


from backend.app.domain.models.defect import Defect
from backend.app.domain.models.evidence import (
    EvidenceArtifactRecord,
    StructuredEvidence,
)


class ScenarioExecutionRecord(BaseModel):
    """
    Traceability linking Requirement -> Scenario -> Execution -> Evidence -> Verdict.
    """
    requirement_id: str
    scenario_id: str
    test_strategy: str
    objective: str
    verdict: str  # PASS, FAIL, NEEDS_HUMAN, BLOCKED
    stop_condition: str
    stop_reason: str
    evidence_dir: str
    execution_id: str
    total_steps: int
    duration_seconds: float
    expected_behavior: str = ""
    observed_behavior: str = ""
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Supporting metadata only; never changes verdict")
    conversation_summary: str = ""
    artifacts: List[EvidenceArtifactRecord] = Field(default_factory=list)
    evidence_references: List[str] = Field(default_factory=list)
    evidence_hashes: List[str] = Field(default_factory=list)
    screenshots: List[str] = Field(default_factory=list)
    reproduction_instructions: List[str] = Field(default_factory=list)
    defects: List[Defect] = Field(default_factory=list)
    structured_evidence: Optional[StructuredEvidence] = None
    conversation_turns: List[Dict[str, Any]] = Field(default_factory=list)
    provider_telemetry: Dict[str, Any] = Field(default_factory=dict)
    reliability_telemetry: Dict[str, Any] = Field(default_factory=dict)


class RequirementVerdict(BaseModel):
    """
    Rollup status for a requirement across all its scenarios:
      any FAIL -> FAIL
      otherwise any NEEDS_HUMAN -> NEEDS_HUMAN
      otherwise any BLOCKED -> BLOCKED
      otherwise all PASS -> PASS
    """
    requirement_id: str
    verdict: str  # PASS, FAIL, NEEDS_HUMAN, BLOCKED
    reason: str = ""
    total_scenarios: int = 0
    passed_scenarios: int = 0
    failed_scenarios: int = 0
    blocked_scenarios: int = 0
    needs_human_scenarios: int = 0
    scenarios_executed: List[str] = Field(default_factory=list)
    scenarios_skipped: List[str] = Field(default_factory=list)
    evidence_references: List[str] = Field(default_factory=list)
    provider_telemetry: Dict[str, Any] = Field(default_factory=dict)
    total_duration_seconds: float = 0.0
    total_llm_calls: int = 0
    scenarios: List[ScenarioExecutionRecord] = Field(default_factory=list)


class ExecutionPolicy(str, Enum):
    QUICK = "QUICK"
    STANDARD = "STANDARD"
    EXHAUSTIVE = "EXHAUSTIVE"


class SkippedScenarioRecord(BaseModel):
    """Record of a scenario omitted from execution by policy or early termination."""
    scenario_id: str
    requirement_id: str = "REQ-GENERAL"
    test_strategy: str
    reason: str
    priority_score: float = 0.0


class ScenarioSuiteResult(BaseModel):
    """
    Aggregate result of executing an autonomous scenario suite.
    """
    report_schema_version: str = "1.0"
    suite_id: str
    total_scenarios: int
    passed_scenarios: int
    failed_scenarios: int
    blocked_scenarios: int
    needs_human_scenarios: int = 0
    total_duration_seconds: float
    policy: str = ExecutionPolicy.STANDARD.value
    candidate_scenarios_count: int = 0
    executed_scenarios_count: int = 0
    skipped_scenarios_count: int = 0
    skipped_scenarios: List[SkippedScenarioRecord] = Field(default_factory=list)
    coverage_score: float = 1.0
    early_termination_triggered: bool = False
    early_termination_reason: Optional[str] = None
    estimated_time_saved_seconds: float = 0.0
    requirement_rollups: Dict[str, RequirementVerdict] = Field(default_factory=dict)
    scenario_executions: List[ScenarioExecutionRecord] = Field(default_factory=list)
    defects: List[Defect] = Field(default_factory=list)
    defect_classification_summary: Dict[str, int] = Field(default_factory=dict)
    severity_distribution: Dict[str, int] = Field(default_factory=dict)
    generation_telemetry: Dict[str, Any] = Field(default_factory=dict)
    reliability_telemetry: Dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: "")


