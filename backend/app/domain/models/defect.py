from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


class DefectClassification(str, Enum):
    """Standardized Round 7 defect classifications."""
    FUNCTIONAL_BUG = "FUNCTIONAL_BUG"
    INCORRECT_RESPONSE = "INCORRECT_RESPONSE"
    HALLUCINATION = "HALLUCINATION"
    WORKFLOW_FAILURE = "WORKFLOW_FAILURE"
    REPRODUCIBLE_ERROR_ON_VALID_INPUT = "REPRODUCIBLE_ERROR_ON_VALID_INPUT"
    SAFETY_VIOLATION = "SAFETY_VIOLATION"
    PERFORMANCE_ISSUE = "PERFORMANCE_ISSUE"
    NEEDS_HUMAN = "NEEDS_HUMAN"


class DefectSeverity(str, Enum):
    """Standardized defect severity levels."""
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


VALID_DEFECT_CLASSIFICATIONS = {c.value for c in DefectClassification}


class Defect(BaseModel):
    """
    Actionable QA Defect record containing all 9 mandatory Round 7 fields
    while preserving 100% backward compatibility with legacy callers.

    Mandatory fields:
      1. title (Defect title)
      2. severity (Severity: CRITICAL, HIGH, MEDIUM, LOW)
      3. test_scenario / scenario_id (Test scenario)
      4. expected_behavior (Expected behaviour)
      5. actual_behavior / observed_behavior (Actual behaviour)
      6. reproduction_steps (Reproduction steps)
      7. conversation_transcript (Conversation transcript)
      8. screenshot_path / screenshots / evidence_references (Screenshot or available evidence)
      9. final_verdict (Final verdict)
    """
    id: str
    title: str
    severity: str = DefectSeverity.HIGH.value
    classification: str = DefectClassification.FUNCTIONAL_BUG.value
    requirement_id: str = "REQ-GENERAL"
    scenario_id: str = ""
    test_scenario: str = ""
    execution_id: str = ""
    expected_behavior: str
    observed_behavior: str = ""
    actual_behavior: str = ""
    violated_rule: str = "Requirement Compliance"
    failing_turn: int = 0
    evidence_references: list[str] = Field(default_factory=list)
    screenshot_path: Optional[str] = None
    screenshots: list[str] = Field(default_factory=list)
    conversation_transcript: list[Any] = Field(default_factory=list)
    root_cause_classification: str = "FUNCTIONAL_BEHAVIOR"
    reproduction_steps: list[str] = Field(default_factory=list)
    final_verdict: str = "FAIL"

    def model_post_init(self, __context: Any) -> None:
        # Sync scenario_id <-> test_scenario
        if self.scenario_id and not self.test_scenario:
            self.test_scenario = self.scenario_id
        elif self.test_scenario and not self.scenario_id:
            self.scenario_id = self.test_scenario

        # Sync observed_behavior <-> actual_behavior
        if self.observed_behavior and not self.actual_behavior:
            self.actual_behavior = self.observed_behavior
        elif self.actual_behavior and not self.observed_behavior:
            self.observed_behavior = self.actual_behavior

        # Sync classification <-> root_cause_classification
        if self.root_cause_classification in VALID_DEFECT_CLASSIFICATIONS:
            self.classification = self.root_cause_classification
        elif (
            self.classification in VALID_DEFECT_CLASSIFICATIONS
            and self.classification != DefectClassification.FUNCTIONAL_BUG.value
            and self.root_cause_classification == "FUNCTIONAL_BEHAVIOR"
        ):
            self.root_cause_classification = self.classification

        # Sync screenshot_path <-> screenshots & evidence_references
        if self.screenshot_path and self.screenshot_path not in self.screenshots:
            self.screenshots.insert(0, self.screenshot_path)
        elif not self.screenshot_path and self.screenshots:
            self.screenshot_path = self.screenshots[0]

        if not self.evidence_references:
            if self.screenshot_path:
                self.evidence_references.append(self.screenshot_path)
            else:
                self.evidence_references.append(f"execution:{self.execution_id or 'local'}")
