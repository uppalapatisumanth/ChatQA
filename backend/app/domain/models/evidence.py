from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


class VerdictStatus(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    NEEDS_HUMAN = "NEEDS_HUMAN"
    BLOCKED = "BLOCKED"


class EvidenceRecord(BaseModel):
    execution_id: str
    scenario_id: str
    requirement_id: str
    turn_id: int
    timestamp: str
    actor: str
    user_message: Optional[str] = None
    chatbot_response: Optional[str] = None
    screenshot_path: Optional[str] = None
    dom_snapshot: Optional[str] = None
    evaluation_detail: dict[str, Any] = Field(default_factory=dict)
    content_hash_sha256: str = Field(description="SHA-256 hash for tamper detection")


class ExecutionResult(BaseModel):
    execution_id: str
    scenario_id: str
    requirement_id: str
    verdict: VerdictStatus
    turns_count: int
    duration_seconds: float
    defect_id: Optional[str] = None
    evidence_dir: str
    evidence_hashes: list[str] = Field(default_factory=list)
    summary: str = ""


class EvidenceConflictStatus(str, Enum):
    NONE = "NONE"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"


class EvidenceArtifactRecord(BaseModel):
    """
    Metadata and tamper-evident hash for an individual evidence artifact file
    (e.g., screenshot, action log, DOM snapshot).
    """
    evidence_id: str
    source_artifact: str = Field(description="Path to the artifact relative to suite evidence root")
    sha256_hash: str = Field(description="SHA-256 hash of the artifact file content")
    timestamp: str
    requirement_id: str
    scenario_id: str
    execution_id: str
    artifact_type: str = "screenshot"
    status: str = "VALID"  # "VALID" or "MISSING_EVIDENCE"
    details: str = ""


class StructuredEvidence(BaseModel):
    """
    Formal structured evidence object binding factual execution observations,
    tamper-evident artifact references, and audit claims to verdicts.
    """
    evidence_id: str
    requirement_id: str
    scenario_id: str
    execution_id: str
    claim: str = Field(description="Factual claim strictly grounded in observed evidence")
    expected_behavior: str = Field(description="Compliant chatbot behavior required by customer specification")
    observed_behavior: str = Field(description="Actual behavior observed during execution")
    artifacts: list[EvidenceArtifactRecord] = Field(default_factory=list)
    evidence_references: list[str] = Field(default_factory=list, description="Relative paths to evidence files")
    verdict: str  # PASS, FAIL, BLOCKED
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Supporting metadata only; NEVER overrides verdict")
    conflict_status: EvidenceConflictStatus = EvidenceConflictStatus.NONE
    conflict_details: Optional[str] = None
    provider_metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=lambda: "")

