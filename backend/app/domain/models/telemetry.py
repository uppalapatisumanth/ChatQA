import datetime
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field


class PhaseTimingBreakdown(BaseModel):
    """Microsecond-precision phase timings for an autonomous agent decision cycle."""
    prompt_construction_ms: float = Field(default=0.0, description="Time constructing context & system prompt")
    inference_ms: float = Field(default=0.0, description="Time spent in provider HTTP/LLM inference")
    parsing_ms: float = Field(default=0.0, description="Time extracting JSON and regex bracket matching")
    validation_ms: float = Field(default=0.0, description="Pydantic schema validation time")
    browser_execution_ms: float = Field(default=0.0, description="Playwright browser action dispatch time")
    response_wait_ms: float = Field(default=0.0, description="Waiting for chatbot response in DOM")
    evidence_io_ms: float = Field(default=0.0, description="Asynchronous or synchronous evidence disk writes")


class LLMCallTelemetry(BaseModel):
    """
    Transparent, tamper-evident telemetry record for an LLM provider invocation.
    Captures exact wall-clock timing, token usage, and provenance.
    Never fabricates latency or usage.
    """
    request_start: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat(),
        description="ISO 8601 UTC timestamp of request initiation"
    )
    request_end: str = Field(
        default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat(),
        description="ISO 8601 UTC timestamp of response receipt"
    )
    latency_ms: float = Field(..., description="Accurate wall-clock latency in milliseconds")
    provider: str = Field(..., description="Name of LLM provider adapter")
    model: str = Field(..., description="Model identifier")
    task: str = Field(..., description="Task type or purpose of the invocation")
    task_profile: Optional[str] = Field(default=None, description="Task profile: REALTIME_FAST, REASONING_STRONG, etc.")
    success: bool = Field(default=True, description="Whether the request succeeded")
    fallback_used: bool = Field(default=False, description="Whether a fallback provider was used")
    fallback_provider: Optional[str] = Field(default=None, description="Name of fallback provider if used")
    fallback_chain: List[str] = Field(default_factory=list, description="Chain of providers attempted")
    input_tokens: Optional[int] = Field(default=None, description="Number of input prompt tokens")
    output_tokens: Optional[int] = Field(default=None, description="Number of output completion tokens")
    estimated_cost_usd: Optional[float] = Field(default=None, description="Estimated monetary cost in USD")
    error: Optional[str] = Field(default=None, description="Error message if failed")
    decision_summary: Optional[str] = Field(default=None, description="Summary of decision made")
    phase_timings: Optional[PhaseTimingBreakdown] = Field(default=None, description="Granular phase timings")
    requested_max_tokens: Optional[int] = Field(default=None, description="Configured token generation budget ceiling")
    timeout_s: Optional[float] = Field(default=None, description="Configured execution timeout for this invocation in seconds")
    remaining_budget_s: Optional[float] = Field(default=None, description="Remaining wall-clock scenario budget at call start")


class StructuredNavigationDecision(BaseModel):
    """Strict structured output schema for navigation decisions."""
    action: str = Field(..., description="Action to take: click, fill, wait, terminate")
    candidate_id: Optional[str] = Field(default=None, description="ID of chosen candidate element")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0")
    reason_summary: str = Field(..., description="Concise rationale for action")


class ExecutionPerformanceBreakdown(BaseModel):
    """Detailed timing breakdown across subsystems for an execution run."""
    navigation_time_s: float = Field(default=0.0, description="Time spent in autonomous navigation")
    discovery_time_s: float = Field(default=0.0, description="Time spent verifying chatbot readiness")
    llm_time_s: float = Field(default=0.0, description="Cumulative time spent waiting for LLM responses")
    browser_time_s: float = Field(default=0.0, description="Time spent waiting for browser actions and DOM rendering")
    total_execution_time_s: float = Field(default=0.0, description="Total wall-clock duration of run")
    total_llm_calls: int = Field(default=0, description="Total number of LLM invocations")
    deterministic_steps: int = Field(default=0, description="Steps resolved deterministically without LLM")
