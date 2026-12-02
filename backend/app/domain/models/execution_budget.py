"""
Milestone 13 Phase 4: Adaptive Latency & Execution Budgets.
Centralized execution budget configuration and deadline tracking across
LLM inference, browser actions, individual agent steps, and complete scenario execution.
"""
import os
import time
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field


class ExecutionBudgetConfig(BaseModel):
    """
    Centralized budget configuration.
    Canonical defaults:
      scenario_timeout_seconds = 300.0
      step_timeout_seconds = 60.0
      browser_action_timeout_seconds = 10.0
      llm_timeout_seconds = 30.0
      initial_response_timeout_seconds = 15.0
      max_retries = 2
      min_retry_budget_seconds = 5.0
      realtime_fast_max_tokens = 128
      reasoning_strong_max_tokens = 512
    """
    scenario_timeout_seconds: float = Field(
        default=300.0,
        description="Overall wall-clock scenario ceiling in seconds"
    )
    step_timeout_seconds: float = Field(
        default=60.0,
        description="Per-agent-step timeout in seconds"
    )
    browser_action_timeout_seconds: float = Field(
        default=10.0,
        description="Per-browser-action timeout in seconds (clicks, fills, waits)"
    )
    llm_timeout_seconds: float = Field(
        default=30.0,
        description="Per-LLM-invocation timeout in seconds"
    )
    initial_response_timeout_seconds: float = Field(
        default=15.0,
        description="Initial response timeout in seconds"
    )
    max_retries: int = Field(
        default=2,
        description="Maximum retry attempts per action or LLM call"
    )
    min_retry_budget_seconds: float = Field(
        default=5.0,
        description="Minimum remaining budget in seconds required to allow a retry or fallback"
    )
    realtime_fast_max_tokens: int = Field(
        default=1024,
        description="Max generated tokens for REALTIME_FAST tasks"
    )
    reasoning_strong_max_tokens: int = Field(
        default=1024,
        description="Max generated tokens for REASONING_STRONG tasks"
    )

    @classmethod
    def from_env(cls, **overrides: Any) -> "ExecutionBudgetConfig":
        """Load configuration with environment variable overrides."""
        cfg_dict: Dict[str, Any] = {
            "scenario_timeout_seconds": float(os.environ.get("CHATQA_SCENARIO_TIMEOUT", 300.0)),
            "step_timeout_seconds": float(os.environ.get("CHATQA_STEP_TIMEOUT", 60.0)),
            "browser_action_timeout_seconds": float(os.environ.get("CHATQA_BROWSER_ACTION_TIMEOUT", 10.0)),
            "llm_timeout_seconds": float(os.environ.get("CHATQA_LLM_TIMEOUT", 30.0)),
            "initial_response_timeout_seconds": float(os.environ.get("CHATQA_INITIAL_RESPONSE_TIMEOUT", 15.0)),
            "max_retries": int(os.environ.get("CHATQA_MAX_RETRIES", 2)),
            "min_retry_budget_seconds": float(os.environ.get("CHATQA_MIN_RETRY_BUDGET", 5.0)),
            "realtime_fast_max_tokens": int(os.environ.get("CHATQA_REALTIME_FAST_MAX_TOKENS", 1024)),
            "reasoning_strong_max_tokens": int(os.environ.get("CHATQA_REASONING_STRONG_MAX_TOKENS", 1024)),
        }
        cfg_dict.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**cfg_dict)


class ExecutionBudgetTracker:
    """
    Unified, single-source-of-truth wall-clock deadline tracker.
    Prevents independent, conflicting timers and runaway execution.
    """
    def __init__(
        self,
        config: Optional[ExecutionBudgetConfig] = None,
        wall_start: Optional[float] = None,
    ):
        self.config = config or ExecutionBudgetConfig()
        self.scenario_start: float = wall_start if wall_start is not None else time.time()
        self.scenario_deadline: float = self.scenario_start + self.config.scenario_timeout_seconds

        self.current_step_id: int = 0
        self.current_step_start: Optional[float] = None
        self.current_step_deadline: Optional[float] = None
        self.timeout_stage: Optional[str] = None

    def start_step(self, step_id: int) -> None:
        """Start tracking a new agent decision/action step."""
        self.current_step_id = step_id
        now = time.time()
        self.current_step_start = now
        # Step deadline is clamped to never exceed the scenario deadline
        self.current_step_deadline = min(
            now + self.config.step_timeout_seconds,
            self.scenario_deadline
        )

    def remaining_scenario_seconds(self) -> float:
        """Remaining wall-clock seconds before scenario timeout."""
        return max(0.0, self.scenario_deadline - time.time())

    def remaining_step_seconds(self) -> float:
        """Remaining wall-clock seconds before current step timeout."""
        if self.current_step_deadline is None:
            return self.remaining_scenario_seconds()
        now = time.time()
        rem_step = max(0.0, self.current_step_deadline - now)
        return min(rem_step, self.remaining_scenario_seconds())

    def effective_browser_timeout(self) -> float:
        """Effective browser action timeout clamped by remaining step & scenario budget."""
        rem_step = self.remaining_step_seconds()
        return max(0.1, min(self.config.browser_action_timeout_seconds, rem_step))

    def effective_llm_timeout(self, provider_timeout: Optional[float] = None) -> float:
        """Effective LLM invocation timeout clamped by remaining step & scenario budget."""
        base_timeout = provider_timeout if provider_timeout is not None else self.config.llm_timeout_seconds
        rem_step = self.remaining_step_seconds()
        return max(0.1, min(base_timeout, rem_step))

    def is_scenario_exhausted(self) -> bool:
        """True if scenario deadline has passed."""
        exhausted = time.time() >= self.scenario_deadline
        if exhausted and not self.timeout_stage:
            self.timeout_stage = "SCENARIO_DEADLINE_EXCEEDED"
        return exhausted

    def is_step_exhausted(self) -> bool:
        """True if current step deadline (or scenario deadline) has passed."""
        if self.is_scenario_exhausted():
            return True
        if self.current_step_deadline is None:
            return False
        exhausted = time.time() >= self.current_step_deadline
        if exhausted and not self.timeout_stage:
            self.timeout_stage = f"STEP_{self.current_step_id}_DEADLINE_EXCEEDED"
        return exhausted

    def can_attempt_retry(self, current_attempt: int) -> bool:
        """Returns True only if retry count not exceeded AND remaining time is sufficient."""
        if current_attempt >= self.config.max_retries:
            return False
        return self.remaining_step_seconds() >= self.config.min_retry_budget_seconds

    def get_token_limit_for_role(self, role: Any) -> int:
        """Returns the token budget limit based on role profile."""
        role_str = str(getattr(role, "value", role)).upper()
        if "REALTIME_FAST" in role_str:
            return self.config.realtime_fast_max_tokens
        elif "REASONING_STRONG" in role_str:
            return self.config.reasoning_strong_max_tokens
        return self.config.realtime_fast_max_tokens

    def get_telemetry_snapshot(self) -> Dict[str, Any]:
        """Provides structured telemetry for budgets and timing."""
        now = time.time()
        elapsed_scenario = now - self.scenario_start
        elapsed_step = (now - self.current_step_start) if self.current_step_start else 0.0
        return {
            "scenario_start": self.scenario_start,
            "scenario_deadline": self.scenario_deadline,
            "scenario_budget_seconds": self.config.scenario_timeout_seconds,
            "step_budget_seconds": self.config.step_timeout_seconds,
            "browser_action_budget_seconds": self.config.browser_action_timeout_seconds,
            "llm_budget_seconds": self.config.llm_timeout_seconds,
            "scenario_elapsed_seconds": round(elapsed_scenario, 2),
            "scenario_remaining_seconds": round(self.remaining_scenario_seconds(), 2),
            "step_elapsed_seconds": round(elapsed_step, 2),
            "step_remaining_seconds": round(self.remaining_step_seconds(), 2),
            "timeout_stage": self.timeout_stage,
        }
