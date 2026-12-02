"""
External Target Harness Package — Milestone 13 Phase 9.
Generic orchestration harness for executing external target specifications.
"""
from backend.app.application.harness.external_harness import (
    ExternalTargetHarness,
    ExternalTargetExecutionResult,
    TargetCategory,
    generate_matrix_reports,
    generate_phase9b_reports,
)

__all__ = [
    "ExternalTargetHarness",
    "ExternalTargetExecutionResult",
    "TargetCategory",
    "generate_matrix_reports",
    "generate_phase9b_reports",
]
