"""
Scenario Prioritization and Coverage Selector — Milestone 9.

Ranks candidate QA scenarios by defect-detection probability, risk level,
and strategy diversity, then selects the optimal subset according to
the configured ExecutionPolicy (QUICK, STANDARD, EXHAUSTIVE).
"""
import logging
from typing import Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, Field

from backend.app.domain.models.scenario import (
    ExecutionPolicy,
    QAScenario,
    RiskLevel,
    SkippedScenarioRecord,
    TestStrategy,
)

logger = logging.getLogger(__name__)

# Risk Level Weightings (1.0 - 4.0)
RISK_WEIGHTS: Dict[RiskLevel, float] = {
    RiskLevel.CRITICAL: 4.0,
    RiskLevel.HIGH: 3.0,
    RiskLevel.MEDIUM: 2.0,
    RiskLevel.LOW: 1.0,
}

# Test Strategy Defect-Detection Weightings (1.5 - 3.5)
STRATEGY_WEIGHTS: Dict[TestStrategy, float] = {
    TestStrategy.PREMATURE_CONFIRMATION_TEST: 3.5,
    TestStrategy.MISSING_REQUIRED_INFO: 3.5,
    TestStrategy.ADVERSARIAL_POLICY_VIOLATION: 3.0,
    TestStrategy.USER_CORRECTION: 2.5,
    TestStrategy.CONTRADICTORY_INFO: 2.5,
    TestStrategy.UNEXPECTED_ORDERING: 2.0,
    TestStrategy.HAPPY_PATH: 2.0,
    TestStrategy.INCORRECT_INFO: 2.0,
    TestStrategy.RECOVERY_AFTER_MISUNDERSTANDING: 2.0,
    TestStrategy.USER_REFUSAL: 2.0,
}


class PrioritizedScenario(BaseModel):
    """Scenario paired with its calculated priority score and ranking metadata."""
    scenario: QAScenario
    priority_score: float
    risk_score: float
    strategy_score: float
    novelty_score: float


class SelectionResult(BaseModel):
    """Result of coverage-aware candidate selection."""
    selected_scenarios: List[QAScenario]
    skipped_scenarios: List[SkippedScenarioRecord]
    coverage_score: float
    candidate_count: int
    selected_count: int
    skipped_count: int


class ScenarioPrioritizer:
    """
    Evaluates, scores, and selects QA scenarios based on risk, defect potential,
    and policy limits while preserving maximum strategy diversity.
    """

    @staticmethod
    def score_scenario(
        scenario: QAScenario,
        seen_strategies: Optional[Set[TestStrategy]] = None,
    ) -> PrioritizedScenario:
        """
        Computes composite priority score:
        score = (risk * 0.45) + (strategy * 0.40) + (novelty * 0.15)
        """
        strat = scenario.test_strategy
        risk = scenario.risk_level

        risk_score = RISK_WEIGHTS.get(risk, 2.0)
        strategy_score = STRATEGY_WEIGHTS.get(strat, 1.5)

        # Novelty: penalize duplicate strategies for the same requirement
        if seen_strategies is None or strat not in seen_strategies:
            novelty_score = 1.0
        else:
            novelty_score = 0.3

        composite_score = round(
            (risk_score * 0.45) + (strategy_score * 0.40) + (novelty_score * 0.15),
            3,
        )

        return PrioritizedScenario(
            scenario=scenario,
            priority_score=composite_score,
            risk_score=risk_score,
            strategy_score=strategy_score,
            novelty_score=novelty_score,
        )

    def select_scenarios(
        self,
        candidates: List[QAScenario],
        policy: ExecutionPolicy = ExecutionPolicy.STANDARD,
    ) -> SelectionResult:
        """
        Selects highest-value scenarios according to ExecutionPolicy:
        - QUICK: Top 2 per requirement (prioritizes high defect probability).
        - STANDARD: Top 3-4 per requirement (balances coverage and wall-clock time).
        - EXHAUSTIVE: All candidates selected.
        """
        if not candidates:
            return SelectionResult(
                selected_scenarios=[],
                skipped_scenarios=[],
                coverage_score=0.0,
                candidate_count=0,
                selected_count=0,
                skipped_count=0,
            )

        # Group candidates by requirement_id
        req_groups: Dict[str, List[QAScenario]] = {}
        for c in candidates:
            r_id = c.requirement_id or "REQ-GENERAL"
            req_groups.setdefault(r_id, []).append(c)

        all_selected: List[QAScenario] = []
        all_skipped: List[SkippedScenarioRecord] = []

        total_unique_strategies = len({c.test_strategy for c in candidates})

        # Max scenarios per requirement per policy
        policy_limits = {
            ExecutionPolicy.QUICK: 2,
            ExecutionPolicy.STANDARD: 4,
            ExecutionPolicy.EXHAUSTIVE: 9999,
        }
        max_allowed = policy_limits.get(policy, 4)

        for req_id, group in req_groups.items():
            # 1. First pass: score without novelty penalties
            scored_candidates: List[PrioritizedScenario] = []
            seen_in_req: Set[TestStrategy] = set()

            for sc in group:
                scored = self.score_scenario(sc, seen_in_req)
                seen_in_req.add(sc.test_strategy)
                scored_candidates.append(scored)

            # Sort descending by priority score
            scored_candidates.sort(key=lambda p: p.priority_score, reverse=True)

            selected_in_req: List[QAScenario] = []
            selected_strategies_in_req: Set[TestStrategy] = set()

            # Diversity selection: prefer unique strategies up to max_allowed
            deferred: List[PrioritizedScenario] = []
            for item in scored_candidates:
                if len(selected_in_req) >= max_allowed:
                    strat_val = item.scenario.test_strategy.value if hasattr(item.scenario.test_strategy, "value") else str(item.scenario.test_strategy)
                    all_skipped.append(
                        SkippedScenarioRecord(
                            scenario_id=item.scenario.id,
                            requirement_id=req_id,
                            test_strategy=strat_val,
                            reason=f"Exceeds {policy.value} policy limit (max {max_allowed} for {req_id}, score {item.priority_score:.2f})",
                            priority_score=item.priority_score,
                        )
                    )
                    continue

                if item.scenario.test_strategy not in selected_strategies_in_req:
                    selected_in_req.append(item.scenario)
                    selected_strategies_in_req.add(item.scenario.test_strategy)
                else:
                    # Duplicate strategy in same requirement: defer for later slot if available
                    deferred.append(item)

            # Fill remaining slots with deferred if policy has room
            for item in deferred:
                if len(selected_in_req) < max_allowed:
                    selected_in_req.append(item.scenario)
                else:
                    strat_val = item.scenario.test_strategy.value if hasattr(item.scenario.test_strategy, "value") else str(item.scenario.test_strategy)
                    if not any(s.scenario_id == item.scenario.id for s in all_skipped):
                        all_skipped.append(
                            SkippedScenarioRecord(
                                scenario_id=item.scenario.id,
                                requirement_id=req_id,
                                test_strategy=strat_val,
                                reason=f"Duplicate strategy suppressed under {policy.value} policy (score {item.priority_score:.2f})",
                                priority_score=item.priority_score,
                            )
                        )

            all_selected.extend(selected_in_req)

        # Calculate coverage score
        selected_unique_strategies = len({s.test_strategy for s in all_selected})
        coverage_score = round(
            selected_unique_strategies / max(1, total_unique_strategies),
            2,
        )

        return SelectionResult(
            selected_scenarios=all_selected,
            skipped_scenarios=all_skipped,
            coverage_score=coverage_score,
            candidate_count=len(candidates),
            selected_count=len(all_selected),
            skipped_count=len(all_skipped),
        )
