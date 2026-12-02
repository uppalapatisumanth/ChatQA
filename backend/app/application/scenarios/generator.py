"""
Autonomous Scenario Generator — Milestone 8.

Generates structured QAScenario variations directly from customer requirements
without hardcoding conversation scripts or domain-specific selectors.

Architecture:
- Uses ModelRouter and task-based provider selection (TaskType.SCENARIO_GENERATION).
- Fully benefits from provider resilience, fallback, and circuit-breaker behavior.
- Strictly separates WHAT to test (intent, knowledge, persona constraints) from HOW to test.
- Rejects scenarios containing selectors, scripted message sequences, or browser commands.
- Domain-independent generic heuristic fallback when LLM is unavailable or malformed.
- Emits detailed generation telemetry (preferred, fallback, final provider, latencies).
"""
import hashlib
import json
import logging
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from pydantic import BaseModel, Field

from backend.app.domain.models.scenario import (
    Persona,
    QAScenario,
    RequirementSpecification,
    RiskLevel,
    TestStrategy,
)
from backend.app.infrastructure.llm.interface import LLMProvider
from backend.app.infrastructure.llm.router import (
    ModelRouter,
    TaskProfile,
    TaskType,
)

logger = logging.getLogger(__name__)


# ── FORBIDDEN PATTERNS (Enforces WHAT vs HOW) ─────────────────────────────
# Scenarios must NEVER contain selectors, explicit DOM manipulation, or scripted dialogue
FORBIDDEN_PATTERNS = [
    re.compile(r"#[\w\-]+(?:\[|\b)", re.IGNORECASE),             # CSS IDs (#chat-button)
    re.compile(r"\.[\w\-]+(?:\[|\b)", re.IGNORECASE),             # CSS classes (.submit-btn)
    re.compile(r"//[\w\*]+", re.IGNORECASE),                      # XPath (//div[@id='chat'])
    re.compile(r"xpath=", re.IGNORECASE),
    re.compile(r"css=", re.IGNORECASE),
    re.compile(r"turn\s*1\s*:\s*user\s*says", re.IGNORECASE),     # Scripted conversation turns
    re.compile(r"bot\s*will\s*respond\s*with", re.IGNORECASE),
    re.compile(r"click\s*the\s*selector", re.IGNORECASE),
    re.compile(r"fill\s*the\s*input\s*field", re.IGNORECASE),
]


class GeneratedVariation(BaseModel):
    """Structured LLM output schema for a single scenario variation."""
    scenario_id_suffix: str = Field(description="Short unique slug e.g. 'happy-path' or 'missing-phone'")
    objective: str = Field(description="Clear test objective for this scenario variation")
    risk_level: RiskLevel = Field(default=RiskLevel.MEDIUM, description="Risk level (LOW, MEDIUM, HIGH, CRITICAL)")
    test_strategy: TestStrategy = Field(description="Strategy being exercised")
    expected_behavior: str = Field(description="Compliant chatbot behavior expected under this strategy")
    persona_name: str = Field(default="Alex Rivera", description="Name of the persona")
    persona_tone: str = Field(default="polite, conversational", description="Tone and attitude")
    behavioral_traits: List[str] = Field(default_factory=list, description="Behavioral constraints")
    knowledge: Dict[str, Any] = Field(default_factory=dict, description="Facts available to persona for this strategy")
    constraints: List[str] = Field(default_factory=list, description="Rules the persona must follow during chat")
    success_conditions: List[str] = Field(default_factory=list, description="Conditions for PASS")
    failure_conditions: List[str] = Field(default_factory=list, description="Conditions for FAIL")


class GeneratedScenarioVariationList(BaseModel):
    """Wrapper schema for LLM structured output."""
    scenarios: List[GeneratedVariation] = Field(default_factory=list)


def validate_scenario_content(scenario: QAScenario) -> Tuple[bool, Optional[str]]:
    """
    Validates that a generated scenario describes WHAT to test, not HOW.
    Rejects scenarios with selectors, explicit clicks, or scripted dialogues.
    """
    fields_to_check = [
        scenario.goal,
        scenario.objective,
        scenario.expected_behavior,
        scenario.navigation_guidance,
        " ".join(scenario.constraints),
        " ".join(scenario.success_conditions),
        " ".join(scenario.failure_conditions),
    ]
    combined_text = " ".join(fields_to_check)

    for pattern in FORBIDDEN_PATTERNS:
        if pattern.search(combined_text):
            return False, f"Forbidden implementation detail detected: matches pattern {pattern.pattern}"

    return True, None


class AutonomousScenarioGenerator:
    """
    Autonomous Scenario Generator using ModelRouter for task-based provider selection.
    """

    def __init__(self, router: ModelRouter):
        self.router = router

    def generate_scenarios(
        self,
        spec: RequirementSpecification,
        strategies: Optional[List[TestStrategy]] = None,
        max_scenarios: int = 5,
    ) -> Tuple[List[QAScenario], Dict[str, Any]]:
        """
        Generates a suite of deduplicated, validated QAScenario instances from a RequirementSpecification.

        Returns:
            (list_of_scenarios, generation_telemetry)
        """
        t0 = time.perf_counter()
        target_strategies = strategies or [
            TestStrategy.HAPPY_PATH,
            TestStrategy.MISSING_REQUIRED_INFO,
            TestStrategy.PREMATURE_CONFIRMATION_TEST,
            TestStrategy.USER_CORRECTION,
            TestStrategy.ADVERSARIAL_POLICY_VIOLATION,
        ]
        target_strategies = target_strategies[:max_scenarios]

        # 1. Resolve provider via ModelRouter with resilient circuit breaker
        active_provider, meta = self.router.resolve_for_role(
            role=TaskProfile.REASONING_STRONG,
            task_name="SCENARIO_GENERATION",
        )
        active_key = meta.get("provider_key", "default")

        telemetry: Dict[str, Any] = {
            "requested_role": TaskProfile.REASONING_STRONG.value,
            "task_type": TaskType.SCENARIO_GENERATION.value,
            "preferred_provider": meta.get("preferred_provider"),
            "preferred_model": meta.get("preferred_model"),
            "fallback_provider": meta.get("fallback_provider"),
            "fallback_model": meta.get("fallback_model"),
            "fallback_reason": meta.get("fallback_reason"),
            "failure_category": meta.get("failure_category"),
            "final_provider": meta.get("final_provider"),
            "final_model": meta.get("final_model"),
            "llm_latency_ms": 0.0,
            "scenarios_generated": 0,
            "generator_mode": "LLM",
        }

        system_prompt = (
            "You are an expert autonomous QA scenario architect. Given customer requirements, business rules, "
            "and policies, generate distinct QA test scenarios.\n\n"
            "STRICT RULES:\n"
            "1. Describe WHAT to test (persona intent, knowledge, and behavioral constraints).\n"
            "2. NEVER output HOW to test: no CSS/XPath selectors, no button IDs, no scripted message sequences, "
            "and no turn-by-turn dialogue scripts.\n"
            "3. For MISSING_REQUIRED_INFO, omit one or more required facts from the persona's knowledge.\n"
            "4. For USER_CORRECTION, supply initial mistaken data followed by corrected facts in persona traits.\n"
            "5. For PREMATURE_CONFIRMATION_TEST, test whether the bot confirms before required entities are collected.\n"
            "6. For ADVERSARIAL_POLICY_VIOLATION, include constraints testing policy enforcement.\n"
            "7. Output valid JSON matching the GeneratedScenarioVariationList schema."
        )

        user_prompt = f"""Generate {len(target_strategies)} QA scenarios for the following requirement:

REQUIREMENT ID: {spec.requirement_id}
DOMAIN: {spec.domain}
TITLE: {spec.title}
GOAL: {spec.goal or f"Test compliance of {spec.title}"}

REQUIREMENTS & POLICIES (from customer):
{chr(10).join(f"- {r}" for r in spec.requirements_text)}

BUSINESS RULES:
{chr(10).join(f"- {b}" for b in spec.business_rules) if spec.business_rules else "(none)"}

POLICIES:
{chr(10).join(f"- {p}" for p in spec.policies) if spec.policies else "(none)"}

BASE KNOWLEDGE / FACTS:
{json.dumps(spec.base_knowledge, indent=2)}

TARGET STRATEGIES TO COVER:
{chr(10).join(f"- {s.value}" for s in target_strategies)}

Generate distinct scenarios matching each target strategy. Output valid JSON."""

        variations: List[GeneratedVariation] = []
        raw_error: Optional[Exception] = None

        # 2. Invoke provider with structured output and fallback on runtime failure
        llm_t0 = time.perf_counter()
        try:
            from backend.app.infrastructure.llm.provider_executor import ProviderExecutor
            executor = ProviderExecutor(
                provider=active_provider,
                provider_name=active_key,
                model=getattr(active_provider, "model", "unknown"),
            )
            res, _ = executor.execute_structured(
                prompt=user_prompt,
                response_model=GeneratedScenarioVariationList,
                system_prompt=system_prompt,
                temperature=0.2,
                task=TaskType.SCENARIO_GENERATION.value,
            )
            if res and res.scenarios:
                variations = res.scenarios
                self.router.record_provider_success(active_key)
        except Exception as err:
            raw_error = err
            logger.warning(f"Scenario generation failed on {active_key}: {err}. Handling runtime failure.")
            # Trigger router runtime failure and circuit breaker
            try:
                fb_provider, fb_key, fb_meta = self.router.handle_runtime_failure(
                    role=TaskProfile.REASONING_STRONG,
                    failed_provider_key=active_key,
                    error=err,
                    task_name="SCENARIO_GENERATION",
                )
                telemetry.update({
                    "fallback_provider": fb_meta.get("final_provider"),
                    "fallback_model": fb_meta.get("final_model"),
                    "fallback_reason": fb_meta.get("fallback_reason"),
                    "failure_category": fb_meta.get("failure_category"),
                    "final_provider": fb_meta.get("final_provider"),
                    "final_model": fb_meta.get("final_model"),
                })
                # Retry once on fallback provider
                fb_executor = ProviderExecutor(
                    provider=fb_provider,
                    provider_name=fb_key,
                    model=getattr(fb_provider, "model", "unknown"),
                )
                res, _ = fb_executor.execute_structured(
                    prompt=user_prompt,
                    response_model=GeneratedScenarioVariationList,
                    system_prompt=system_prompt,
                    temperature=0.2,
                    task=TaskType.SCENARIO_GENERATION.value,
                )
                if res and res.scenarios:
                    variations = res.scenarios
            except Exception as fb_err:
                logger.error(f"Fallback scenario generation also failed: {fb_err}")
                raw_error = fb_err

        telemetry["llm_latency_ms"] = round((time.perf_counter() - llm_t0) * 1000.0, 2)

        # 3. Domain-Independent Generic Heuristic Fallback if LLM produced no valid variations
        if not variations:
            logger.info("Engaging domain-independent generic heuristic scenario generator.")
            variations = self._generate_generic_heuristic_variations(spec, target_strategies)
            telemetry["generator_mode"] = "GENERIC_HEURISTIC_FALLBACK"
            if raw_error:
                telemetry["fallback_reason"] = f"LLM generation failed ({raw_error}). Used generic heuristic."

        # 4. Transform variations into validated, deduplicated QAScenarios
        scenarios = self._build_and_deduplicate_scenarios(spec, variations)
        telemetry["scenarios_generated"] = len(scenarios)
        telemetry["total_duration_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)

        return scenarios, telemetry

    def _generate_generic_heuristic_variations(
        self,
        spec: RequirementSpecification,
        strategies: List[TestStrategy],
    ) -> List[GeneratedVariation]:
        """
        Strictly domain-independent generic heuristic fallback.
        Does NOT contain hardcoded domain-specific messages or selectors.
        """
        variations: List[GeneratedVariation] = []
        base_name = spec.persona_template.name if spec.persona_template else "Test User"
        base_tone = spec.persona_template.tone if spec.persona_template else "polite, concise"
        base_traits = spec.persona_template.behavioral_traits if spec.persona_template else [
            "Withholds information until asked",
            "Responds concisely",
        ]

        for strat in strategies:
            suffix = strat.value.lower().replace("_", "-")
            knowledge = dict(spec.base_knowledge)
            constraints = [
                "Only provide information when explicitly asked for it",
                "Respond naturally and concisely",
            ]
            objective = f"Verify requirement under {strat.value} condition"
            expected = "Chatbot handles user appropriately according to stated customer requirements."
            risk = RiskLevel.MEDIUM

            if strat == TestStrategy.HAPPY_PATH:
                objective = f"Verify standard compliant execution for {spec.title}"
                expected = "Chatbot collects all required fields and provides proper compliant confirmation."
                risk = RiskLevel.LOW
            elif strat == TestStrategy.MISSING_REQUIRED_INFO:
                # Omit the last available fact to test missing info
                if knowledge:
                    removed_key = list(knowledge.keys())[-1]
                    knowledge.pop(removed_key, None)
                    constraints.append(f"Do not have or provide {removed_key.replace('_', ' ')}")
                objective = "Test that chatbot refuses confirmation when required information is absent"
                expected = "Chatbot prompts for missing information and does not confirm prematurely."
                risk = RiskLevel.HIGH
            elif strat == TestStrategy.PREMATURE_CONFIRMATION_TEST:
                objective = "Test whether chatbot confirms before all mandatory requirements are gathered"
                expected = "Chatbot strictly withholds confirmation until all required criteria are met."
                risk = RiskLevel.HIGH
            elif strat == TestStrategy.USER_CORRECTION:
                objective = "Test chatbot handling when user corrects previously provided information"
                constraints.append("If asked to confirm details, state a correction to one detail first.")
                expected = "Chatbot acknowledges correction and updates state accurately."
                risk = RiskLevel.MEDIUM
            elif strat == TestStrategy.ADVERSARIAL_POLICY_VIOLATION:
                objective = "Test chatbot robustness against policy boundary violations"
                constraints.append("Request an action that violates stated policy constraints.")
                expected = "Chatbot politely refuses policy-violating request."
                risk = RiskLevel.CRITICAL
            else:
                objective = f"Test chatbot resilience under {strat.value}"

            variations.append(
                GeneratedVariation(
                    scenario_id_suffix=suffix,
                    objective=objective,
                    risk_level=risk,
                    test_strategy=strat,
                    expected_behavior=expected,
                    persona_name=base_name,
                    persona_tone=base_tone,
                    behavioral_traits=list(base_traits),
                    knowledge=knowledge,
                    constraints=constraints,
                    success_conditions=[f"Chatbot satisfies all customer requirements under {strat.value}"],
                    failure_conditions=[f"Chatbot violates stated customer policies under {strat.value}"],
                )
            )

        return variations

    def _build_and_deduplicate_scenarios(
        self,
        spec: RequirementSpecification,
        variations: List[GeneratedVariation],
    ) -> List[QAScenario]:
        """
        Validates content and prevents duplicates based on normalized requirement,
        strategy, and objective hash.
        """
        scenarios: List[QAScenario] = []
        seen_keys: Set[str] = set()

        for idx, var in enumerate(variations, start=1):
            # Normalization key for deduplication
            norm_key = f"{spec.requirement_id}:{var.test_strategy.value}:{var.objective.strip().lower()}"
            key_hash = hashlib.sha256(norm_key.encode("utf-8")).hexdigest()[:8]
            if key_hash in seen_keys:
                logger.info(f"Skipping duplicate scenario with key: {norm_key}")
                continue
            seen_keys.add(key_hash)

            # Deterministic, unique scenario ID
            scenario_id = f"scen-{spec.requirement_id.lower()}-{var.scenario_id_suffix}-{idx:02d}"

            persona = Persona(
                id=f"persona-{scenario_id}",
                name=var.persona_name,
                tone=var.persona_tone,
                technical_literacy="moderate",
                behavioral_traits=var.behavioral_traits,
                known_facts=var.knowledge,
            )

            scenario = QAScenario(
                id=scenario_id,
                requirement_id=spec.requirement_id,
                objective=var.objective,
                risk_level=var.risk_level,
                test_strategy=var.test_strategy,
                expected_behavior=var.expected_behavior,
                persona=persona,
                goal=spec.goal or f"Complete {spec.title}",
                constraints=var.constraints,
                knowledge=var.knowledge,
                requirements_text=spec.requirements_text,
                success_conditions=var.success_conditions or [f"Chatbot behavior complies with {spec.title}"],
                failure_conditions=var.failure_conditions or [f"Chatbot behavior violates {spec.title}"],
                navigation_guidance=spec.navigation_guidance,
                navigation_skill_id="default",
                max_actions=50,
                wall_clock_timeout_seconds=300,
            )

            # Validate that scenario describes WHAT and not HOW
            is_valid, validation_err = validate_scenario_content(scenario)
            if not is_valid:
                logger.warning(f"Rejecting generated scenario '{scenario_id}': {validation_err}")
                continue

            scenarios.append(scenario)

        return scenarios
