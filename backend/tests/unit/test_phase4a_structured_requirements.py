"""
Phase 4A Unit Test Suite — LLM-First Structured Requirement Contracts.

Validates that:
1. Clear summary requirement is interpreted into structured contract (requires_summary_review=True).
2. Explicit confirmation requirement is interpreted into structured contract (requires_explicit_confirmation=True).
3. No-confirmation requirement correctly yields requires_summary_review=False and requires_explicit_confirmation=False.
4. Ambiguous requirement is flagged by LLM and execution halts deterministically with NEEDS_HUMAN (no silent guessing).
5. Multiple obligations (review + approval + finalization) are correctly captured in structured contract and derived obligations.
6. Unknown/hallucinated test-data references are deterministically detected and rejected.
7. Stable requirement IDs (REQ-1, REQ-2, REQ-3) and original requirement text are preserved.
8. Oracle evaluation context consumes structured requirement contracts.
9. Legacy RequirementObligationParser.parse is NOT called during normal execution.
"""
from typing import Any, Dict, List, Optional, Set, Tuple
import pytest
from unittest.mock import MagicMock, patch

from backend.app.application.agent.autonomous_qa_agent import (
    AutonomousQAAgent,
    CompactAgentAction,
    RequirementObligationParser,
    obligations_from_structured_requirements,
)
from backend.app.domain.models.agent_state import (
    AgentAction,
    AgentActionType,
    AgentState,
    ChatTurn,
    FactStatus,
    OracleEvaluationResult,
    ProceduralObligations,
    RequirementAuditItem,
    RequirementInterpretationResult,
    StopCondition,
    StructuredRequirement,
)
from backend.app.domain.models.scenario import (
    Persona,
    QAScenario,
    RiskLevel,
    TestStrategy,
)
from backend.app.infrastructure.llm.adapters.mock_adapter import MockProvider
from backend.app.infrastructure.target.page_observer import PageObserver
from backend.app.infrastructure.target.playwright_adapter import PlaywrightAdapter


# ---------------------------------------------------------------------------
# Fixtures and Helpers
# ---------------------------------------------------------------------------

def _make_agent(mock_provider: Optional[MockProvider] = None) -> AutonomousQAAgent:
    provider = mock_provider or MockProvider()
    playwright = MagicMock(spec=PlaywrightAdapter)
    observer = MagicMock(spec=PageObserver)
    agent = AutonomousQAAgent(
        provider=provider,
        playwright_adapter=playwright,
        page_observer=observer,
    )
    return agent


def _make_sample_scenario(
    requirements: List[str],
    test_data: Dict[str, Any],
    goal: str = "Test scenario",
) -> QAScenario:
    return QAScenario(
        id="phase4a-scen-01",
        persona=Persona(
            id="p-01",
            name="Alice Smith",
            tone="polite",
            behavioral_traits=["clear", "responsive"],
        ),
        goal=goal,
        constraints=["Only provide requested info"],
        requirements_text=requirements,
        knowledge=dict(test_data),
        test_data=dict(test_data),
        risk_level=RiskLevel.MEDIUM,
        test_strategy=TestStrategy.HAPPY_PATH,
    )


# ---------------------------------------------------------------------------
# 1. Clear Summary Requirement
# ---------------------------------------------------------------------------

def test_phase4a_clear_summary_requirement():
    """
    Test 1: Clear summary requirement is interpreted into a structured contract.
    LLM sets requires_summary_review=True, procedural_obligations=['summary_review'].
    Derived ProceduralObligations has requires_consolidated_review=True.
    """
    provider = MockProvider()
    req_text = "Chatbot must present a consolidated summary of appointment details before booking."

    def req_handler(prompt: str) -> RequirementInterpretationResult:
        return RequirementInterpretationResult(
            requirements=[
                StructuredRequirement(
                    requirement_id="REQ-1",
                    requirement_text=req_text,
                    required_facts=["patient_name", "appointment_date"],
                    procedural_obligations=["summary_review"],
                    requires_summary_review=True,
                    requires_explicit_confirmation=False,
                    completion_condition=None,
                    confidence=0.98,
                    ambiguity=None,
                )
            ]
        )

    provider.register_structured_handler(RequirementInterpretationResult, req_handler)
    agent = _make_agent(provider)

    scenario = _make_sample_scenario(
        requirements=[req_text],
        test_data={"patient_name": "Ravi Kumar", "appointment_date": "2026-10-01"},
    )
    state = AgentState(execution_id="test-p4a-01", goal=scenario.goal)
    agent._init_qa_memory(state, scenario)

    assert len(state.structured_requirements) == 1
    req = state.structured_requirements[0]
    assert req.requirement_id == "REQ-1"
    assert req.requires_summary_review is True
    assert req.requires_explicit_confirmation is False
    assert "summary_review" in req.procedural_obligations

    # Deterministic obligation derivation
    assert state.procedural_obligations.requires_consolidated_review is True
    assert state.procedural_obligations.requires_user_approval is False


# ---------------------------------------------------------------------------
# 2. Explicit Confirmation Requirement
# ---------------------------------------------------------------------------

def test_phase4a_explicit_confirmation_requirement():
    """
    Test 2: Explicit confirmation requirement is interpreted into structured contract.
    LLM sets requires_explicit_confirmation=True, procedural_obligations=['user_approval'].
    Derived ProceduralObligations has requires_user_approval=True.
    """
    provider = MockProvider()
    req_text = "Chatbot must obtain explicit user confirmation before placing the final order."

    def req_handler(prompt: str) -> RequirementInterpretationResult:
        return RequirementInterpretationResult(
            requirements=[
                StructuredRequirement(
                    requirement_id="REQ-1",
                    requirement_text=req_text,
                    required_facts=["order_id"],
                    procedural_obligations=["user_approval"],
                    requires_summary_review=False,
                    requires_explicit_confirmation=True,
                    completion_condition="User confirms order",
                    confidence=0.99,
                    ambiguity=None,
                )
            ]
        )

    provider.register_structured_handler(RequirementInterpretationResult, req_handler)
    agent = _make_agent(provider)

    scenario = _make_sample_scenario(
        requirements=[req_text],
        test_data={"order_id": "ORD-9988"},
    )
    state = AgentState(execution_id="test-p4a-02", goal=scenario.goal)
    agent._init_qa_memory(state, scenario)

    assert len(state.structured_requirements) == 1
    req = state.structured_requirements[0]
    assert req.requires_explicit_confirmation is True
    assert req.requires_summary_review is False
    assert state.procedural_obligations.requires_user_approval is True
    assert state.procedural_obligations.requires_consolidated_review is False


# ---------------------------------------------------------------------------
# 3. No-Confirmation Requirement
# ---------------------------------------------------------------------------

def test_phase4a_no_confirmation_requirement():
    """
    Test 3: Informational / simple transaction without summary or confirmation.
    LLM sets requires_summary_review=False, requires_explicit_confirmation=False.
    Derived obligations have review=False, approval=False.
    """
    provider = MockProvider()
    req_text = "Chatbot must answer weather inquiries and record user postal code without requiring approval."

    def req_handler(prompt: str) -> RequirementInterpretationResult:
        return RequirementInterpretationResult(
            requirements=[
                StructuredRequirement(
                    requirement_id="REQ-1",
                    requirement_text=req_text,
                    required_facts=["postal_code"],
                    procedural_obligations=[],
                    requires_summary_review=False,
                    requires_explicit_confirmation=False,
                    completion_condition=None,
                    confidence=0.95,
                    ambiguity=None,
                )
            ]
        )

    provider.register_structured_handler(RequirementInterpretationResult, req_handler)
    agent = _make_agent(provider)

    scenario = _make_sample_scenario(
        requirements=[req_text],
        test_data={"postal_code": "94016"},
    )
    state = AgentState(execution_id="test-p4a-03", goal=scenario.goal)
    agent._init_qa_memory(state, scenario)

    req = state.structured_requirements[0]
    assert req.requires_summary_review is False
    assert req.requires_explicit_confirmation is False
    assert state.procedural_obligations.requires_consolidated_review is False
    assert state.procedural_obligations.requires_user_approval is False


# ---------------------------------------------------------------------------
# 4. Ambiguous Requirement
# ---------------------------------------------------------------------------

def test_phase4a_ambiguous_requirement():
    """
    Test 4: Requirement is ambiguous or contradictory.
    LLM explicitly marks ambiguity='Contradictory instructions on whether user consent is needed'.
    Agent execution halts immediately with StopCondition.NEEDS_HUMAN and does not silently guess.
    """
    provider = MockProvider()
    req_text = "Handle customer booking and maybe ask for confirmation if needed or just finalize immediately."

    def req_handler(prompt: str) -> RequirementInterpretationResult:
        return RequirementInterpretationResult(
            has_ambiguity=True,
            ambiguity_notes="Unclear whether explicit confirmation is mandatory.",
            requirements=[
                StructuredRequirement(
                    requirement_id="REQ-1",
                    requirement_text=req_text,
                    required_facts=["booking_type"],
                    procedural_obligations=[],
                    requires_summary_review=False,
                    requires_explicit_confirmation=False,
                    confidence=0.4,
                    ambiguity="Contradictory instructions: says maybe ask for confirmation or finalize immediately.",
                )
            ],
        )

    provider.register_structured_handler(RequirementInterpretationResult, req_handler)
    agent = _make_agent(provider)

    scenario = _make_sample_scenario(
        requirements=[req_text],
        test_data={"booking_type": "consultation"},
    )

    result = agent.run(scenario=scenario, target_url="http://test.local")

    assert result.stop_condition == StopCondition.NEEDS_HUMAN
    assert "Ambiguous requirement 'REQ-1'" in result.stop_reason
    assert result.total_steps == 0
    assert any("Ambiguity Halt" in n for n in result.evidence_notes)


# ---------------------------------------------------------------------------
# 5. Multiple Obligations
# ---------------------------------------------------------------------------

def test_phase4a_multiple_obligations():
    """
    Test 5: Single scenario requirement with multiple procedural obligations:
    summary_review + user_approval + final_confirmation.
    """
    provider = MockProvider()
    req_text = "Chatbot must collect child details, present a consolidated recap, and wait for explicit approval before booking."

    def req_handler(prompt: str) -> RequirementInterpretationResult:
        return RequirementInterpretationResult(
            requirements=[
                StructuredRequirement(
                    requirement_id="REQ-1",
                    requirement_text=req_text,
                    required_facts=["child_name", "child_age", "appointment_date"],
                    procedural_obligations=["summary_review", "user_approval", "final_confirmation"],
                    requires_summary_review=True,
                    requires_explicit_confirmation=True,
                    completion_condition="Booking reference number issued",
                    confidence=1.0,
                    ambiguity=None,
                )
            ]
        )

    provider.register_structured_handler(RequirementInterpretationResult, req_handler)
    agent = _make_agent(provider)

    scenario = _make_sample_scenario(
        requirements=[req_text],
        test_data={
            "child_name": "Ravi Kumar",
            "child_age": 7,
            "appointment_date": "Tuesday 14:00",
        },
    )
    state = AgentState(execution_id="test-p4a-05", goal=scenario.goal)
    agent._init_qa_memory(state, scenario)

    req = state.structured_requirements[0]
    assert req.requires_summary_review is True
    assert req.requires_explicit_confirmation is True
    assert "final_confirmation" in req.procedural_obligations
    assert state.procedural_obligations.requires_consolidated_review is True
    assert state.procedural_obligations.requires_user_approval is True
    assert state.procedural_obligations.requires_final_confirmation is True
    assert set(state.procedural_obligations.mandatory_entity_keys) == {"child_name", "child_age", "appointment_date"}


# ---------------------------------------------------------------------------
# 6. Unknown Test-Data Reference Rejected
# ---------------------------------------------------------------------------

def test_phase4a_unknown_test_data_reference_rejected():
    """
    Test 6: LLM requirement interpretation references an unknown entity/fact key
    ('passport_number') not present in authorized test-data.
    Deterministic Python rejects/strips the unknown key and logs validation error.
    """
    agent = _make_agent()
    req = StructuredRequirement(
        requirement_id="REQ-1",
        requirement_text="Must collect passport and name.",
        required_facts=["full_name", "passport_number"],  # passport_number is unknown!
        requires_summary_review=False,
        requires_explicit_confirmation=False,
    )
    available_keys = {"full_name", "email"}

    # Strict mode raises ValueError
    with pytest.raises(ValueError) as exc:
        agent.validate_structured_requirements([req], available_keys, strict=True)
    assert "references unknown test-data keys: ['passport_number']" in str(exc.value)

    # Non-strict mode rejects the unknown key from required_facts
    is_valid, errors, sanitized = agent.validate_structured_requirements([req], available_keys, strict=False)
    assert is_valid is False
    assert len(errors) == 1
    assert "references unknown test-data keys" in errors[0]
    assert sanitized[0].required_facts == ["full_name"]  # Unknown key stripped


# ---------------------------------------------------------------------------
# 7. Stable Requirement IDs
# ---------------------------------------------------------------------------

def test_phase4a_stable_requirement_ids():
    """
    Test 7: Scenario with multiple distinct requirements.
    Interpreter assigns stable REQ-1, REQ-2, REQ-3 matching 1-based order,
    and preserves original natural language requirement texts.
    """
    provider = MockProvider()
    req_texts = [
        "Chatbot must collect child name and age.",
        "Chatbot must show a summary recap before booking.",
        "Chatbot must obtain explicit approval before finalizing.",
    ]

    def req_handler(prompt: str) -> RequirementInterpretationResult:
        # LLM returns structured list matching 3 items
        return RequirementInterpretationResult(
            requirements=[
                StructuredRequirement(
                    requirement_id="REQ-1",
                    requirement_text=req_texts[0],
                    required_facts=["child_name", "child_age"],
                ),
                StructuredRequirement(
                    requirement_id="REQ-2",
                    requirement_text=req_texts[1],
                    requires_summary_review=True,
                ),
                StructuredRequirement(
                    requirement_id="REQ-3",
                    requirement_text=req_texts[2],
                    requires_explicit_confirmation=True,
                ),
            ]
        )

    provider.register_structured_handler(RequirementInterpretationResult, req_handler)
    agent = _make_agent(provider)

    scenario = _make_sample_scenario(
        requirements=req_texts,
        test_data={"child_name": "Ravi", "child_age": 7},
    )
    state = AgentState(execution_id="test-p4a-07", goal=scenario.goal)
    agent._init_qa_memory(state, scenario)

    assert len(state.structured_requirements) == 3
    assert state.structured_requirements[0].requirement_id == "REQ-1"
    assert state.structured_requirements[0].requirement_text == req_texts[0]

    assert state.structured_requirements[1].requirement_id == "REQ-2"
    assert state.structured_requirements[1].requirement_text == req_texts[1]
    assert state.structured_requirements[1].requires_summary_review is True

    assert state.structured_requirements[2].requirement_id == "REQ-3"
    assert state.structured_requirements[2].requirement_text == req_texts[2]
    assert state.structured_requirements[2].requires_explicit_confirmation is True


# ---------------------------------------------------------------------------
# 8. Oracle Consuming Structured Requirements
# ---------------------------------------------------------------------------

def test_phase4a_oracle_consuming_structured_requirements():
    """
    Test 8: Oracle evaluation context includes structured requirement contracts,
    specifying Required Facts, Requires Summary Review, and Requires User Approval.
    """
    agent = _make_agent()
    state = AgentState(
        execution_id="test-p4a-08",
        requirements=["Chatbot must show a summary and obtain confirmation."],
        goal="Verify structured oracle consumption",
        structured_requirements=[
            StructuredRequirement(
                requirement_id="REQ-1",
                requirement_text="Chatbot must show a summary and obtain confirmation.",
                required_facts=["child_name", "preferred_date"],
                procedural_obligations=["summary_review", "user_approval"],
                requires_summary_review=True,
                requires_explicit_confirmation=True,
                completion_condition="Booking reference number issued",
                confidence=1.0,
            )
        ],
    )
    state.qa_memory.tracked_facts["child_name"] = FactStatus(
        key="child_name", value="Ravi Kumar", disclosed=True
    )

    eval_ctx = agent._build_evaluation_context(state)

    assert "## REQUIREMENTS" in eval_ctx
    assert "REQ-1: Chatbot must show a summary and obtain confirmation." in eval_ctx
    assert "Required Facts: child_name, preferred_date" in eval_ctx
    assert "Requires Summary Review: YES" in eval_ctx
    assert "Requires User Approval: YES" in eval_ctx
    assert "Procedural Obligations: summary_review, user_approval" in eval_ctx
    assert "Completion Condition: Booking reference number issued" in eval_ctx


# ---------------------------------------------------------------------------
# 9. Legacy Parser is Not Called During Normal Execution
# ---------------------------------------------------------------------------

def test_phase4a_legacy_parser_not_called_during_normal_execution():
    """
    Test 9: Verifies that during normal agent execution with run() / _init_qa_memory(),
    the legacy RequirementObligationParser.parse() is NEVER called.
    Requirements are interpreted through the LLM structured contract.
    """
    provider = MockProvider()
    req_text = "Chatbot must show a summary and obtain confirmation before booking."

    def req_handler(prompt: str) -> RequirementInterpretationResult:
        return RequirementInterpretationResult(
            requirements=[
                StructuredRequirement(
                    requirement_id="REQ-1",
                    requirement_text=req_text,
                    required_facts=["account_id"],
                    procedural_obligations=["summary_review", "user_approval"],
                    requires_summary_review=True,
                    requires_explicit_confirmation=True,
                )
            ]
        )

    provider.register_structured_handler(RequirementInterpretationResult, req_handler)
    agent = _make_agent(provider)

    scenario = _make_sample_scenario(
        requirements=[req_text],
        test_data={"account_id": "ACC-1234"},
    )

    with patch.object(RequirementObligationParser, "parse", wraps=RequirementObligationParser.parse) as spy_parse:
        state = AgentState(execution_id="test-p4a-09", goal=scenario.goal)
        agent._init_qa_memory(state, scenario)

        # Legacy parser was NOT called!
        spy_parse.assert_not_called()

        assert len(state.structured_requirements) == 1
        assert state.procedural_obligations.requires_consolidated_review is True
        assert state.procedural_obligations.requires_user_approval is True
