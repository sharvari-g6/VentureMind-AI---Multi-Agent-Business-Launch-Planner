
from unittest.mock import MagicMock, patch

import pytest

from backend.agents.orchestrator import (
    OrchestratorOutput,
    run_orchestrator,
)


# ==================================================
# TEST DATA
# ==================================================

BUSINESS_INPUT = {
    "business_idea": "Healthy meal subscription startup",
    "location": "Mumbai, India",
    "budget": 500000,
}

AGENT_OUTPUTS = {
    "market_research": {
        "market_overview": "Growing market for healthy meals"
    },
    "target_audience": {
        "primary_audience": "Working professionals"
    },
    "cost_estimation": {
        "estimated_initial_investment_min_inr": 300000,
        "estimated_initial_investment_max_inr": 400000,
    },
    "marketing_strategy": {
        "marketing_budget_inr": 50000
    },
    "financial_analysis": {
        "estimated_monthly_revenue": 200000
    },
}

VALIDATION_REPORT = {
    "validation_status": "issues_found",
    "error_count": 1,
    "issues": [
        {
            "severity": "error",
            "message": "Marketing allocation exceeds remaining budget"
        }
    ],
}

CRITIC_FEEDBACK = {
    "quality_score": 65,
    "review_status": "revision_required",
    "revision_required": True,
    "critical_issues": [
        "Marketing allocation exceeds remaining budget"
    ],
    "warnings": [],
    "recommendations": [
        "Recalculate the marketing allocation"
    ],
}

READY_CRITIC_FEEDBACK = {
    "quality_score": 90,
    "review_status": "ready_for_human_review",
    "revision_required": False,
    "critical_issues": [],
    "warnings": [],
    "recommendations": [],
}


# ==================================================
# MOCK HELPER
# ==================================================

def mock_llm_response(response):

    mock_chain = MagicMock()
    mock_chain.invoke.return_value = response

    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_chain

    return mock_llm


# ==================================================
# TEST 1: SUCCESSFUL REVISION DECISION
# ==================================================

@patch("backend.agents.orchestrator.get_llm")
def test_orchestrator_selects_agents_for_revision(mock_get_llm):

    mock_get_llm.return_value = mock_llm_response(
        OrchestratorOutput(
            decision="revise",
            agents_to_revise=["marketing_strategy"],
            revision_instructions={
                "marketing_strategy": (
                    "Recalculate marketing allocation "
                    "within the remaining budget."
                )
            },
            reasoning_summary=(
                "Marketing allocation needs correction."
            ),
        )
    )

    result = run_orchestrator(
        business_input=BUSINESS_INPUT,
        agent_outputs=AGENT_OUTPUTS,
        validation_report=VALIDATION_REPORT,
        critic_feedback=CRITIC_FEEDBACK,
        revision_count=0,
        max_revisions=2,
    )

    assert result.decision == "revise"

    assert result.agents_to_revise == [
        "marketing_strategy"
    ]

    assert "marketing_strategy" in (
        result.revision_instructions
    )

    assert result.revision_required if hasattr(
        result, "revision_required"
    ) else result.decision == "revise"


# ==================================================
# TEST 2: CRITIC APPROVES THE PLAN
# ==================================================

@patch("backend.agents.orchestrator.get_llm")
def test_orchestrator_skips_revision_when_critic_approves(
    mock_get_llm
):

    result = run_orchestrator(
        business_input=BUSINESS_INPUT,
        agent_outputs=AGENT_OUTPUTS,
        validation_report=VALIDATION_REPORT,
        critic_feedback=READY_CRITIC_FEEDBACK,
        revision_count=0,
        max_revisions=2,
    )

    assert result.decision == "ready_for_human_review"
    assert result.agents_to_revise == []
    assert result.revision_instructions == {}

    mock_get_llm.assert_not_called()


# ==================================================
# TEST 3: MAXIMUM REVISION LIMIT
# ==================================================

@patch("backend.agents.orchestrator.get_llm")
def test_orchestrator_respects_maximum_revision_limit(
    mock_get_llm
):

    result = run_orchestrator(
        business_input=BUSINESS_INPUT,
        agent_outputs=AGENT_OUTPUTS,
        validation_report=VALIDATION_REPORT,
        critic_feedback=CRITIC_FEEDBACK,
        revision_count=2,
        max_revisions=2,
    )

    assert result.decision == "ready_for_human_review"
    assert result.agents_to_revise == []
    assert result.revision_instructions == {}

    mock_get_llm.assert_not_called()


# ==================================================
# TEST 4: FALLBACK WHEN NO AGENT IS SELECTED
# ==================================================

@patch("backend.agents.orchestrator.get_llm")
def test_orchestrator_falls_back_to_all_agents(
    mock_get_llm
):

    mock_get_llm.return_value = mock_llm_response(
        OrchestratorOutput(
            decision="revise",
            agents_to_revise=[],
            revision_instructions={},
            reasoning_summary="Revision is required."
        )
    )

    result = run_orchestrator(
        business_input=BUSINESS_INPUT,
        agent_outputs=AGENT_OUTPUTS,
        validation_report=VALIDATION_REPORT,
        critic_feedback=CRITIC_FEEDBACK,
        revision_count=0,
        max_revisions=2,
    )

    expected_agents = [
        "market_research",
        "target_audience",
        "cost_estimation",
        "marketing_strategy",
        "financial_analysis",
    ]

    assert result.decision == "revise"
    assert result.agents_to_revise == expected_agents

    for agent in expected_agents:
        assert agent in result.revision_instructions
        assert result.revision_instructions[agent]


# ==================================================
# TEST 5: MISSING BUSINESS INPUT
# ==================================================

def test_orchestrator_rejects_missing_business_input():

    with pytest.raises(
        ValueError,
        match="Missing business input"
    ):

        run_orchestrator(
            business_input={
                "business_idea": "Healthy food startup"
            },
            agent_outputs=AGENT_OUTPUTS,
            validation_report=VALIDATION_REPORT,
            critic_feedback=CRITIC_FEEDBACK,
        )


# ==================================================
# TEST 6: MISSING AGENT OUTPUT
# ==================================================

def test_orchestrator_rejects_missing_agent_output():

    incomplete_outputs = AGENT_OUTPUTS.copy()
    incomplete_outputs["financial_analysis"] = None

    with pytest.raises(
        ValueError,
        match="Missing agent output"
    ):

        run_orchestrator(
            business_input=BUSINESS_INPUT,
            agent_outputs=incomplete_outputs,
            validation_report=VALIDATION_REPORT,
            critic_feedback=CRITIC_FEEDBACK,
        )


# ==================================================
# TEST 7: MISSING CRITIC DECISION
# ==================================================

def test_orchestrator_rejects_missing_critic_decision():

    invalid_feedback = {
        "quality_score": 50,
        "critical_issues": ["Budget mismatch"],
    }

    with pytest.raises(
        ValueError,
        match="revision_required"
    ):

        run_orchestrator(
            business_input=BUSINESS_INPUT,
            agent_outputs=AGENT_OUTPUTS,
            validation_report=VALIDATION_REPORT,
            critic_feedback=invalid_feedback,
        )


# ==================================================
# TEST 8: RETRY AFTER LLM FAILURE
# ==================================================

@patch("backend.agents.orchestrator.get_llm")
def test_orchestrator_retries_after_llm_failure(
    mock_get_llm
):

    mock_chain = MagicMock()

    mock_chain.invoke.side_effect = [
        RuntimeError("Temporary LLM failure"),
        OrchestratorOutput(
            decision="revise",
            agents_to_revise=["cost_estimation"],
            revision_instructions={
                "cost_estimation": (
                    "Recheck the initial investment estimates."
                )
            },
            reasoning_summary=(
                "Investment estimate needs review."
            ),
        ),
    ]

    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_chain

    mock_get_llm.return_value = mock_llm

    result = run_orchestrator(
        business_input=BUSINESS_INPUT,
        agent_outputs=AGENT_OUTPUTS,
        validation_report=VALIDATION_REPORT,
        critic_feedback=CRITIC_FEEDBACK,
    )

    assert result.decision == "revise"

    assert result.agents_to_revise == [
        "cost_estimation"
    ]

    assert mock_chain.invoke.call_count == 2


# ==================================================
# TEST 9: FAIL AFTER ALL RETRIES
# ==================================================

@patch("backend.agents.orchestrator.get_llm")
def test_orchestrator_fails_after_all_retries(
    mock_get_llm
):

    mock_chain = MagicMock()
    mock_chain.invoke.side_effect = RuntimeError(
        "LLM unavailable"
    )

    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_chain

    mock_get_llm.return_value = mock_llm

    with pytest.raises(
        RuntimeError,
        match="Orchestrator failed after 3 attempts"
    ):

        run_orchestrator(
            business_input=BUSINESS_INPUT,
            agent_outputs=AGENT_OUTPUTS,
            validation_report=VALIDATION_REPORT,
            critic_feedback=CRITIC_FEEDBACK,
        )

    assert mock_chain.invoke.call_count == 3


# ==================================================
# TEST 10: INVALID REVISION COUNT
# ==================================================

def test_orchestrator_rejects_invalid_revision_count():

    with pytest.raises(
        ValueError,
        match="revision_count"
    ):

        run_orchestrator(
            business_input=BUSINESS_INPUT,
            agent_outputs=AGENT_OUTPUTS,
            validation_report=VALIDATION_REPORT,
            critic_feedback=CRITIC_FEEDBACK,
            revision_count=-1,
            max_revisions=2,
        )
