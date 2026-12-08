
from unittest.mock import MagicMock, patch

import pytest

from backend.agents.critic import (
    CriticOutput,
    run_critic_review,
)


BUSINESS_INPUT = {
    "business_idea": "Healthy meal subscription startup",
    "location": "Mumbai, India",
    "budget": 500000,
}


AGENT_OUTPUTS = {
    "market_research": {"market_overview": "Growing market"},
    "target_audience": {"primary_audience": "Working professionals"},
    "cost_estimation": {"estimated_initial_investment_min_inr": 300000},
    "marketing_strategy": {"marketing_budget_allocation": ["₹50,000"]},
    "financial_analysis": {"financial_viability": "Moderately viable"},
}


VALIDATION_REPORT = {
    "validation_status": "consistent",
    "total_issues": 0,
    "error_count": 0,
    "warning_count": 0,
    "issues": [],
}


def make_critic_output(**overrides):
    data = {
        "quality_score": 85,
        "review_status": "ready_for_human_review",
        "strengths": ["Clear target audience"],
        "critical_issues": [],
        "warnings": ["Market assumptions need verification"],
        "recommendations": ["Validate customer demand"],
        "revision_required": False,
        "reasoning_summary": "The plan is reasonably consistent.",
    }

    data.update(overrides)

    return CriticOutput(**data)


@patch("backend.agents.critic.get_llm")
def test_critic_review_success(mock_get_llm):

    expected_output = make_critic_output()

    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = expected_output

    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured_llm

    mock_get_llm.return_value = mock_llm

    result = run_critic_review(
        BUSINESS_INPUT,
        AGENT_OUTPUTS,
        VALIDATION_REPORT,
    )

    assert isinstance(result, CriticOutput)
    assert result.quality_score == 85
    assert result.revision_required is False
    assert result.review_status == "ready_for_human_review"


@patch("backend.agents.critic.get_llm")
def test_critic_forces_revision_when_validation_has_errors(mock_get_llm):

    expected_output = make_critic_output(
        quality_score=90,
        revision_required=False,
        review_status="ready_for_human_review",
    )

    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = expected_output

    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured_llm

    mock_get_llm.return_value = mock_llm

    validation_report = {
        "validation_status": "issues_found",
        "total_issues": 1,
        "error_count": 1,
        "warning_count": 0,
        "issues": [
            {
                "severity": "error",
                "category": "initial_investment",
                "message": "Investment exceeds the available budget.",
                "recommendation": "Reduce setup costs.",
            }
        ],
    }

    result = run_critic_review(
        BUSINESS_INPUT,
        AGENT_OUTPUTS,
        validation_report,
    )

    assert result.revision_required is True
    assert result.review_status == "revision_required"
    assert (
        "Investment exceeds the available budget."
        in result.critical_issues
    )


@patch("backend.agents.critic.get_llm")
def test_critic_accepts_dictionary_llm_output(mock_get_llm):

    expected_output = make_critic_output().model_dump()

    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.return_value = expected_output

    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured_llm

    mock_get_llm.return_value = mock_llm

    result = run_critic_review(
        BUSINESS_INPUT,
        AGENT_OUTPUTS,
        VALIDATION_REPORT,
    )

    assert isinstance(result, CriticOutput)
    assert result.quality_score == 85


@patch("backend.agents.critic.get_llm")
def test_critic_retries_after_llm_failure(mock_get_llm):

    expected_output = make_critic_output()

    mock_structured_llm = MagicMock()
    mock_structured_llm.invoke.side_effect = [
        ValueError("Temporary LLM error"),
        expected_output,
    ]

    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_structured_llm

    mock_get_llm.return_value = mock_llm

    result = run_critic_review(
        BUSINESS_INPUT,
        AGENT_OUTPUTS,
        VALIDATION_REPORT,
    )

    assert result.quality_score == 85
    assert mock_structured_llm.invoke.call_count == 2


def test_critic_rejects_missing_agent_outputs():

    incomplete_outputs = {
        "market_research": {"market_overview": "Growing market"},
    }

    with pytest.raises(ValueError, match="Missing or empty agent outputs"):

        run_critic_review(
            BUSINESS_INPUT,
            incomplete_outputs,
            VALIDATION_REPORT,
        )


def test_critic_output_rejects_invalid_quality_score():

    with pytest.raises(ValueError):

        make_critic_output(quality_score=120)
