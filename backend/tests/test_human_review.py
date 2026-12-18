
from unittest.mock import patch

import pytest

from backend.graph.human_review import human_review_node


TEST_STATE = {
    "business_idea": "Healthy meal subscription startup",
    "location": "Mumbai, India",
    "budget": 500000.0,
    "market_research": {"market_overview": "Growing market"},
    "target_audience": {"primary_persona": "Working professionals"},
    "cost_estimation": {"estimated_initial_investment_min_inr": 400000},
    "marketing_strategy": {"brand_positioning": "Affordable healthy meals"},
    "financial_analysis": {"estimated_monthly_revenue": 300000},
    "validation_report": {"status": "passed"},
    "critic_feedback": {"review_status": "ready_for_human_review"},
    "quality_score": 90,
    "revision_count": 0,
    "max_revisions": 2,
}


@patch("backend.graph.human_review.interrupt")
def test_human_approval_success(mock_interrupt):
    mock_interrupt.return_value = {
        "approved": True,
        "feedback": "The proposal looks good.",
    }

    result = human_review_node(TEST_STATE)

    assert result["human_approval"] is True
    assert result["human_feedback"] == "The proposal looks good."
    assert result["workflow_status"] == "approved"
    assert result["agents_to_revise"] == []
    assert result["revision_instructions"] == {}


@patch("backend.graph.human_review.interrupt")
def test_human_rejection_success(mock_interrupt):
    mock_interrupt.return_value = {
        "approved": False,
        "feedback": "Revise the marketing budget.",
    }

    result = human_review_node(TEST_STATE)

    assert result["human_approval"] is False
    assert result["human_feedback"] == "Revise the marketing budget."
    assert result["workflow_status"] == "revision_requested"

    assert result["agents_to_revise"] == [
        "market_research",
        "target_audience",
        "cost_estimation",
        "marketing_strategy",
        "financial_analysis",
    ]

    assert result["revision_count"] == 1

    for instruction in result["revision_instructions"].values():
        assert "Revise the marketing budget." in instruction


@patch("backend.graph.human_review.interrupt")
def test_approval_without_feedback(mock_interrupt):
    mock_interrupt.return_value = {
        "approved": True,
        "feedback": "",
    }

    result = human_review_node(TEST_STATE)

    assert result["human_approval"] is True
    assert result["human_feedback"] is None
    assert result["workflow_status"] == "approved"


@patch("backend.graph.human_review.interrupt")
def test_rejection_without_feedback_raises_error(mock_interrupt):
    mock_interrupt.return_value = {
        "approved": False,
        "feedback": "",
    }

    with pytest.raises(ValueError, match="Feedback is required"):
        human_review_node(TEST_STATE)


@patch("backend.graph.human_review.interrupt")
def test_missing_approval_field_raises_error(mock_interrupt):
    mock_interrupt.return_value = {
        "feedback": "Please review again."
    }

    with pytest.raises(ValueError, match="must contain 'approved'"):
        human_review_node(TEST_STATE)


@patch("backend.graph.human_review.interrupt")
def test_invalid_approval_type_raises_error(mock_interrupt):
    mock_interrupt.return_value = {
        "approved": "yes",
        "feedback": "Looks good.",
    }

    with pytest.raises(ValueError, match="must be a boolean"):
        human_review_node(TEST_STATE)


@patch("backend.graph.human_review.interrupt")
def test_invalid_response_type_raises_error(mock_interrupt):
    mock_interrupt.return_value = "approved"

    with pytest.raises(ValueError, match="must be a dictionary"):
        human_review_node(TEST_STATE)


@patch("backend.graph.human_review.interrupt")
def test_invalid_feedback_type_raises_error(mock_interrupt):
    mock_interrupt.return_value = {
        "approved": True,
        "feedback": 123,
    }

    with pytest.raises(ValueError, match="must be a string"):
        human_review_node(TEST_STATE)


@patch("backend.graph.human_review.interrupt")
def test_review_interrupt_receives_business_details(mock_interrupt):
    mock_interrupt.return_value = {
        "approved": True,
        "feedback": "",
    }

    human_review_node(TEST_STATE)

    interrupt_payload = mock_interrupt.call_args.args[0]

    assert interrupt_payload["type"] == "human_approval_required"

    review_data = interrupt_payload["review_data"]

    assert review_data["business_idea"] == (
        "Healthy meal subscription startup"
    )
    assert review_data["location"] == "Mumbai, India"
    assert review_data["budget"] == 500000.0


@patch("backend.graph.human_review.interrupt")
def test_rejection_respects_maximum_revision_limit(mock_interrupt):
    mock_interrupt.return_value = {
        "approved": False,
        "feedback": "The financial projections need improvement.",
    }

    state = {
        **TEST_STATE,
        "revision_count": 2,
        "max_revisions": 2,
    }

    result = human_review_node(state)

    assert result["human_approval"] is False
    assert result["workflow_status"] == "rejected_revision_limit_reached"
    assert result["human_feedback"] == (
        "The financial projections need improvement."
    )
    assert result["agents_to_revise"] == []
    assert result["revision_instructions"] == {}
    assert "revision_count" not in result


@patch("backend.graph.human_review.interrupt")
def test_rejection_uses_configured_revision_limit(mock_interrupt):
    mock_interrupt.return_value = {
        "approved": False,
        "feedback": "Improve market research.",
    }

    state = {
        **TEST_STATE,
        "revision_count": 1,
        "max_revisions": 3,
    }

    result = human_review_node(state)

    assert result["workflow_status"] == "revision_requested"
    assert result["revision_count"] == 2
    assert len(result["agents_to_revise"]) == 5
