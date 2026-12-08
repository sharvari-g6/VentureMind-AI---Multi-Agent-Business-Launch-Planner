
from unittest.mock import patch

from backend.graph.nodes import (
    market_research_node,
    target_audience_node,
    cost_estimation_node,
    marketing_strategy_node,
    financial_analysis_node,
    cross_agent_validation_node,
)


TEST_STATE = {
    "business_idea": "Healthy meal subscription startup",
    "location": "Mumbai, India",
    "budget": 500000.0,
    "market_research": None,
    "target_audience": None,
    "cost_estimation": None,
    "marketing_strategy": None,
    "financial_analysis": None,
    "validation_report": None,
    "critic_feedback": None,
    "quality_score": None,
    "revision_count": 0,
    "human_approval": None,
    "final_plan": None,
}


@patch("backend.graph.nodes.run_market_research")
def test_market_research_node(mock_agent):
    mock_agent.return_value = {
        "market_overview": "Growing market"
    }

    result = market_research_node(TEST_STATE)

    assert result["market_research"]["market_overview"] == "Growing market"
    mock_agent.assert_called_once()


@patch("backend.graph.nodes.run_target_audience")
def test_target_audience_node(mock_agent):
    mock_agent.return_value = {
        "primary_persona": "Working professional"
    }

    result = target_audience_node(TEST_STATE)

    assert result["target_audience"]["primary_persona"] == "Working professional"
    mock_agent.assert_called_once()


@patch("backend.graph.nodes.run_cost_estimation")
def test_cost_estimation_node(mock_agent):
    mock_agent.return_value = {
        "estimated_initial_investment_min_inr": 400000
    }

    result = cost_estimation_node(TEST_STATE)

    assert result["cost_estimation"]["estimated_initial_investment_min_inr"] == 400000
    mock_agent.assert_called_once()


@patch("backend.graph.nodes.run_marketing_strategy")
def test_marketing_strategy_node(mock_agent):
    state = {
        **TEST_STATE,
        "cost_estimation": {
            "estimated_initial_investment_min_inr": 400000
        }
    }

    mock_agent.return_value = {
        "brand_positioning": "Affordable healthy meals"
    }

    result = marketing_strategy_node(state)

    assert result["marketing_strategy"]["brand_positioning"] == "Affordable healthy meals"

    mock_agent.assert_called_once_with(
        business_idea=TEST_STATE["business_idea"],
        location=TEST_STATE["location"],
        budget=100000.0,
    )


@patch("backend.graph.nodes.run_financial_analysis")
def test_financial_analysis_node(mock_agent):
    state = {
        **TEST_STATE,
        "cost_estimation": {
            "estimated_initial_investment_min_inr": 400000
        }
    }

    mock_agent.return_value = {
        "estimated_monthly_revenue": "₹4,00,000"
    }

    result = financial_analysis_node(state)

    assert result["financial_analysis"]["estimated_monthly_revenue"] == "₹4,00,000"
    mock_agent.assert_called_once()


@patch("backend.graph.nodes.validate_agent_consistency")
def test_cross_agent_validation_node(mock_validator):
    expected_report = {
        "validation_status": "warnings_found",
        "total_issues": 1,
        "issues": [],
    }

    mock_validator.return_value = expected_report

    state = {
        **TEST_STATE,
        "market_research": {"market_overview": "Growing market"},
        "target_audience": {"primary_persona": "Working professionals"},
        "cost_estimation": {
            "estimated_initial_investment_min_inr": 400000
        },
        "marketing_strategy": {
            "brand_positioning": "Affordable healthy meals"
        },
        "financial_analysis": {
            "estimated_monthly_revenue": 300000
        },
    }

    result = cross_agent_validation_node(state)

    assert result["validation_report"] == expected_report
    mock_validator.assert_called_once()

    call_args = mock_validator.call_args.kwargs

    assert call_args["business_input"]["budget"] == 500000.0
    assert "market_research" in call_args["agent_outputs"]
    assert "financial_analysis" in call_args["agent_outputs"]
