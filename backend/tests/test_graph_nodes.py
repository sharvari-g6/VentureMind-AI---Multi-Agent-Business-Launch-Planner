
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
    "orchestrator_decision": None,
    "agents_to_revise": None,
    "revision_instructions": None,
    "revision_count": 0,
    "max_revisions": 2,
    "human_approval": None,
    "final_plan": None,
}


# ==================================================
# MARKET RESEARCH NODE
# ==================================================

@patch("backend.graph.nodes.run_market_research")
def test_market_research_node(mock_agent):

    mock_agent.return_value = {
        "market_size": "Large",
        "competitors": ["A", "B"],
    }

    result = market_research_node(TEST_STATE)

    assert result["market_research"]["market_size"] == "Large"

    mock_agent.assert_called_once_with(
        business_idea=TEST_STATE["business_idea"],
        location=TEST_STATE["location"],
        budget=TEST_STATE["budget"],
        revision_instruction=None,
        previous_output=None,
    )


# ==================================================
# TARGET AUDIENCE NODE
# ==================================================

@patch("backend.graph.nodes.run_target_audience")
def test_target_audience_node(mock_agent):

    mock_agent.return_value = {
        "target_segments": ["Working professionals"],
        "primary_persona": "Busy professionals",
    }

    result = target_audience_node(TEST_STATE)

    assert "target_segments" in result["target_audience"]

    mock_agent.assert_called_once_with(
        business_idea=TEST_STATE["business_idea"],
        location=TEST_STATE["location"],
        budget=TEST_STATE["budget"],
        revision_instruction=None,
        previous_output=None,
    )


# ==================================================
# COST ESTIMATION NODE
# ==================================================

@patch("backend.graph.nodes.run_cost_estimation")
def test_cost_estimation_node(mock_agent):

    mock_agent.return_value = {
        "estimated_initial_investment_min_inr": 300000,
        "estimated_initial_investment_max_inr": 450000,
    }

    result = cost_estimation_node(TEST_STATE)

    assert (
        result["cost_estimation"][
            "estimated_initial_investment_min_inr"
        ]
        == 300000
    )

    mock_agent.assert_called_once_with(
        business_idea=TEST_STATE["business_idea"],
        location=TEST_STATE["location"],
        budget=TEST_STATE["budget"],
        revision_instruction=None,
        previous_output=None,
    )


# ==================================================
# MARKETING STRATEGY NODE
# ==================================================

@patch("backend.graph.nodes.run_marketing_strategy")
def test_marketing_strategy_node(mock_agent):

    state = {
        **TEST_STATE,
        "cost_estimation": {
            "estimated_initial_investment_min_inr": 400000
        },
    }

    mock_agent.return_value = {
        "brand_positioning": "Affordable healthy meals"
    }

    result = marketing_strategy_node(state)

    assert (
        result["marketing_strategy"]["brand_positioning"]
        == "Affordable healthy meals"
    )

    mock_agent.assert_called_once_with(
        business_idea=TEST_STATE["business_idea"],
        location=TEST_STATE["location"],
        budget=100000.0,
        revision_instruction=None,
        previous_output=None,
    )


# ==================================================
# FINANCIAL ANALYSIS NODE
# ==================================================

@patch("backend.graph.nodes.run_financial_analysis")
def test_financial_analysis_node(mock_agent):

    mock_agent.return_value = {
        "projected_revenue": 1000000,
        "projected_profit": 200000,
    }

    result = financial_analysis_node(TEST_STATE)

    assert (
        result["financial_analysis"]["projected_revenue"]
        == 1000000
    )

    mock_agent.assert_called_once_with(
        business_idea=TEST_STATE["business_idea"],
        location=TEST_STATE["location"],
        budget=TEST_STATE["budget"],
        cost_estimation=None,
        revision_instruction=None,
        previous_output=None,
    )


# ==================================================
# CROSS-AGENT VALIDATION NODE
# ==================================================

@patch("backend.graph.nodes.validate_agent_consistency")
def test_cross_agent_validation_node(mock_validator):

    mock_validator.return_value = {
        "validation_status": "passed",
        "errors": [],
        "warnings": [],
    }

    result = cross_agent_validation_node(TEST_STATE)

    assert (
        result["validation_report"]["validation_status"]
        == "passed"
    )

    mock_validator.assert_called_once_with(
        business_input={
            "business_idea": TEST_STATE["business_idea"],
            "location": TEST_STATE["location"],
            "budget": TEST_STATE["budget"],
        },
        agent_outputs={
            "market_research": None,
            "target_audience": None,
            "cost_estimation": None,
            "marketing_strategy": None,
            "financial_analysis": None,
        },
    )
