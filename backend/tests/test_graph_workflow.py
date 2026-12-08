
from unittest.mock import patch

from backend.graph.workflow import build_workflow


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


def test_workflow_contains_all_specialist_nodes():
    graph = build_workflow()

    node_names = set(graph.get_graph().nodes.keys())

    expected_nodes = {
        "__start__",
        "__end__",
        "market_research",
        "target_audience",
        "cost_estimation",
        "marketing_strategy",
        "financial_analysis",
    }

    assert expected_nodes.issubset(node_names)


def test_workflow_executes_nodes_in_sequence():
    execution_order = []

    def mock_market_research(state):
        execution_order.append("market_research")
        return {"market_research": {"market_overview": "Growing market"}}

    def mock_target_audience(state):
        execution_order.append("target_audience")
        return {"target_audience": {"primary_persona": "Working professionals"}}

    def mock_cost_estimation(state):
        execution_order.append("cost_estimation")
        return {"cost_estimation": {"estimated_initial_investment_min_inr": 400000}}

    def mock_marketing_strategy(state):
        execution_order.append("marketing_strategy")
        return {"marketing_strategy": {"brand_positioning": "Affordable healthy meals"}}

    def mock_financial_analysis(state):
        execution_order.append("financial_analysis")
        return {"financial_analysis": {"estimated_monthly_revenue": 300000}}

    with (
        patch("backend.graph.workflow.market_research_node", side_effect=mock_market_research),
        patch("backend.graph.workflow.target_audience_node", side_effect=mock_target_audience),
        patch("backend.graph.workflow.cost_estimation_node", side_effect=mock_cost_estimation),
        patch("backend.graph.workflow.marketing_strategy_node", side_effect=mock_marketing_strategy),
        patch("backend.graph.workflow.financial_analysis_node", side_effect=mock_financial_analysis),
    ):
        graph = build_workflow()
        result = graph.invoke(TEST_STATE)

    assert execution_order == [
        "market_research",
        "target_audience",
        "cost_estimation",
        "marketing_strategy",
        "financial_analysis",
    ]

    assert result["market_research"]["market_overview"] == "Growing market"
    assert result["target_audience"]["primary_persona"] == "Working professionals"
    assert result["cost_estimation"]["estimated_initial_investment_min_inr"] == 400000
    assert result["marketing_strategy"]["brand_positioning"] == "Affordable healthy meals"
    assert result["financial_analysis"]["estimated_monthly_revenue"] == 300000
