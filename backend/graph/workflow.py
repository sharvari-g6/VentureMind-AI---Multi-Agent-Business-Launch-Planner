
from langgraph.graph import StateGraph, START, END

from backend.state import BusinessState

from backend.graph.nodes import (
    market_research_node,
    target_audience_node,
    cost_estimation_node,
    marketing_strategy_node,
    financial_analysis_node,
    cross_agent_validation_node,
)


def build_workflow():
    """
    Builds and compiles the VentureMind AI multi-agent workflow.
    """

    workflow = StateGraph(BusinessState)

    # Register specialist agent nodes
    workflow.add_node("market_research", market_research_node)
    workflow.add_node("target_audience", target_audience_node)
    workflow.add_node("cost_estimation", cost_estimation_node)
    workflow.add_node("marketing_strategy", marketing_strategy_node)
    workflow.add_node("financial_analysis", financial_analysis_node)

    # Register cross-agent validation node
    workflow.add_node(
        "cross_agent_validation",
        cross_agent_validation_node
    )

    # Define execution order
    workflow.add_edge(START, "market_research")
    workflow.add_edge("market_research", "target_audience")
    workflow.add_edge("target_audience", "cost_estimation")
    workflow.add_edge("cost_estimation", "marketing_strategy")
    workflow.add_edge("marketing_strategy", "financial_analysis")
    workflow.add_edge("financial_analysis", "cross_agent_validation")
    workflow.add_edge("cross_agent_validation", END)

    # Compile the workflow
    return workflow.compile()


# Compiled LangGraph application
business_graph = build_workflow()
