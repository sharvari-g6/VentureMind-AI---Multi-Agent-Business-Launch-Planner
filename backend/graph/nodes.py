
from typing import Any

from pydantic import BaseModel

from backend.state import BusinessState

from backend.agents.market_research import run_market_research
from backend.agents.target_audience import run_target_audience
from backend.agents.cost_estimator import run_cost_estimation
from backend.agents.marketing_strategist import run_marketing_strategy
from backend.agents.financial_analyst import run_financial_analysis

from backend.tools.cross_agent_validator import validate_agent_consistency


# ==================================================
# HELPER FUNCTION
# ==================================================

def convert_to_dict(result: Any) -> dict:
    """
    Convert Pydantic agent outputs into dictionaries.

    This ensures all agent outputs can be stored
    consistently in the shared BusinessState.
    """

    if isinstance(result, BaseModel):
        return result.model_dump(mode="json")

    if isinstance(result, dict):
        return result

    raise TypeError(
        f"Unsupported agent output type: {type(result).__name__}"
    )


# ==================================================
# 1. MARKET RESEARCH NODE
# ==================================================

def market_research_node(state: BusinessState) -> dict:

    print("\n[LANGGRAPH] Executing Market Research Node...")

    result = run_market_research(
        business_idea=state["business_idea"],
        location=state["location"],
        budget=state["budget"],
    )

    output = convert_to_dict(result)

    print("[LANGGRAPH] Market Research completed.")

    return {
        "market_research": output
    }


# ==================================================
# 2. TARGET AUDIENCE NODE
# ==================================================

def target_audience_node(state: BusinessState) -> dict:

    print("\n[LANGGRAPH] Executing Target Audience Node...")

    result = run_target_audience(
        business_idea=state["business_idea"],
        location=state["location"],
        budget=state["budget"],
    )

    output = convert_to_dict(result)

    print("[LANGGRAPH] Target Audience completed.")

    return {
        "target_audience": output
    }


# ==================================================
# 3. COST ESTIMATION NODE
# ==================================================

def cost_estimation_node(state: BusinessState) -> dict:

    print("\n[LANGGRAPH] Executing Cost Estimation Node...")

    result = run_cost_estimation(
        business_idea=state["business_idea"],
        location=state["location"],
        budget=state["budget"],
    )

    output = convert_to_dict(result)

    print("[LANGGRAPH] Cost Estimation completed.")

    return {
        "cost_estimation": output
    }


# ==================================================
# 4. MARKETING STRATEGY NODE
# ==================================================

def marketing_strategy_node(state: BusinessState) -> dict:

    print("\n[LANGGRAPH] Executing Marketing Strategy Node...")

    budget = state["budget"]

    cost_estimation = state.get("cost_estimation")

    # Use the minimum investment estimate to calculate
    # a provisional remaining marketing budget.
    if cost_estimation:

        minimum_investment = cost_estimation.get(
            "estimated_initial_investment_min_inr",
            0
        )

        marketing_budget = max(
            0,
            budget - minimum_investment
        )

    else:
        marketing_budget = budget

    print(
        f"[LANGGRAPH] Provisional marketing budget: "
        f"Rs. {marketing_budget:,.2f}"
    )

    result = run_marketing_strategy(
        business_idea=state["business_idea"],
        location=state["location"],
        budget=marketing_budget,
    )

    output = convert_to_dict(result)

    print("[LANGGRAPH] Marketing Strategy completed.")

    return {
        "marketing_strategy": output
    }


# ==================================================
# 5. FINANCIAL ANALYSIS NODE
# ==================================================

def financial_analysis_node(state: BusinessState) -> dict:

    print("\n[LANGGRAPH] Executing Financial Analysis Node...")

    result = run_financial_analysis(
        business_idea=state["business_idea"],
        location=state["location"],
        budget=state["budget"],
        cost_estimation=state.get("cost_estimation"),
    )

    output = convert_to_dict(result)

    print("[LANGGRAPH] Financial Analysis completed.")

    return {
        "financial_analysis": output
    }

def cross_agent_validation_node(state: BusinessState) -> dict:
    print("\n[LANGGRAPH] Executing Cross-Agent Validation Node...")

    business_input = {
        "business_idea": state["business_idea"],
        "location": state["location"],
        "budget": state["budget"],
    }

    agent_outputs = {
        "market_research": state.get("market_research"),
        "target_audience": state.get("target_audience"),
        "cost_estimation": state.get("cost_estimation"),
        "marketing_strategy": state.get("marketing_strategy"),
        "financial_analysis": state.get("financial_analysis"),
    }

    validation_report = validate_agent_consistency(
        business_input=business_input,
        agent_outputs=agent_outputs,
    )

    print(
        "[LANGGRAPH] Cross-Agent Validation completed. "
        f"Status: {validation_report['validation_status']}"
    )

    return {"validation_report": validation_report}
