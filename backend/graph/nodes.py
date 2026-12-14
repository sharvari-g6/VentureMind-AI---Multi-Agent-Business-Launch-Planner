
from typing import Any

from pydantic import BaseModel

from backend.state import BusinessState

from backend.agents.market_research import run_market_research
from backend.agents.target_audience import run_target_audience
from backend.agents.cost_estimator import run_cost_estimation
from backend.agents.marketing_strategist import run_marketing_strategy
from backend.agents.financial_analyst import run_financial_analysis

from backend.agents.critic import run_critic_review
from backend.agents.orchestrator import run_orchestrator

from backend.tools.cross_agent_validator import validate_agent_consistency


# ==================================================
# 1. HELPER FUNCTIONS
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


def get_business_input(state: BusinessState) -> dict:
    """Extract the original business input from shared state."""

    return {
        "business_idea": state["business_idea"],
        "location": state["location"],
        "budget": state["budget"],
    }


def get_agent_outputs(state: BusinessState) -> dict:
    """Collect all five specialist outputs."""

    return {
        "market_research": state.get("market_research"),
        "target_audience": state.get("target_audience"),
        "cost_estimation": state.get("cost_estimation"),
        "marketing_strategy": state.get("marketing_strategy"),
        "financial_analysis": state.get("financial_analysis"),
    }


def normalize_agent_name(name: str) -> str:
    """
    Normalize agent names so both canonical keys and
    human-readable agent names can be recognized.
    """

    return (
        name.strip()
        .lower()
        .replace(" agent", "")
        .replace(" ", "_")
        .replace("-", "_")
    )


def should_run_agent(
    state: BusinessState,
    agent_name: str,
) -> bool:
    """
    Decide whether a specialist should execute.

    Initial execution:
        All specialists execute.

    Revision execution:
        Only specialists selected by the Orchestrator execute.
    """

    revision_count = state.get("revision_count", 0)

    if revision_count == 0:
        return True

    selected_agents = state.get("agents_to_revise") or []

    normalized_selected = {
        normalize_agent_name(agent)
        for agent in selected_agents
    }

    return normalize_agent_name(agent_name) in normalized_selected


def get_revision_instruction(
    state: BusinessState,
    agent_name: str,
) -> str | None:
    """
    Retrieve the revision instruction assigned to a specialist.
    """

    instructions = state.get("revision_instructions") or {}

    if not isinstance(instructions, dict):
        return None

    normalized_target = normalize_agent_name(agent_name)

    for key, instruction in instructions.items():

        if normalize_agent_name(key) == normalized_target:
            return instruction

    return None


def get_previous_output(
    state: BusinessState,
    agent_name: str,
) -> dict | None:
    """Retrieve a specialist's previous output."""

    return state.get(agent_name)


# ==================================================
# 2. MARKET RESEARCH NODE
# ==================================================

def market_research_node(state: BusinessState) -> dict:

    if not should_run_agent(state, "market_research"):

        print(
            "\n[LANGGRAPH] Skipping Market Research "
            "- not selected for revision."
        )

        return {}

    print("\n[LANGGRAPH] Executing Market Research Node...")

    result = run_market_research(
        business_idea=state["business_idea"],
        location=state["location"],
        budget=state["budget"],
        revision_instruction=get_revision_instruction(
            state,
            "market_research",
        ),
        previous_output=get_previous_output(
            state,
            "market_research",
        ),
    )

    output = convert_to_dict(result)

    print("[LANGGRAPH] Market Research completed.")

    return {
        "market_research": output
    }


# ==================================================
# 3. TARGET AUDIENCE NODE
# ==================================================

def target_audience_node(state: BusinessState) -> dict:

    if not should_run_agent(state, "target_audience"):

        print(
            "\n[LANGGRAPH] Skipping Target Audience "
            "- not selected for revision."
        )

        return {}

    print("\n[LANGGRAPH] Executing Target Audience Node...")

    result = run_target_audience(
        business_idea=state["business_idea"],
        location=state["location"],
        budget=state["budget"],
        revision_instruction=get_revision_instruction(
            state,
            "target_audience",
        ),
        previous_output=get_previous_output(
            state,
            "target_audience",
        ),
    )

    output = convert_to_dict(result)

    print("[LANGGRAPH] Target Audience completed.")

    return {
        "target_audience": output
    }


# ==================================================
# 4. COST ESTIMATION NODE
# ==================================================

def cost_estimation_node(state: BusinessState) -> dict:

    if not should_run_agent(state, "cost_estimation"):

        print(
            "\n[LANGGRAPH] Skipping Cost Estimation "
            "- not selected for revision."
        )

        return {}

    print("\n[LANGGRAPH] Executing Cost Estimation Node...")

    result = run_cost_estimation(
        business_idea=state["business_idea"],
        location=state["location"],
        budget=state["budget"],
        revision_instruction=get_revision_instruction(
            state,
            "cost_estimation",
        ),
        previous_output=get_previous_output(
            state,
            "cost_estimation",
        ),
    )

    output = convert_to_dict(result)

    print("[LANGGRAPH] Cost Estimation completed.")

    return {
        "cost_estimation": output
    }


# ==================================================
# 5. MARKETING STRATEGY NODE
# ==================================================

def marketing_strategy_node(state: BusinessState) -> dict:

    if not should_run_agent(state, "marketing_strategy"):

        print(
            "\n[LANGGRAPH] Skipping Marketing Strategy "
            "- not selected for revision."
        )

        return {}

    print("\n[LANGGRAPH] Executing Marketing Strategy Node...")

    budget = state["budget"]

    cost_estimation = state.get("cost_estimation")

    # Use the minimum investment estimate to calculate
    # a provisional remaining marketing budget.

    if cost_estimation:

        minimum_investment = cost_estimation.get(
            "estimated_initial_investment_min_inr",
            0,
        )

        marketing_budget = max(
            0,
            budget - minimum_investment,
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
        revision_instruction=get_revision_instruction(
            state,
            "marketing_strategy",
        ),
        previous_output=get_previous_output(
            state,
            "marketing_strategy",
        ),
    )

    output = convert_to_dict(result)

    print("[LANGGRAPH] Marketing Strategy completed.")

    return {
        "marketing_strategy": output
    }


# ==================================================
# 6. FINANCIAL ANALYSIS NODE
# ==================================================

def financial_analysis_node(state: BusinessState) -> dict:

    if not should_run_agent(state, "financial_analysis"):

        print(
            "\n[LANGGRAPH] Skipping Financial Analysis "
            "- not selected for revision."
        )

        return {}

    print("\n[LANGGRAPH] Executing Financial Analysis Node...")

    result = run_financial_analysis(
        business_idea=state["business_idea"],
        location=state["location"],
        budget=state["budget"],
        cost_estimation=state.get("cost_estimation"),
        revision_instruction=get_revision_instruction(
            state,
            "financial_analysis",
        ),
        previous_output=get_previous_output(
            state,
            "financial_analysis",
        ),
    )

    output = convert_to_dict(result)

    print("[LANGGRAPH] Financial Analysis completed.")

    return {
        "financial_analysis": output
    }


# ==================================================
# 7. CROSS-AGENT VALIDATION NODE
# ==================================================

def cross_agent_validation_node(state: BusinessState) -> dict:

    print(
        "\n[LANGGRAPH] Executing "
        "Cross-Agent Validation Node..."
    )

    business_input = get_business_input(state)

    agent_outputs = get_agent_outputs(state)

    validation_report = validate_agent_consistency(
        business_input=business_input,
        agent_outputs=agent_outputs,
    )

    print(
        "[LANGGRAPH] Cross-Agent Validation completed. "
        f"Status: {validation_report['validation_status']}"
    )

    return {
        "validation_report": validation_report
    }


# ==================================================
# 8. CRITIC REVIEW NODE
# ==================================================

def critic_review_node(state: BusinessState) -> dict:
    """
    Critic evaluates the outputs from all five specialists
    and the Cross-Agent Validation report.

    The Critic identifies quality issues and decides
    whether another revision cycle is necessary.
    """

    print("\n[LANGGRAPH] Executing Critic Review Node...")

    business_input = get_business_input(state)

    agent_outputs = get_agent_outputs(state)

    validation_report = (
        state.get("validation_report") or {}
    )

    result = run_critic_review(
        business_input=business_input,
        agent_outputs=agent_outputs,
        validation_report=validation_report,
    )

    critic_feedback = convert_to_dict(result)

    print(
        "[LANGGRAPH] Critic Review completed. "
        f"Quality Score: {critic_feedback['quality_score']}/100"
    )

    print(
        "[LANGGRAPH] Revision Required: "
        f"{critic_feedback['revision_required']}"
    )

    return {
        "critic_feedback": critic_feedback,
        "quality_score": critic_feedback["quality_score"],
    }


# ==================================================
# 9. ORCHESTRATOR NODE
# ==================================================

def orchestrator_node(state: BusinessState) -> dict:
    """
    Orchestrator examines Critic feedback and determines:

    1. Whether revisions are needed.
    2. Which specialist agents should revise their outputs.
    3. What instructions each selected specialist should follow.
    4. Whether the workflow is ready for human review.

    Revision count is incremented only when a new revision
    cycle is requested.
    """

    print("\n[LANGGRAPH] Executing Orchestrator Node...")

    business_input = get_business_input(state)

    agent_outputs = get_agent_outputs(state)

    validation_report = (
        state.get("validation_report") or {}
    )

    critic_feedback = (
        state.get("critic_feedback") or {}
    )

    revision_count = state.get("revision_count", 0)

    max_revisions = state.get("max_revisions", 2)

    result = run_orchestrator(
        business_input=business_input,
        agent_outputs=agent_outputs,
        validation_report=validation_report,
        critic_feedback=critic_feedback,
        revision_count=revision_count,
        max_revisions=max_revisions,
    )

    decision = convert_to_dict(result)

    next_revision_count = revision_count

    if decision["decision"] == "revise":
        next_revision_count += 1

    agents_to_revise = decision.get(
        "agents_to_revise",
        [],
    )

    revision_instructions = decision.get(
        "revision_instructions",
        {},
    )

    print(
        "[LANGGRAPH] Orchestrator Decision: "
        f"{decision['decision']}"
    )

    print(
        "[LANGGRAPH] Agents selected for revision: "
        f"{agents_to_revise}"
    )

    print(
        "[LANGGRAPH] Revision count: "
        f"{next_revision_count}/{max_revisions}"
    )

    return {
        "orchestrator_decision": decision,
        "agents_to_revise": agents_to_revise,
        "revision_instructions": revision_instructions,
        "revision_count": next_revision_count,
    }
