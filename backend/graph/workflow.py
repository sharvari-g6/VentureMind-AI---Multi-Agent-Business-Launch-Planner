
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

from backend.state import BusinessState

from backend.graph.nodes import (
    market_research_node,
    target_audience_node,
    cost_estimation_node,
    marketing_strategy_node,
    financial_analysis_node,
    cross_agent_validation_node,
    critic_review_node,
    orchestrator_node,
)

from backend.graph.human_review import human_review_node
from backend.agents.final_plan_generator import (
    generate_final_business_plan,
)


# ==================================================
# FINAL BUSINESS PLAN NODE
# ==================================================

def final_plan_generator_node(state: BusinessState) -> dict:
    """
    Generate the final business plan after human approval.

    The generator independently verifies that human approval
    has been received before producing the final plan.
    """

    print("\n[LANGGRAPH] Human approval confirmed.")
    print("[LANGGRAPH] Generating the final business launch plan...")

    return generate_final_business_plan(state)


# ==================================================
# ROUTING AFTER ORCHESTRATOR
# ==================================================

def route_after_orchestrator(state: BusinessState) -> str:
    """
    Decide whether to revise specialist outputs
    or proceed to Human Review.
    """

    decision = state.get("orchestrator_decision") or {}
    orchestrator_status = decision.get("decision")

    if orchestrator_status == "revise":

        agents_to_revise = state.get("agents_to_revise") or []

        if not agents_to_revise:
            raise ValueError(
                "Orchestrator requested revision but did not "
                "select any specialist agents."
            )

        print("\n[LANGGRAPH] Revision cycle triggered.")
        print(f"[LANGGRAPH] Selected agents: {agents_to_revise}")

        return "revise"

    if orchestrator_status == "ready_for_human_review":

        print(
            "\n[LANGGRAPH] Specialist review completed. "
            "Proceeding to Human Review."
        )

        return "human_review"

    raise ValueError(
        "Invalid Orchestrator decision: "
        f"{orchestrator_status}"
    )


# ==================================================
# ROUTING AFTER HUMAN REVIEW
# ==================================================

def route_after_human_review(state: BusinessState) -> str:
    """
    Decide what happens after human review.

    revision_requested:
        Restart specialist execution.

    approved:
        Generate the final business plan.

    rejected_revision_limit_reached:
        Stop because no more revisions are allowed.
    """

    workflow_status = state.get("workflow_status")

    if workflow_status == "revision_requested":

        agents_to_revise = state.get("agents_to_revise") or []

        if not agents_to_revise:
            raise ValueError(
                "Human requested revision but no specialist "
                "agents were selected."
            )

        print("\n[LANGGRAPH] Human revision requested.")
        print(f"[LANGGRAPH] Feedback: {state.get('human_feedback')}")

        return "revise"

    if workflow_status == "approved":

        if state.get("human_approval") is not True:
            raise ValueError(
                "Workflow status is approved, but explicit "
                "human approval is missing."
            )

        print("\n[LANGGRAPH] Human approval received.")
        print("[LANGGRAPH] Proceeding to final plan generation.")

        return "generate_final_plan"

    if workflow_status == "rejected_revision_limit_reached":
        print(
            "\n[LANGGRAPH] Human rejected the proposal, "
            "but the revision limit has been reached."
        )
        return "end"

    raise ValueError(
        f"Invalid Human Review status: {workflow_status}"
    )


# ==================================================
# BUILD LANGGRAPH WORKFLOW
# ==================================================

def build_workflow(checkpointer=None):

    workflow = StateGraph(BusinessState)

    # --------------------------------------------------
    # SPECIALIST NODES
    # --------------------------------------------------

    workflow.add_node("market_research", market_research_node)
    workflow.add_node("target_audience", target_audience_node)
    workflow.add_node("cost_estimation", cost_estimation_node)
    workflow.add_node("marketing_strategy", marketing_strategy_node)
    workflow.add_node("financial_analysis", financial_analysis_node)

    # --------------------------------------------------
    # VALIDATION AND REVIEW NODES
    # --------------------------------------------------

    workflow.add_node(
        "cross_agent_validation",
        cross_agent_validation_node,
    )

    workflow.add_node(
        "critic_review",
        critic_review_node,
    )

    workflow.add_node(
        "orchestrator",
        orchestrator_node,
    )

    workflow.add_node(
        "human_review",
        human_review_node,
    )

    # --------------------------------------------------
    # FINAL PLAN GENERATION NODE
    # --------------------------------------------------

    workflow.add_node(
        "final_plan_generator",
        final_plan_generator_node,
    )

    # --------------------------------------------------
    # INITIAL EXECUTION
    # --------------------------------------------------

    workflow.add_edge(START, "market_research")

    # --------------------------------------------------
    # SPECIALIST EXECUTION ORDER
    # --------------------------------------------------

    workflow.add_edge("market_research", "target_audience")
    workflow.add_edge("target_audience", "cost_estimation")
    workflow.add_edge("cost_estimation", "marketing_strategy")
    workflow.add_edge("marketing_strategy", "financial_analysis")

    # --------------------------------------------------
    # VALIDATION AND CRITIC REVIEW
    # --------------------------------------------------

    workflow.add_edge(
        "financial_analysis",
        "cross_agent_validation",
    )

    workflow.add_edge(
        "cross_agent_validation",
        "critic_review",
    )

    workflow.add_edge(
        "critic_review",
        "orchestrator",
    )

    # --------------------------------------------------
    # ORCHESTRATOR ROUTING
    # --------------------------------------------------

    workflow.add_conditional_edges(
        "orchestrator",
        route_after_orchestrator,
        {
            "revise": "market_research",
            "human_review": "human_review",
        },
    )

    # --------------------------------------------------
    # HUMAN REVIEW ROUTING
    # --------------------------------------------------

    workflow.add_conditional_edges(
        "human_review",
        route_after_human_review,
        {
            "revise": "market_research",
            "generate_final_plan": "final_plan_generator",
            "end": END,
        },
    )

    # --------------------------------------------------
    # FINAL PLAN COMPLETION
    # --------------------------------------------------

    workflow.add_edge(
        "final_plan_generator",
        END,
    )

    # --------------------------------------------------
    # COMPILE WORKFLOW
    # --------------------------------------------------

    return workflow.compile(checkpointer=checkpointer)


# ==================================================
# COMPILED WORKFLOW WITH CHECKPOINTING
# ==================================================

memory_saver = MemorySaver()

business_graph = build_workflow(
    checkpointer=memory_saver
)
