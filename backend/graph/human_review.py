
from typing import Any

from langgraph.types import interrupt

from backend.state import BusinessState


SPECIALIST_AGENTS = [
    "market_research",
    "target_audience",
    "cost_estimation",
    "marketing_strategy",
    "financial_analysis",
]


def human_review_node(state: BusinessState) -> dict[str, Any]:
    """
    Pause the workflow for human approval.

    Approval:
        Mark the workflow as approved.

    Rejection:
        Send human feedback to all specialist agents
        and initiate another revision cycle.

    If the maximum revision count is reached,
    stop without starting another cycle.
    """

    review_payload = {
        "business_idea": state["business_idea"],
        "location": state["location"],
        "budget": state["budget"],
        "market_research": state.get("market_research"),
        "target_audience": state.get("target_audience"),
        "cost_estimation": state.get("cost_estimation"),
        "marketing_strategy": state.get("marketing_strategy"),
        "financial_analysis": state.get("financial_analysis"),
        "validation_report": state.get("validation_report"),
        "critic_feedback": state.get("critic_feedback"),
        "quality_score": state.get("quality_score"),
        "revision_count": state.get("revision_count", 0),
    }

    human_response = interrupt({
        "type": "human_approval_required",
        "message": (
            "Please review the business proposal "
            "and approve or reject it."
        ),
        "review_data": review_payload,
    })

    if not isinstance(human_response, dict):
        raise ValueError(
            "Human review response must be a dictionary."
        )

    if "approved" not in human_response:
        raise ValueError(
            "Human review response must contain 'approved'."
        )

    approved = human_response["approved"]

    if not isinstance(approved, bool):
        raise ValueError(
            "'approved' must be a boolean value."
        )

    feedback = human_response.get("feedback", "")

    if not isinstance(feedback, str):
        raise ValueError(
            "Human feedback must be a string."
        )

    if approved:
        return {
            "human_approval": True,
            "human_feedback": feedback.strip() or None,
            "workflow_status": "approved",
            "agents_to_revise": [],
            "revision_instructions": {},
        }

    if not feedback.strip():
        raise ValueError(
            "Feedback is required when rejecting the proposal."
        )

    revision_count = state.get("revision_count", 0)
    max_revisions = state.get("max_revisions", 2)

    if revision_count >= max_revisions:
        return {
            "human_approval": False,
            "human_feedback": feedback.strip(),
            "workflow_status": "rejected_revision_limit_reached",
            "agents_to_revise": [],
            "revision_instructions": {},
        }

    revision_instructions = {
        agent: (
            "The human reviewer rejected the business proposal. "
            "Address the following feedback carefully: "
            f"{feedback.strip()}. "
            "Reassess your output and maintain consistency "
            "with the other specialist agents."
        )
        for agent in SPECIALIST_AGENTS
    }

    return {
        "human_approval": False,
        "human_feedback": feedback.strip(),
        "workflow_status": "revision_requested",
        "agents_to_revise": SPECIALIST_AGENTS,
        "revision_instructions": revision_instructions,
        "revision_count": revision_count + 1,
    }
