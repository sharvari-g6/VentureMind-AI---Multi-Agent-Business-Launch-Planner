
from contextlib import ExitStack
from unittest.mock import patch

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from backend.graph.workflow import build_workflow


# --------------------------------------------------
# TEST INPUT
# --------------------------------------------------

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
    "agents_to_revise": [],
    "revision_instructions": {},

    "revision_count": 0,
    "max_revisions": 2,

    "human_approval": None,
    "human_feedback": None,

    "workflow_status": None,
    "final_plan": None,
}


# --------------------------------------------------
# MOCK NODE HELPER
# --------------------------------------------------

def make_mock_node(output):
    """
    Returns a mock LangGraph node that produces
    a predefined output without calling an LLM.
    """

    def mock_node(state):
        return output

    return mock_node


# --------------------------------------------------
# MOCK OUTPUTS
# --------------------------------------------------

def mock_market_research():
    return {
        "market_research": {
            "market_overview": "Growing healthy food market",
            "market_trends": [
                "Healthy eating",
                "Meal subscriptions",
            ],
            "competitor_analysis": "Moderate competition",
        }
    }


def mock_target_audience():
    return {
        "target_audience": {
            "target_segments": [
                "Working professionals",
                "Health-conscious individuals",
            ],
            "primary_persona": "Working professionals",
        }
    }


def mock_cost_estimation():
    return {
        "cost_estimation": {
            "estimated_initial_investment_min_inr": 400000,
            "estimated_initial_investment_max_inr": 450000,
        }
    }


def mock_marketing_strategy():
    return {
        "marketing_strategy": {
            "brand_positioning": "Affordable healthy meals",
            "marketing_budget_allocation": [
                "Digital advertising",
                "Influencer marketing",
            ],
        }
    }


def mock_financial_analysis():
    return {
        "financial_analysis": {
            "estimated_monthly_revenue": 300000,
            "estimated_monthly_profit": 50000,
        }
    }


def mock_validation():
    return {
        "validation_report": {
            "status": "passed",
            "errors": [],
            "warnings": [],
        }
    }


def mock_critic():
    return {
        "critic_feedback": {
            "quality_score": 90,
            "review_status": "ready_for_human_review",
            "revision_required": False,
            "feedback": "All specialist outputs are satisfactory.",
        },
        "quality_score": 90,
    }


def mock_orchestrator():
    return {
        "orchestrator_decision": {
            "decision": "ready_for_human_review",
            "reasoning_summary": (
                "All agents completed successfully."
            ),
        },
        "agents_to_revise": [],
        "revision_instructions": {},
    }


def mock_final_plan():
    return {
        "final_plan": {
            "executive_summary": {
                "business_name": "Healthy Meal Subscription",
                "business_overview": (
                    "A healthy meal subscription startup in Mumbai."
                ),
            },
            "final_recommendations": [
                "Finalize suppliers.",
                "Launch the subscription service.",
            ],
        },
        "workflow_status": "completed",
    }


# --------------------------------------------------
# MOCK ALL SPECIALIST AND REVIEW NODES
# --------------------------------------------------

def mocked_workflow_nodes():
    """
    Returns patches for node references imported
    inside backend.graph.workflow.

    Human Review is deliberately NOT mocked.
    Final Plan Generator is mocked separately.
    """

    return (
        patch(
            "backend.graph.workflow.market_research_node",
            side_effect=make_mock_node(mock_market_research()),
        ),
        patch(
            "backend.graph.workflow.target_audience_node",
            side_effect=make_mock_node(mock_target_audience()),
        ),
        patch(
            "backend.graph.workflow.cost_estimation_node",
            side_effect=make_mock_node(mock_cost_estimation()),
        ),
        patch(
            "backend.graph.workflow.marketing_strategy_node",
            side_effect=make_mock_node(mock_marketing_strategy()),
        ),
        patch(
            "backend.graph.workflow.financial_analysis_node",
            side_effect=make_mock_node(mock_financial_analysis()),
        ),
        patch(
            "backend.graph.workflow.cross_agent_validation_node",
            side_effect=make_mock_node(mock_validation()),
        ),
        patch(
            "backend.graph.workflow.critic_review_node",
            side_effect=make_mock_node(mock_critic()),
        ),
        patch(
            "backend.graph.workflow.orchestrator_node",
            side_effect=make_mock_node(mock_orchestrator()),
        ),
    )


# --------------------------------------------------
# TEST 1: HUMAN APPROVAL AND FINAL PLAN GENERATION
# --------------------------------------------------

def test_workflow_pauses_and_resumes_after_human_approval():

    checkpointer = MemorySaver()

    config = {
        "configurable": {
            "thread_id": "human-review-approval-test"
        }
    }

    with ExitStack() as stack:

        for mock_patch in mocked_workflow_nodes():
            stack.enter_context(mock_patch)

        # Mock final plan generation to avoid a real Groq call.
        final_plan_mock = stack.enter_context(
            patch(
                "backend.graph.workflow.final_plan_generator_node",
                side_effect=make_mock_node(mock_final_plan()),
            )
        )

        graph = build_workflow(
            checkpointer=checkpointer
        )

        # --------------------------------------------------
        # FIRST INVOCATION: WORKFLOW SHOULD PAUSE
        # --------------------------------------------------

        result = graph.invoke(
            TEST_STATE,
            config=config,
        )

        assert "__interrupt__" in result
        assert len(result["__interrupt__"]) == 1

        interrupt_data = result["__interrupt__"][0].value

        assert (
            interrupt_data["type"]
            == "human_approval_required"
        )

        review_data = interrupt_data["review_data"]

        assert (
            review_data["business_idea"]
            == "Healthy meal subscription startup"
        )

        assert review_data["location"] == "Mumbai, India"
        assert review_data["budget"] == 500000.0

        # The workflow must be paused at Human Review.
        assert graph.get_state(config).next == ("human_review",)

        # Final plan must not be generated before approval.
        final_plan_mock.assert_not_called()

        # --------------------------------------------------
        # SECOND INVOCATION: RESUME WITH APPROVAL
        # --------------------------------------------------

        resumed_result = graph.invoke(
            Command(
                resume={
                    "approved": True,
                    "feedback": "The proposal looks good.",
                }
            ),
            config=config,
        )

        # --------------------------------------------------
        # VERIFY HUMAN APPROVAL
        # --------------------------------------------------

        assert resumed_result["human_approval"] is True

        assert (
            resumed_result["human_feedback"]
            == "The proposal looks good."
        )

        # --------------------------------------------------
        # VERIFY FINAL PLAN GENERATION
        # --------------------------------------------------

        final_plan_mock.assert_called_once()

        assert resumed_result["final_plan"] is not None

        assert (
            resumed_result["final_plan"]["executive_summary"]["business_name"]
            == "Healthy Meal Subscription"
        )

        assert resumed_result["workflow_status"] == "completed"

        # The workflow must have finished.
        assert graph.get_state(config).next == ()


# --------------------------------------------------
# TEST 2: HUMAN REJECTION AND SPECIALIST REVISION
# --------------------------------------------------

def test_workflow_revises_specialists_after_human_rejection():

    checkpointer = MemorySaver()

    config = {
        "configurable": {
            "thread_id": "human-review-revision-test"
        }
    }

    with (
        patch(
            "backend.graph.workflow.market_research_node",
            side_effect=make_mock_node(mock_market_research()),
        ) as market_mock,

        patch(
            "backend.graph.workflow.target_audience_node",
            side_effect=make_mock_node(mock_target_audience()),
        ) as audience_mock,

        patch(
            "backend.graph.workflow.cost_estimation_node",
            side_effect=make_mock_node(mock_cost_estimation()),
        ) as cost_mock,

        patch(
            "backend.graph.workflow.marketing_strategy_node",
            side_effect=make_mock_node(mock_marketing_strategy()),
        ) as marketing_mock,

        patch(
            "backend.graph.workflow.financial_analysis_node",
            side_effect=make_mock_node(mock_financial_analysis()),
        ) as finance_mock,

        patch(
            "backend.graph.workflow.cross_agent_validation_node",
            side_effect=make_mock_node(mock_validation()),
        ),

        patch(
            "backend.graph.workflow.critic_review_node",
            side_effect=make_mock_node(mock_critic()),
        ),

        patch(
            "backend.graph.workflow.orchestrator_node",
            side_effect=make_mock_node(mock_orchestrator()),
        ),

        patch(
            "backend.graph.workflow.final_plan_generator_node",
            side_effect=make_mock_node(mock_final_plan()),
        ) as final_plan_mock,
    ):

        graph = build_workflow(
            checkpointer=checkpointer
        )

        # --------------------------------------------------
        # FIRST INVOCATION: REACH HUMAN REVIEW
        # --------------------------------------------------

        first_result = graph.invoke(
            TEST_STATE,
            config=config,
        )

        assert "__interrupt__" in first_result
        assert len(first_result["__interrupt__"]) == 1

        first_interrupt = first_result["__interrupt__"][0].value

        assert (
            first_interrupt["type"]
            == "human_approval_required"
        )

        # All specialists should have run once.

        assert market_mock.call_count == 1
        assert audience_mock.call_count == 1
        assert cost_mock.call_count == 1
        assert marketing_mock.call_count == 1
        assert finance_mock.call_count == 1

        # Final plan must not be generated before approval.
        final_plan_mock.assert_not_called()

        # --------------------------------------------------
        # SECOND INVOCATION: REJECT AND REQUEST REVISION
        # --------------------------------------------------

        revision_feedback = (
            "Please improve the market research, "
            "cost estimates, marketing strategy, "
            "target audience, and financial projections."
        )

        revision_result = graph.invoke(
            Command(
                resume={
                    "approved": False,
                    "feedback": revision_feedback,
                }
            ),
            config=config,
        )

        # The workflow should run the revision loop
        # and pause again at Human Review.

        assert "__interrupt__" in revision_result
        assert len(revision_result["__interrupt__"]) == 1

        second_interrupt = revision_result["__interrupt__"][0].value

        assert (
            second_interrupt["type"]
            == "human_approval_required"
        )

        second_review_data = second_interrupt["review_data"]

        # --------------------------------------------------
        # VERIFY REVISION COUNT
        # --------------------------------------------------

        assert second_review_data["revision_count"] == 1

        # --------------------------------------------------
        # VERIFY HUMAN FEEDBACK
        # --------------------------------------------------

        current_state = graph.get_state(config).values

        assert current_state["human_approval"] is False

        assert (
            current_state["human_feedback"]
            == revision_feedback
        )

        assert current_state["revision_count"] == 1

        assert (
            current_state["workflow_status"]
            == "revision_requested"
        )

        # --------------------------------------------------
        # VERIFY ALL FIVE SPECIALISTS RAN AGAIN
        # --------------------------------------------------

        assert market_mock.call_count == 2
        assert audience_mock.call_count == 2
        assert cost_mock.call_count == 2
        assert marketing_mock.call_count == 2
        assert finance_mock.call_count == 2

        # --------------------------------------------------
        # VERIFY FINAL PLAN WAS NOT GENERATED
        # --------------------------------------------------

        final_plan_mock.assert_not_called()

        # Workflow should be waiting for another review.
        assert graph.get_state(config).next == ("human_review",)
