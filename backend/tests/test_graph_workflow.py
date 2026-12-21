
from unittest.mock import patch

from backend.graph.workflow import (
    build_workflow,
    route_after_orchestrator,
    route_after_human_review,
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
    "agents_to_revise": [],
    "revision_instructions": {},
    "revision_count": 0,
    "max_revisions": 2,
    "human_approval": None,
    "human_feedback": None,
    "workflow_status": None,
    "final_plan": None,
}


def test_workflow_contains_all_nodes():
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
        "cross_agent_validation",
        "critic_review",
        "orchestrator",
        "human_review",
        "final_plan_generator",
    }

    assert expected_nodes.issubset(node_names)


def test_workflow_executes_nodes_in_sequence():
    execution_order = []

    def make_mock_node(node_name, output):
        def mock_node(state):
            execution_order.append(node_name)
            return output

        return mock_node

    with (
        patch(
            "backend.graph.workflow.market_research_node",
            side_effect=make_mock_node(
                "market_research",
                {"market_research": {"market_overview": "Growing market"}},
            ),
        ),
        patch(
            "backend.graph.workflow.target_audience_node",
            side_effect=make_mock_node(
                "target_audience",
                {"target_audience": {"primary_persona": "Working professionals"}},
            ),
        ),
        patch(
            "backend.graph.workflow.cost_estimation_node",
            side_effect=make_mock_node(
                "cost_estimation",
                {
                    "cost_estimation": {
                        "estimated_initial_investment_min_inr": 400000
                    }
                },
            ),
        ),
        patch(
            "backend.graph.workflow.marketing_strategy_node",
            side_effect=make_mock_node(
                "marketing_strategy",
                {
                    "marketing_strategy": {
                        "brand_positioning": "Affordable healthy meals"
                    }
                },
            ),
        ),
        patch(
            "backend.graph.workflow.financial_analysis_node",
            side_effect=make_mock_node(
                "financial_analysis",
                {"financial_analysis": {"estimated_monthly_revenue": 300000}},
            ),
        ),
        patch(
            "backend.graph.workflow.cross_agent_validation_node",
            side_effect=make_mock_node(
                "cross_agent_validation",
                {
                    "validation_report": {
                        "status": "passed",
                        "errors": [],
                        "warnings": [],
                    }
                },
            ),
        ),
        patch(
            "backend.graph.workflow.critic_review_node",
            side_effect=make_mock_node(
                "critic_review",
                {
                    "critic_feedback": {
                        "quality_score": 90,
                        "review_status": "ready_for_human_review",
                        "revision_required": False,
                    },
                    "quality_score": 90,
                },
            ),
        ),
        patch(
            "backend.graph.workflow.orchestrator_node",
            side_effect=make_mock_node(
                "orchestrator",
                {
                    "orchestrator_decision": {
                        "decision": "ready_for_human_review",
                        "reasoning_summary": "All agents completed successfully.",
                    },
                    "agents_to_revise": [],
                    "revision_instructions": {},
                    "revision_count": 0,
                },
            ),
        ),
        patch(
            "backend.graph.workflow.human_review_node",
            side_effect=make_mock_node(
                "human_review",
                {
                    "human_approval": True,
                    "human_feedback": None,
                    "workflow_status": "approved",
                    "agents_to_revise": [],
                    "revision_instructions": {},
                },
            ),
        ),
        patch(
            "backend.graph.workflow.final_plan_generator_node",
            side_effect=make_mock_node(
                "final_plan_generator",
                {
                    "final_plan": {
                        "executive_summary": {
                            "business_name": "Healthy Meal Subscription"
                        }
                    },
                    "workflow_status": "completed",
                },
            ),
        ),
    ):
        graph = build_workflow()
        result = graph.invoke(TEST_STATE)

    assert execution_order == [
        "market_research",
        "target_audience",
        "cost_estimation",
        "marketing_strategy",
        "financial_analysis",
        "cross_agent_validation",
        "critic_review",
        "orchestrator",
        "human_review",
        "final_plan_generator",
    ]

    assert result["market_research"]["market_overview"] == "Growing market"
    assert result["target_audience"]["primary_persona"] == "Working professionals"
    assert result["cost_estimation"]["estimated_initial_investment_min_inr"] == 400000
    assert result["marketing_strategy"]["brand_positioning"] == "Affordable healthy meals"
    assert result["financial_analysis"]["estimated_monthly_revenue"] == 300000
    assert result["validation_report"]["status"] == "passed"
    assert result["quality_score"] == 90
    assert result["orchestrator_decision"]["decision"] == "ready_for_human_review"
    assert result["human_approval"] is True
    assert result["workflow_status"] == "completed"
    assert result["final_plan"]["executive_summary"]["business_name"] == (
        "Healthy Meal Subscription"
    )


def test_route_after_human_review_rejects_missing_agents():
    state = {
        "workflow_status": "revision_requested",
        "agents_to_revise": [],
    }

    try:
        route_after_human_review(state)
        assert False, "Expected ValueError for missing revision agents"
    except ValueError as exc:
        assert "no specialist agents were selected" in str(exc)


def test_route_after_orchestrator_sends_ready_proposal_to_human_review():
    state = {
        "orchestrator_decision": {
            "decision": "ready_for_human_review"
        },
        "agents_to_revise": [],
    }

    assert route_after_orchestrator(state) == "human_review"


def test_route_after_orchestrator_rejects_revision_without_agents():
    state = {
        "orchestrator_decision": {"decision": "revise"},
        "agents_to_revise": [],
    }

    try:
        route_after_orchestrator(state)
        assert False, "Expected ValueError for missing revision agents"
    except ValueError as exc:
        assert "did not select any specialist agents" in str(exc)


def test_route_after_orchestrator_rejects_invalid_decision():
    state = {
        "orchestrator_decision": {"decision": "invalid_decision"},
        "agents_to_revise": [],
    }

    try:
        route_after_orchestrator(state)
        assert False, "Expected ValueError for invalid decision"
    except ValueError as exc:
        assert "Invalid Orchestrator decision" in str(exc)


def test_route_after_human_review_generates_final_plan_when_approved():
    state = {
        "workflow_status": "approved",
        "human_approval": True,
        "agents_to_revise": [],
    }

    assert route_after_human_review(state) == "generate_final_plan"


def test_route_after_human_review_restarts_on_rejection():
    state = {
        "workflow_status": "revision_requested",
        "agents_to_revise": [
            "market_research",
            "target_audience",
            "cost_estimation",
            "marketing_strategy",
            "financial_analysis",
        ],
    }

    assert route_after_human_review(state) == "revise"


def test_route_after_human_review_stops_at_revision_limit():
    state = {
        "workflow_status": "rejected_revision_limit_reached",
        "agents_to_revise": [],
    }

    assert route_after_human_review(state) == "end"


def test_route_after_human_review_rejects_invalid_status():
    state = {
        "workflow_status": "invalid_status",
        "agents_to_revise": [],
    }

    try:
        route_after_human_review(state)
        assert False, "Expected ValueError for invalid workflow status"
    except ValueError as exc:
        assert "Invalid Human Review status" in str(exc)


def test_workflow_repeats_when_orchestrator_requests_revision():
    execution_order = []
    orchestrator_calls = []
    final_plan_calls = []

    def make_mock_node(node_name, output_key, output_value):
        def mock_node(state):
            execution_order.append(node_name)
            return {output_key: output_value}

        return mock_node

    def mock_orchestrator(state):
        orchestrator_calls.append("orchestrator")
        execution_order.append("orchestrator")

        if len(orchestrator_calls) == 1:
            return {
                "orchestrator_decision": {
                    "decision": "revise",
                    "reasoning_summary": "Market research needs improvement.",
                },
                "agents_to_revise": ["market_research"],
                "revision_instructions": {
                    "market_research": "Provide more specific market evidence."
                },
                "revision_count": 1,
            }

        return {
            "orchestrator_decision": {
                "decision": "ready_for_human_review",
                "reasoning_summary": "Revision cycle completed.",
            },
            "agents_to_revise": [],
            "revision_instructions": {},
            "revision_count": 1,
        }

    def mock_human_review(state):
        execution_order.append("human_review")
        return {
            "human_approval": True,
            "human_feedback": None,
            "workflow_status": "approved",
            "agents_to_revise": [],
            "revision_instructions": {},
        }

    def mock_final_plan_generator(state):
        final_plan_calls.append(state.copy())
        execution_order.append("final_plan_generator")

        return {
            "final_plan": {
                "executive_summary": {
                    "business_name": "Healthy Meal Subscription"
                }
            },
            "workflow_status": "completed",
        }

    with (
        patch(
            "backend.graph.workflow.market_research_node",
            side_effect=make_mock_node(
                "market_research",
                "market_research",
                {"market_overview": "Updated"},
            ),
        ),
        patch(
            "backend.graph.workflow.target_audience_node",
            side_effect=make_mock_node(
                "target_audience",
                "target_audience",
                {"primary_persona": "Working professionals"},
            ),
        ),
        patch(
            "backend.graph.workflow.cost_estimation_node",
            side_effect=make_mock_node(
                "cost_estimation",
                "cost_estimation",
                {"estimated_initial_investment_min_inr": 400000},
            ),
        ),
        patch(
            "backend.graph.workflow.marketing_strategy_node",
            side_effect=make_mock_node(
                "marketing_strategy",
                "marketing_strategy",
                {"brand_positioning": "Affordable healthy meals"},
            ),
        ),
        patch(
            "backend.graph.workflow.financial_analysis_node",
            side_effect=make_mock_node(
                "financial_analysis",
                "financial_analysis",
                {"estimated_monthly_revenue": 300000},
            ),
        ),
        patch(
            "backend.graph.workflow.cross_agent_validation_node",
            side_effect=make_mock_node(
                "cross_agent_validation",
                "validation_report",
                {"status": "passed", "errors": [], "warnings": []},
            ),
        ),
        patch(
            "backend.graph.workflow.critic_review_node",
            side_effect=make_mock_node(
                "critic_review",
                "critic_feedback",
                {"review_status": "ready_for_human_review"},
            ),
        ),
        patch(
            "backend.graph.workflow.orchestrator_node",
            side_effect=mock_orchestrator,
        ),
        patch(
            "backend.graph.workflow.human_review_node",
            side_effect=mock_human_review,
        ),
        patch(
            "backend.graph.workflow.final_plan_generator_node",
            side_effect=mock_final_plan_generator,
        ),
    ):
        graph = build_workflow()
        result = graph.invoke(TEST_STATE)

    # Two orchestrator cycles: initial execution and revision execution.
    assert len(orchestrator_calls) == 2

    assert execution_order.count("market_research") == 2
    assert execution_order.count("cross_agent_validation") == 2
    assert execution_order.count("critic_review") == 2
    assert execution_order.count("orchestrator") == 2
    assert execution_order.count("human_review") == 1

    # The final plan must be generated exactly once, after human approval.
    assert len(final_plan_calls) == 1
    assert execution_order[-2:] == [
        "human_review",
        "final_plan_generator",
    ]

    assert final_plan_calls[0]["human_approval"] is True
    assert final_plan_calls[0]["workflow_status"] == "approved"

    assert result["orchestrator_decision"]["decision"] == "ready_for_human_review"
    assert result["human_approval"] is True
    assert result["workflow_status"] == "completed"
    assert result["final_plan"]["executive_summary"]["business_name"] == (
        "Healthy Meal Subscription"
    )



