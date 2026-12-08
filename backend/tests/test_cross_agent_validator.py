
import pytest

from backend.tools.cross_agent_validator import (
    validate_agent_consistency,
)


def get_sample_data():
    business_input = {
        "business_idea": "Healthy meal subscription startup",
        "location": "Mumbai, India",
        "budget": 500000,
    }

    agent_outputs = {
        "cost_estimation": {
            "estimated_initial_investment_min_inr": 350000,
            "estimated_initial_investment_max_inr": 450000,
            "pilot_customer_target": 40,
        },
        "target_audience": {
            "pilot_customer_target": 40,
        },
        "marketing_strategy": {
            "marketing_budget_allocation": [
                "Digital ads - ₹200,000",
                "Influencer collaborations - ₹100,000",
                "Pop-up events - ₹80,000",
                "Referral program - ₹50,000",
                "Contingency - ₹70,000",
            ],
            "target_subscriptions": 500,
        },
        "financial_analysis": {
            "initial_investment_used_inr": 400000,
            "monthly_profit_inr": 17000,
            "closing_cash_inr": 25000,
        },
    }

    return business_input, agent_outputs


def test_detects_marketing_budget_exceeding_remaining_budget():
    business_input, agent_outputs = get_sample_data()

    result = validate_agent_consistency(
        business_input,
        agent_outputs,
    )

    assert result["validation_status"] == "warnings_found"
    assert result["warning_count"] >= 1
    assert result["total_marketing_allocation_inr"] == 500000
    assert (
        result["remaining_budget_after_initial_investment_inr"]
        == 50000
    )


def test_detects_initial_investment_exceeding_budget():
    business_input, agent_outputs = get_sample_data()

    agent_outputs["cost_estimation"][
        "estimated_initial_investment_max_inr"
    ] = 600000

    result = validate_agent_consistency(
        business_input,
        agent_outputs,
    )

    assert result["validation_status"] == "issues_found"
    assert result["error_count"] == 1


def test_detects_financial_investment_outside_cost_range():
    business_input, agent_outputs = get_sample_data()

    agent_outputs["financial_analysis"][
        "initial_investment_used_inr"
    ] = 300000

    result = validate_agent_consistency(
        business_input,
        agent_outputs,
    )

    assert result["validation_status"] == "issues_found"

    assert any(
        issue["category"] == "financial_investment"
        for issue in result["issues"]
    )


def test_returns_consistent_when_no_conflicts_exist():
    business_input, agent_outputs = get_sample_data()

    agent_outputs["marketing_strategy"][
        "marketing_budget_allocation"
    ] = [
        "Digital ads - ₹20,000",
        "Influencer collaborations - ₹10,000",
    ]

    agent_outputs["marketing_strategy"]["target_subscriptions"] = 40

    result = validate_agent_consistency(
        business_input,
        agent_outputs,
    )

    assert result["validation_status"] == "consistent"
    assert result["total_issues"] == 0


def test_rejects_invalid_budget():
    business_input, agent_outputs = get_sample_data()

    business_input["budget"] = -1000

    with pytest.raises(ValueError):
        validate_agent_consistency(
            business_input,
            agent_outputs,
        )


def test_detects_marketing_target_far_above_pilot_target():
    business_input, agent_outputs = get_sample_data()

    result = validate_agent_consistency(
        business_input,
        agent_outputs,
    )

    assert any(
        issue["category"] == "customer_target_consistency"
        for issue in result["issues"]
    )


def test_detects_negative_monthly_profit():
    business_input, agent_outputs = get_sample_data()

    agent_outputs["financial_analysis"][
        "monthly_profit_inr"
    ] = -136000

    result = validate_agent_consistency(
        business_input,
        agent_outputs,
    )

    issue = next(
        issue for issue in result["issues"]
        if issue["category"] == "negative_monthly_profit"
    )

    assert issue["severity"] == "warning"
    assert "₹136,000.00" in issue["message"]
    assert "monthly loss" in issue["message"]


def test_detects_negative_closing_cash():
    business_input, agent_outputs = get_sample_data()

    agent_outputs["financial_analysis"][
        "closing_cash_inr"
    ] = -36000

    result = validate_agent_consistency(
        business_input,
        agent_outputs,
    )

    issue = next(
        issue for issue in result["issues"]
        if issue["category"] == "negative_closing_cash"
    )

    assert issue["severity"] == "warning"
    assert "-₹36,000.00" in issue["message"]


def test_does_not_flag_positive_profit_or_cash():
    business_input, agent_outputs = get_sample_data()

    result = validate_agent_consistency(
        business_input,
        agent_outputs,
    )

    assert not any(
        issue["category"] == "negative_monthly_profit"
        for issue in result["issues"]
    )

    assert not any(
        issue["category"] == "negative_closing_cash"
        for issue in result["issues"]
    )


def test_accepts_zero_profit_without_loss_warning():
    business_input, agent_outputs = get_sample_data()

    agent_outputs["financial_analysis"][
        "monthly_profit_inr"
    ] = 0

    result = validate_agent_consistency(
        business_input,
        agent_outputs,
    )

    assert not any(
        issue["category"] == "negative_monthly_profit"
        for issue in result["issues"]
    )
