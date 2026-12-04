
import pytest

from backend.tools.financial_utils import (
    calculate_gross_profit_margin,
    calculate_net_profit_margin,
    project_monthly_revenue,
    calculate_cash_flow,
    run_sensitivity_analysis
)


# Gross profit margin tests

def test_calculate_gross_profit_margin():
    result = calculate_gross_profit_margin(100000, 40000)
    assert result == 60.0


def test_gross_profit_margin_can_be_negative():
    result = calculate_gross_profit_margin(100000, 120000)
    assert result == -20.0


def test_gross_profit_margin_rejects_zero_revenue():
    with pytest.raises(ValueError):
        calculate_gross_profit_margin(0, 1000)


# Net profit margin tests

def test_calculate_net_profit_margin():
    result = calculate_net_profit_margin(100000, 15000)
    assert result == 15.0


def test_net_profit_margin_handles_loss():
    result = calculate_net_profit_margin(100000, -20000)
    assert result == -20.0


def test_net_profit_margin_rejects_negative_revenue():
    with pytest.raises(ValueError):
        calculate_net_profit_margin(-100000, 15000)


# Revenue projection tests

def test_project_monthly_revenue():
    result = project_monthly_revenue(100000, 10, 3)

    assert result == [
        {"month": 1, "projected_revenue": 110000.0},
        {"month": 2, "projected_revenue": 121000.0},
        {"month": 3, "projected_revenue": 133100.0}
    ]


def test_revenue_projection_with_zero_growth():
    result = project_monthly_revenue(50000, 0, 2)

    assert result == [
        {"month": 1, "projected_revenue": 50000.0},
        {"month": 2, "projected_revenue": 50000.0}
    ]


def test_revenue_projection_rejects_invalid_months():
    with pytest.raises(ValueError):
        project_monthly_revenue(100000, 10, 0)


def test_revenue_projection_rejects_growth_of_minus_100_percent():
    with pytest.raises(ValueError):
        project_monthly_revenue(100000, -100, 3)


# Cash flow tests

def test_calculate_cash_flow():
    result = calculate_cash_flow(
        opening_cash=100000,
        cash_inflows=50000,
        cash_outflows=30000
    )

    assert result == {
        "opening_cash": 100000.0,
        "cash_inflows": 50000.0,
        "cash_outflows": 30000.0,
        "net_cash_flow": 20000.0,
        "closing_cash": 120000.0
    }


def test_cash_flow_can_result_in_negative_closing_cash():
    result = calculate_cash_flow(10000, 5000, 20000)

    assert result["net_cash_flow"] == -15000.0
    assert result["closing_cash"] == -5000.0


# Sensitivity analysis tests

def test_sensitivity_analysis():
    result = run_sensitivity_analysis(
        base_revenue=100000,
        base_variable_costs=30000,
        base_fixed_costs=40000,
        scenarios={
            "optimistic": {"revenue": 130000},
            "pessimistic": {"revenue": 80000}
        }
    )

    assert result["base_case"]["net_profit"] == 30000.0
    assert result["optimistic"]["net_profit"] == 60000.0
    assert result["pessimistic"]["net_profit"] == 10000.0


def test_sensitivity_analysis_can_override_multiple_costs():
    result = run_sensitivity_analysis(
        base_revenue=100000,
        base_variable_costs=30000,
        base_fixed_costs=40000,
        scenarios={
            "cost_reduction": {
                "variable_costs": 20000,
                "fixed_costs": 30000
            }
        }
    )

    assert result["cost_reduction"]["net_profit"] == 50000.0


def test_sensitivity_analysis_rejects_unknown_assumptions():
    with pytest.raises(ValueError):
        run_sensitivity_analysis(
            100000,
            30000,
            40000,
            {"test": {"discount_rate": 10}}
        )


def test_sensitivity_analysis_rejects_negative_costs():
    with pytest.raises(ValueError):
        run_sensitivity_analysis(
            100000,
            30000,
            40000,
            {"test": {"fixed_costs": -5000}}
        )
