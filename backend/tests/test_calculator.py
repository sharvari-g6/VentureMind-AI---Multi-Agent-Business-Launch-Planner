
import pytest

from backend.tools.calculator import (
    calculate_revenue,
    calculate_monthly_profit,
    calculate_break_even_orders,
    calculate_roi_percent,
    check_budget_feasibility
)


def test_calculate_revenue():
    assert calculate_revenue(250, 250) == 62500


def test_calculate_monthly_profit():
    result = calculate_monthly_profit(
        price_per_order=250,
        orders=250,
        variable_cost_per_order=30,
        fixed_monthly_cost=350000
    )

    assert result == -295000


def test_calculate_break_even_orders():
    result = calculate_break_even_orders(
        price_per_order=250,
        variable_cost_per_order=30,
        fixed_monthly_cost=350000
    )

    assert result == 1591


def test_calculate_roi_percent():
    assert calculate_roi_percent(200000, 1000000) == 20


def test_calculate_negative_roi():
    assert calculate_roi_percent(-50000, 1000000) == -5


def test_check_budget_within_budget():
    result = check_budget_feasibility(400000, 1000000)

    assert result["within_budget"] is True
    assert result["surplus_or_shortfall"] == 600000


def test_check_budget_exceeded():
    result = check_budget_feasibility(1200000, 1000000)

    assert result["within_budget"] is False
    assert result["surplus_or_shortfall"] == -200000


def test_break_even_rejects_invalid_margin():
    with pytest.raises(ValueError):
        calculate_break_even_orders(30, 50, 100000)


def test_roi_rejects_zero_investment():
    with pytest.raises(ValueError):
        calculate_roi_percent(50000, 0)
