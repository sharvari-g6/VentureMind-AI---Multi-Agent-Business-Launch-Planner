
import math
from typing import Any


def _validate_number(name: str, value: float) -> float:
    """Validate that a value is a finite number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number.")

    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")

    return float(value)


def _validate_non_negative(name: str, value: float) -> float:
    """Validate that a number is zero or positive."""
    value = _validate_number(name, value)

    if value < 0:
        raise ValueError(f"{name} cannot be negative.")

    return value


def _validate_positive(name: str, value: float) -> float:
    """Validate that a number is greater than zero."""
    value = _validate_number(name, value)

    if value <= 0:
        raise ValueError(f"{name} must be greater than zero.")

    return value


def calculate_gross_profit_margin(
    revenue: float,
    cost_of_goods_sold: float
) -> float:
    """
    Calculate gross profit margin as a percentage.

    Gross Profit Margin = ((Revenue - COGS) / Revenue) * 100
    """
    revenue = _validate_positive("Revenue", revenue)
    cost_of_goods_sold = _validate_non_negative(
        "Cost of goods sold",
        cost_of_goods_sold
    )

    gross_profit = revenue - cost_of_goods_sold

    return round((gross_profit / revenue) * 100, 2)


def calculate_net_profit_margin(
    revenue: float,
    net_profit: float
) -> float:
    """
    Calculate net profit margin as a percentage.

    Net Profit Margin = (Net Profit / Revenue) * 100
    Net profit may be negative when the business operates at a loss.
    """
    revenue = _validate_positive("Revenue", revenue)
    net_profit = _validate_number("Net profit", net_profit)

    return round((net_profit / revenue) * 100, 2)


def project_monthly_revenue(
    starting_monthly_revenue: float,
    monthly_growth_rate_percent: float,
    months: int
) -> list[dict[str, Any]]:
    """
    Project monthly revenue using a constant monthly growth rate.

    Month 1 applies the growth rate to the starting revenue.
    Example: ₹1,00,000 with 10% growth -> Month 1: ₹1,10,000.
    """
    starting_monthly_revenue = _validate_non_negative(
        "Starting monthly revenue",
        starting_monthly_revenue
    )

    growth_rate = _validate_number(
        "Monthly growth rate",
        monthly_growth_rate_percent
    )

    if growth_rate <= -100:
        raise ValueError("Monthly growth rate must be greater than -100%.")

    if isinstance(months, bool) or not isinstance(months, int):
        raise ValueError("Months must be an integer.")

    if months <= 0:
        raise ValueError("Months must be greater than zero.")

    growth_multiplier = 1 + (growth_rate / 100)
    projections = []

    revenue = starting_monthly_revenue

    for month in range(1, months + 1):
        revenue *= growth_multiplier

        projections.append({
            "month": month,
            "projected_revenue": round(revenue, 2)
        })

    return projections


def calculate_cash_flow(
    opening_cash: float,
    cash_inflows: float,
    cash_outflows: float
) -> dict[str, float]:
    """
    Calculate net cash flow and closing cash balance.

    Net Cash Flow = Cash Inflows - Cash Outflows
    Closing Cash = Opening Cash + Net Cash Flow
    """
    opening_cash = _validate_non_negative("Opening cash", opening_cash)
    cash_inflows = _validate_non_negative("Cash inflows", cash_inflows)
    cash_outflows = _validate_non_negative("Cash outflows", cash_outflows)

    net_cash_flow = cash_inflows - cash_outflows
    closing_cash = opening_cash + net_cash_flow

    return {
        "opening_cash": round(opening_cash, 2),
        "cash_inflows": round(cash_inflows, 2),
        "cash_outflows": round(cash_outflows, 2),
        "net_cash_flow": round(net_cash_flow, 2),
        "closing_cash": round(closing_cash, 2)
    }


def run_sensitivity_analysis(
    base_revenue: float,
    base_variable_costs: float,
    base_fixed_costs: float,
    scenarios: dict[str, dict[str, float]]
) -> dict[str, dict[str, float]]:
    """
    Compare alternative financial scenarios against a base case.

    Each scenario can override revenue, variable_costs, and/or
    fixed_costs. Any omitted value uses the base-case value.

    Net Profit = Revenue - Variable Costs - Fixed Costs
    """
    base_revenue = _validate_non_negative("Base revenue", base_revenue)
    base_variable_costs = _validate_non_negative(
        "Base variable costs",
        base_variable_costs
    )
    base_fixed_costs = _validate_non_negative(
        "Base fixed costs",
        base_fixed_costs
    )

    if not isinstance(scenarios, dict):
        raise ValueError("Scenarios must be a dictionary.")

    allowed_keys = {"revenue", "variable_costs", "fixed_costs"}

    results = {}

    def calculate_result(
        revenue: float,
        variable_costs: float,
        fixed_costs: float
    ) -> dict[str, float]:
        net_profit = revenue - variable_costs - fixed_costs

        margin = (
            (net_profit / revenue) * 100
            if revenue > 0
            else 0.0
        )

        return {
            "revenue": round(revenue, 2),
            "variable_costs": round(variable_costs, 2),
            "fixed_costs": round(fixed_costs, 2),
            "net_profit": round(net_profit, 2),
            "net_profit_margin_percent": round(margin, 2)
        }

    results["base_case"] = calculate_result(
        base_revenue,
        base_variable_costs,
        base_fixed_costs
    )

    for scenario_name, assumptions in scenarios.items():
        if not isinstance(scenario_name, str) or not scenario_name.strip():
            raise ValueError("Scenario names must be non-empty strings.")

        if scenario_name == "base_case":
            raise ValueError("'base_case' is a reserved scenario name.")

        if not isinstance(assumptions, dict):
            raise ValueError(
                f"Assumptions for '{scenario_name}' must be a dictionary."
            )

        unknown_keys = set(assumptions) - allowed_keys

        if unknown_keys:
            raise ValueError(
                f"Unknown assumptions for '{scenario_name}': "
                f"{', '.join(sorted(unknown_keys))}"
            )

        revenue = _validate_non_negative(
            "Revenue",
            assumptions.get("revenue", base_revenue)
        )

        variable_costs = _validate_non_negative(
            "Variable costs",
            assumptions.get("variable_costs", base_variable_costs)
        )

        fixed_costs = _validate_non_negative(
            "Fixed costs",
            assumptions.get("fixed_costs", base_fixed_costs)
        )

        results[scenario_name] = calculate_result(
            revenue,
            variable_costs,
            fixed_costs
        )

    return results
