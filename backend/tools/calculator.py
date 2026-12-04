
import math


def _validate_non_negative(**values):
    """Validate that all supplied financial values are finite and non-negative."""
    for name, value in values.items():
        if not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a number.")

        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite, non-negative number.")


def calculate_revenue(price_per_order: float, orders: int) -> float:
    """Calculate revenue from the selling price and number of orders."""
    _validate_non_negative(price_per_order=price_per_order, orders=orders)

    if not isinstance(orders, int):
        raise TypeError("orders must be an integer.")

    return round(price_per_order * orders, 2)


def calculate_monthly_profit(
    price_per_order: float,
    orders: int,
    variable_cost_per_order: float,
    fixed_monthly_cost: float
) -> float:
    """Calculate monthly profit or loss."""
    _validate_non_negative(
        price_per_order=price_per_order,
        orders=orders,
        variable_cost_per_order=variable_cost_per_order,
        fixed_monthly_cost=fixed_monthly_cost
    )

    if not isinstance(orders, int):
        raise TypeError("orders must be an integer.")

    revenue = price_per_order * orders
    variable_cost = variable_cost_per_order * orders

    profit = revenue - variable_cost - fixed_monthly_cost

    return round(profit, 2)


def calculate_break_even_orders(
    price_per_order: float,
    variable_cost_per_order: float,
    fixed_monthly_cost: float
) -> int:
    """Calculate the minimum orders required to break even."""
    _validate_non_negative(
        price_per_order=price_per_order,
        variable_cost_per_order=variable_cost_per_order,
        fixed_monthly_cost=fixed_monthly_cost
    )

    contribution_per_order = price_per_order - variable_cost_per_order

    if contribution_per_order <= 0:
        raise ValueError(
            "Selling price must be greater than variable cost per order."
        )

    return math.ceil(fixed_monthly_cost / contribution_per_order)


def calculate_roi_percent(
    net_profit: float,
    initial_investment: float
) -> float:
    """Calculate ROI as a percentage."""
    _validate_non_negative(initial_investment=initial_investment)

    if not isinstance(net_profit, (int, float)):
        raise TypeError("net_profit must be a number.")

    if not math.isfinite(net_profit):
        raise ValueError("net_profit must be finite.")

    if initial_investment == 0:
        raise ValueError("Initial investment must be greater than zero.")

    return round((net_profit / initial_investment) * 100, 2)


def check_budget_feasibility(
    estimated_cost: float,
    available_budget: float
) -> dict:
    """Check whether estimated costs fit within the available budget."""
    _validate_non_negative(
        estimated_cost=estimated_cost,
        available_budget=available_budget
    )

    difference = available_budget - estimated_cost

    return {
        "within_budget": difference >= 0,
        "surplus_or_shortfall": round(difference, 2)
    }
