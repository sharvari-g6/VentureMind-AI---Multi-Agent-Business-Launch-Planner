import math
import re
from typing import Any


def _to_dict(value: Any) -> dict:
    """Convert a Pydantic model or dictionary into a dictionary."""
    if isinstance(value, dict):
        return value

    if hasattr(value, "model_dump"):
        return value.model_dump()

    return {}


def _extract_amount(text: str) -> float | None:
    """
    Extract a rupee amount from text.

    Examples:
        'Digital ads – ₹200,000' -> 200000
        'Influencer marketing - 50000' -> 50000
    """
    if not isinstance(text, str):
        return None

    match = re.search(
        r"₹?\s*([\d,]+(?:\.\d+)?)",
        text
    )

    if not match:
        return None

    try:
        amount = float(match.group(1).replace(",", ""))

        if math.isfinite(amount) and amount >= 0:
            return amount

    except ValueError:
        pass

    return None


def _add_issue(
    issues: list,
    severity: str,
    category: str,
    message: str,
    recommendation: str,
):
    issues.append({
        "severity": severity,
        "category": category,
        "message": message,
        "recommendation": recommendation,
    })


def validate_agent_consistency(
    business_input: dict,
    agent_outputs: dict,
) -> dict:
    """
    Validate consistency across all specialist agent outputs.

    This function does not modify agent outputs.
    It only identifies potential conflicts.
    """

    business_input = _to_dict(business_input)
    agent_outputs = _to_dict(agent_outputs)

    issues = []

    budget = business_input.get("budget")

    if (
        isinstance(budget, bool)
        or not isinstance(budget, (int, float))
        or not math.isfinite(budget)
        or budget <= 0
    ):
        raise ValueError(
            "Business budget must be a finite positive number."
        )

    cost = _to_dict(
        agent_outputs.get("cost_estimation")
    )

    marketing = _to_dict(
        agent_outputs.get("marketing_strategy")
    )

    financial = _to_dict(
        agent_outputs.get("financial_analysis")
    )

    # --------------------------------------------------
    # 1. Check initial investment against available budget
    # --------------------------------------------------

    investment_min = cost.get(
        "estimated_initial_investment_min_inr"
    )

    investment_max = cost.get(
        "estimated_initial_investment_max_inr"
    )

    valid_investment_range = (
        isinstance(investment_min, (int, float))
        and not isinstance(investment_min, bool)
        and isinstance(investment_max, (int, float))
        and not isinstance(investment_max, bool)
        and math.isfinite(investment_min)
        and math.isfinite(investment_max)
        and investment_min >= 0
        and investment_max >= investment_min
    )

    remaining_budget = None

    if valid_investment_range:

        remaining_budget = budget - investment_max

        if investment_max > budget:
            _add_issue(
                issues,
                "error",
                "initial_investment",
                (
                    f"Maximum estimated initial investment "
                    f"of ₹{investment_max:,.2f} exceeds "
                    f"the available budget of ₹{budget:,.2f}."
                ),
                (
                    "Reduce setup costs, revise the business "
                    "scope, or increase the available budget."
                ),
            )

    # --------------------------------------------------
    # 2. Check marketing allocation
    # --------------------------------------------------

    allocations = marketing.get(
        "marketing_budget_allocation",
        []
    )

    marketing_total = 0.0
    allocation_items_found = 0

    if isinstance(allocations, list):

        for item in allocations:

            amount = _extract_amount(item)

            if amount is not None:
                marketing_total += amount
                allocation_items_found += 1

    if (
        valid_investment_range
        and remaining_budget is not None
        and allocation_items_found > 0
        and remaining_budget >= 0
        and marketing_total > remaining_budget
    ):
        excess = marketing_total - remaining_budget

        _add_issue(
            issues,
            "warning",
            "marketing_budget",
            (
                f"Marketing allocation of ₹{marketing_total:,.2f} "
                f"exceeds the ₹{remaining_budget:,.2f} remaining "
                f"after the maximum initial investment estimate "
                f"by ₹{excess:,.2f}."
            ),
            (
                "Review the marketing allocation and confirm "
                "whether marketing expenses are already included "
                "in the Cost Estimator's initial investment."
            ),
        )

    # --------------------------------------------------
    # 3. Check financial investment against cost estimate
    # --------------------------------------------------

    financial_investment = financial.get(
        "initial_investment_used_inr"
    )

    if (
        valid_investment_range
        and isinstance(financial_investment, (int, float))
        and not isinstance(financial_investment, bool)
        and math.isfinite(financial_investment)
    ):

        if not (
            investment_min
            <= financial_investment
            <= investment_max
        ):
            _add_issue(
                issues,
                "error",
                "financial_investment",
                (
                    f"Financial Analyst uses ₹{financial_investment:,.2f} "
                    f"as initial investment, but Cost Estimator "
                    f"provided a range of ₹{investment_min:,.2f} "
                    f"to ₹{investment_max:,.2f}."
                ),
                (
                    "Use an initial investment within the "
                    "Cost Estimator's estimated range."
                ),
            )

    # --------------------------------------------------
    # 4. Prepare validation summary
    # --------------------------------------------------

    error_count = sum(
        1 for issue in issues
        if issue["severity"] == "error"
    )

    warning_count = sum(
        1 for issue in issues
        if issue["severity"] == "warning"
    )

    if error_count:
        status = "issues_found"
    elif warning_count:
        status = "warnings_found"
    else:
        status = "consistent"

    return {
        "validation_status": status,
        "total_issues": len(issues),
        "error_count": error_count,
        "warning_count": warning_count,
        "budget": budget,
        "estimated_initial_investment_max_inr": (
            investment_max
            if valid_investment_range
            else None
        ),
        "remaining_budget_after_initial_investment_inr": (
            remaining_budget
        ),
        "total_marketing_allocation_inr": (
            marketing_total
            if allocation_items_found
            else None
        ),
        "issues": issues,
    }