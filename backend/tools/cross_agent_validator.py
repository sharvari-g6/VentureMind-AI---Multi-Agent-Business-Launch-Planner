
import math
import re
from typing import Any


def _to_dict(value: Any) -> dict:
    """Convert a Pydantic model or dictionary into a dictionary."""
    if isinstance(value, dict):
        return value

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")

    return {}


def _is_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _extract_amount(text: str) -> float | None:
    """Extract a non-negative rupee amount from text."""

    if not isinstance(text, str):
        return None

    match = re.search(r"₹?\s*([\d,]+(?:\.\d+)?)", text)

    if not match:
        return None

    try:
        amount = float(match.group(1).replace(",", ""))

        if math.isfinite(amount) and amount >= 0:
            return amount

    except ValueError:
        pass

    return None


def _extract_numeric_value(value: Any) -> float | None:
    """Extract a finite numeric value, including currency-formatted strings."""

    if _is_number(value):
        return float(value)

    if isinstance(value, str):
        cleaned = value.replace(",", "").replace("₹", "").strip()

        try:
            number = float(cleaned)

            if math.isfinite(number):
                return number

        except ValueError:
            pass

    return None


def _format_inr(value: float) -> str:
    """Format INR correctly, placing the negative sign before the currency."""

    if value < 0:
        return f"-₹{abs(value):,.2f}"

    return f"₹{value:,.2f}"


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


def _find_numeric_fields(data: dict, aliases: tuple) -> list[float]:
    """Find explicitly named numeric fields in a structured agent output."""

    values = []

    for key, value in data.items():
        normalized_key = key.lower().strip()

        if normalized_key in aliases:
            number = _extract_numeric_value(value)

            if number is not None:
                values.append(number)

    return values


def _find_customer_targets(data: dict, target_aliases: tuple) -> list[float]:
    """
    Find explicitly named customer/subscription targets.

    This deliberately avoids interpreting arbitrary numbers in agent prose
    as acquisition targets.
    """

    values = _find_numeric_fields(data, target_aliases)

    for key, value in data.items():
        normalized_key = key.lower().strip()

        if normalized_key in target_aliases and isinstance(value, str):
            matches = re.findall(
                r"(\d[\d,]*)\s*(?:new\s*)?"
                r"(?:customers|subscribers|subscriptions|users)",
                value.lower(),
            )

            for match in matches:
                values.append(float(match.replace(",", "")))

    return values


def validate_agent_consistency(
    business_input: dict,
    agent_outputs: dict,
) -> dict:
    """
    Validate numerical consistency across specialist agent outputs.

    The validator does not modify agent outputs.
    It reports potential conflicts and financial risks.
    """

    business_input = _to_dict(business_input)
    agent_outputs = _to_dict(agent_outputs)

    issues = []

    budget = business_input.get("budget")

    if (
        not _is_number(budget)
        or budget <= 0
    ):
        raise ValueError(
            "Business budget must be a finite positive number."
        )

    cost = _to_dict(agent_outputs.get("cost_estimation"))
    marketing = _to_dict(agent_outputs.get("marketing_strategy"))
    audience = _to_dict(agent_outputs.get("target_audience"))
    financial = _to_dict(agent_outputs.get("financial_analysis"))

    # --------------------------------------------------
    # 1. Initial investment versus available budget
    # --------------------------------------------------

    investment_min = cost.get(
        "estimated_initial_investment_min_inr"
    )

    investment_max = cost.get(
        "estimated_initial_investment_max_inr"
    )

    valid_investment_range = (
        _is_number(investment_min)
        and _is_number(investment_max)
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
                    f"of {_format_inr(investment_max)} exceeds "
                    f"available budget of {_format_inr(budget)}."
                ),
                (
                    "Reduce setup costs, revise the business "
                    "scope, or increase the available budget."
                ),
            )

    # --------------------------------------------------
    # 2. Marketing allocation versus remaining budget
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
                f"Marketing allocation of {_format_inr(marketing_total)} "
                f"exceeds the {_format_inr(remaining_budget)} remaining "
                f"after maximum initial investment by "
                f"{_format_inr(excess)}."
            ),
            (
                "Review the marketing allocation and confirm "
                "whether marketing expenses are already included "
                "in the initial investment estimate."
            ),
        )

    # --------------------------------------------------
    # 3. Financial investment versus Cost Estimator range
    # --------------------------------------------------

    financial_investment = financial.get(
        "initial_investment_used_inr"
    )

    if (
        valid_investment_range
        and _is_number(financial_investment)
        and not (
            investment_min
            <= financial_investment
            <= investment_max
        )
    ):
        _add_issue(
            issues,
            "error",
            "financial_investment",
            (
                f"Financial Analyst uses "
                f"{_format_inr(financial_investment)} as initial "
                f"investment, but Cost Estimator provided a range "
                f"of {_format_inr(investment_min)} to "
                f"{_format_inr(investment_max)}."
            ),
            (
                "Use an initial investment within the "
                "Cost Estimator's estimated range or explicitly "
                "reconcile the difference."
            ),
        )

    # --------------------------------------------------
    # 4. Customer acquisition target versus pilot size
    # --------------------------------------------------

    marketing_target_aliases = (
        "target_subscriptions",
        "target_subscribers",
        "target_customers",
        "customer_acquisition_target",
        "monthly_customer_target",
        "new_subscriptions_target",
        "new_customers_target",
    )

    pilot_target_aliases = (
        "pilot_customer_target",
        "pilot_customers",
        "target_pilot_customers",
        "initial_customer_target",
        "initial_customers",
        "target_subscribers",
        "target_customers",
    )

    marketing_targets = _find_customer_targets(
        marketing,
        marketing_target_aliases,
    )

    pilot_targets = (
        _find_customer_targets(cost, pilot_target_aliases)
        + _find_customer_targets(audience, pilot_target_aliases)
    )

    if marketing_targets and pilot_targets:

        marketing_target = max(marketing_targets)
        pilot_target = max(pilot_targets)

        if (
            pilot_target > 0
            and marketing_target > pilot_target * 3
        ):
            _add_issue(
                issues,
                "warning",
                "customer_target_consistency",
                (
                    f"Marketing acquisition target of "
                    f"{marketing_target:,.0f} customers/subscriptions "
                    f"is substantially higher than the pilot target "
                    f"of {pilot_target:,.0f}."
                ),
                (
                    "Clarify whether the marketing target represents "
                    "a longer-term scale-up goal or revise it to "
                    "match the initial pilot."
                ),
            )

    # --------------------------------------------------
    # 5. Negative monthly profitability
    # --------------------------------------------------

    profit_aliases = (
        "monthly_profit_inr",
        "monthly_net_profit_inr",
        "net_monthly_profit_inr",
        "monthly_profit",
        "monthly_net_profit",
        "net_profit",
        "monthly_profit_loss_inr",
    )

    monthly_profit_values = _find_numeric_fields(
        financial,
        profit_aliases,
    )

    if monthly_profit_values:

        monthly_profit = monthly_profit_values[0]

        if monthly_profit < 0:
            _add_issue(
                issues,
                "warning",
                "negative_monthly_profit",
                (
                    f"Financial Analyst estimates a monthly loss "
                    f"of {_format_inr(abs(monthly_profit))}."
                ),
                (
                    "Review pricing, customer acquisition volume, "
                    "variable costs, and fixed operating expenses. "
                    "Determine the funding runway needed to sustain "
                    "the projected loss."
                ),
            )

    # --------------------------------------------------
    # 6. Negative closing cash
    # --------------------------------------------------

    closing_cash_aliases = (
        "closing_cash_inr",
        "projected_closing_cash_inr",
        "ending_cash_inr",
        "closing_cash",
        "ending_cash",
        "cash_balance_after_month",
        "projected_cash_balance",
    )

    closing_cash_values = _find_numeric_fields(
        financial,
        closing_cash_aliases,
    )

    if closing_cash_values:

        closing_cash = closing_cash_values[0]

        if closing_cash < 0:
            _add_issue(
                issues,
                "warning",
                "negative_closing_cash",
                (
                    f"Projected closing cash is "
                    f"{_format_inr(closing_cash)}, indicating "
                    f"a potential cash shortfall."
                ),
                (
                    "Review cash inflows, expenses, initial "
                    "funding, and working capital requirements."
                ),
            )

    # --------------------------------------------------
    # 7. Validation summary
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
