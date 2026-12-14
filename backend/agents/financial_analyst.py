
import json
import math
import time
from typing import Any

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)
from langchain_core.prompts import ChatPromptTemplate

from backend.llm import get_llm

from backend.tools.calculator import (
    calculate_revenue,
    calculate_monthly_profit,
    calculate_break_even_orders,
    calculate_roi_percent,
    check_budget_feasibility,
)

from backend.tools.financial_utils import (
    calculate_gross_profit_margin,
    calculate_net_profit_margin,
    project_monthly_revenue,
    calculate_cash_flow,
    run_sensitivity_analysis,
)


# ==================================================
# 1. PYDANTIC OUTPUT SCHEMA
# ==================================================

class FinancialAnalysisOutput(BaseModel):
    """
    LLM supplies assumptions and qualitative analysis.

    Python independently calculates all financial metrics.
    """

    # LLM-generated assumptions

    revenue_assumptions: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Two to five distinct revenue assumptions."
    )

    average_selling_price_inr: float = Field(
        gt=0,
        description="Average selling price per unit in INR."
    )

    monthly_units: int = Field(
        gt=0,
        description="Expected units sold per month."
    )

    variable_cost_per_unit_inr: float = Field(
        ge=0,
        description="Variable cost per unit in INR."
    )

    fixed_monthly_cost_inr: float = Field(
        ge=0,
        description="Fixed monthly operating expenses in INR."
    )

    monthly_growth_rate_percent: float = Field(
        default=0,
        description="Assumed monthly revenue growth percentage."
    )

    projection_months: int = Field(
        default=6,
        ge=1,
        le=12,
        description="Revenue projection period in months."
    )

    financial_risks: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Two to five distinct financial risks."
    )

    sensitivity_analysis: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Two to five distinct sensitivity observations."
    )

    assumptions: list[str] = Field(
        min_length=2,
        max_length=10,
        description="Two to ten distinct financial assumptions."
    )

    recommendation: str = Field(
        min_length=5,
        description="Practical financial recommendation."
    )

    # Python-generated calculated fields

    estimated_monthly_revenue: str = ""

    estimated_monthly_profit_or_loss: str = ""

    break_even_analysis: str = ""

    roi_estimate: str = ""

    financial_viability: str = ""

    gross_profit_margin_percent: float = 0

    net_profit_margin_percent: float = 0

    initial_investment_used_inr: float = 0

    monthly_revenue_projection: list[dict[str, Any]] = Field(
        default_factory=list
    )

    cash_flow_analysis: str = ""

    # Validation

    @field_validator(
        "average_selling_price_inr",
        "variable_cost_per_unit_inr",
        "fixed_monthly_cost_inr",
        "monthly_growth_rate_percent",
        "gross_profit_margin_percent",
        "net_profit_margin_percent",
        "initial_investment_used_inr",
    )
    @classmethod
    def validate_finite_numbers(cls, value):

        if not math.isfinite(value):
            raise ValueError(
                "Financial values must be finite numbers."
            )

        return value

    @field_validator("monthly_units", mode="before")
    @classmethod
    def validate_monthly_units(cls, value):

        if isinstance(value, bool):
            raise ValueError(
                "Monthly units must be a positive integer."
            )

        return value

    @model_validator(mode="after")
    def validate_financial_assumptions(self):

        if self.monthly_growth_rate_percent <= -100:
            raise ValueError(
                "Monthly growth rate must be greater than -100%."
            )

        if self.monthly_units <= 0:
            raise ValueError(
                "Monthly units must be greater than zero."
            )

        return self

    @field_validator(
        "revenue_assumptions",
        "financial_risks",
        "sensitivity_analysis",
        "assumptions",
    )
    @classmethod
    def validate_unique_items(cls, values):

        normalized = [
            value.strip().casefold()
            for value in values
        ]

        if any(not value for value in normalized):
            raise ValueError(
                "List items cannot be empty."
            )

        if len(normalized) != len(set(normalized)):
            raise ValueError(
                "List items must be distinct."
            )

        return values


# ==================================================
# 2. JSON-MODE PROMPT
# ==================================================

OUTPUT_SCHEMA = json.dumps(
    FinancialAnalysisOutput.model_json_schema(),
    ensure_ascii=False,
    indent=2,
)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a Financial Analyst Agent for a business launch
planning system.

Analyze the financial feasibility of a proposed business.

Your responsibility is to provide financial assumptions,
financial risks and a practical recommendation.

Python will calculate the financial results independently.

IMPORTANT RULES:

1. Use INR for all financial assumptions.
2. Clearly distinguish assumptions from verified facts.
3. Never present estimates as actual market data.
4. Do not invent verified sales figures or guaranteed ROI.
5. Use the provided cost estimation when available.
6. Distinguish initial investment from monthly operating costs.
7. Use reasonable illustrative assumptions.
8. Consider operating expenses, margins and uncertainty.
9. Include important financial risks.
10. Do not claim profitability without supporting assumptions.

REVISION RULES:

11. If a previous financial analysis is provided, review it
    before generating the revised analysis.

12. Follow the Orchestrator's revision instructions carefully.

13. Correct the specific issues identified by the Critic.

14. Preserve valid assumptions from the previous analysis
    unless they need to change to resolve an identified issue.

15. Ensure revised assumptions remain consistent with the
    business idea, location, available budget and cost estimation.

16. Do not blindly copy the previous analysis.

17. Do not generate calculated financial metrics.
    Python will recalculate all financial results after your response.

NUMERICAL INPUTS:

You must provide:

- average_selling_price_inr
- monthly_units
- variable_cost_per_unit_inr
- fixed_monthly_cost_inr
- monthly_growth_rate_percent
- projection_months

These values are assumptions, not verified facts.

Return numerical values without currency symbols or commas.

LIST LIMITS:

- revenue_assumptions: 2 to 5 items.
- financial_risks: 2 to 5 items.
- sensitivity_analysis: 2 to 5 items.
- assumptions: 2 to 10 items.

All list items must be distinct and non-empty.

IMPORTANT CALCULATION RULE:

Do not calculate or generate revenue, profit, margins,
break-even, ROI, cash flow or financial projections.

Python calculates these independently.

JSON OUTPUT RULES:

- Return exactly one valid JSON object.
- Do not return Markdown.
- Do not use code fences.
- Do not include comments.
- Do not include trailing commas.
- Do not include text before or after the JSON object.
- Include all required assumption fields.
- Do not invent additional fields.

Follow this JSON schema:

{output_schema}
            """,
        ),
        (
            "human",
            """
Business idea: {business_idea}

Location: {location}

Available budget (INR): {budget}

Cost estimation output:
{cost_estimation}

Previous financial analysis:
{previous_output}

Orchestrator revision instructions:
{revision_instruction}

{retry_note}

Prepare the financial assumptions and financial feasibility
analysis using the supplied information.

If previous financial analysis is available, improve it according
to the revision instructions. If no revision is requested, prepare
the initial financial analysis.
            """,
        ),
    ]
).partial(
    output_schema=OUTPUT_SCHEMA
)


# ==================================================
# 3. INDIAN CURRENCY FORMATTING
# ==================================================

def format_inr(amount: float) -> str:
    """Format numbers using the Indian numbering system."""

    is_negative = amount < 0

    formatted = f"{abs(amount):.2f}"
    integer_part, decimal_part = formatted.split(".")

    if len(integer_part) > 3:

        last_three = integer_part[-3:]
        remaining = integer_part[:-3]

        groups = []

        while remaining:
            groups.insert(0, remaining[-2:])
            remaining = remaining[:-2]

        integer_part = ",".join(groups) + "," + last_three

    sign = "-" if is_negative else ""

    return f"{sign}₹{integer_part}.{decimal_part}"


# ==================================================
# 4. DETERMINE INITIAL INVESTMENT
# ==================================================

def _get_initial_investment(
    cost_estimation: dict | None,
    budget: float,
) -> float:
    """
    Use the midpoint of the cost estimator's investment range.

    If the range is unavailable or invalid, use the available
    budget as a fallback.
    """

    if isinstance(cost_estimation, BaseModel):
        cost_estimation = cost_estimation.model_dump()

    if not isinstance(cost_estimation, dict):
        return float(budget)

    minimum = cost_estimation.get(
        "estimated_initial_investment_min_inr"
    )

    maximum = cost_estimation.get(
        "estimated_initial_investment_max_inr"
    )

    if minimum is None or maximum is None:
        return float(budget)

    if (
        isinstance(minimum, bool)
        or isinstance(maximum, bool)
        or not isinstance(minimum, (int, float))
        or not isinstance(maximum, (int, float))
    ):
        return float(budget)

    if (
        not math.isfinite(minimum)
        or not math.isfinite(maximum)
        or minimum <= 0
        or maximum < minimum
    ):
        return float(budget)

    return round((minimum + maximum) / 2, 2)


# ==================================================
# 5. DETERMINISTIC FINANCIAL CALCULATIONS
# ==================================================

def _calculate_financial_results(
    result: FinancialAnalysisOutput,
    budget: float,
    initial_investment: float,
) -> dict[str, Any]:
    """
    Calculate all financial metrics using Python.

    LLM = assumptions.
    Python = calculations.
    """

    price = result.average_selling_price_inr
    units = result.monthly_units

    variable_cost_per_unit = (
        result.variable_cost_per_unit_inr
    )

    fixed_costs = result.fixed_monthly_cost_inr

    # Revenue

    monthly_revenue = calculate_revenue(
        price,
        units,
    )

    # Variable costs

    total_variable_costs = round(
        variable_cost_per_unit * units,
        2,
    )

    # Monthly profit / loss

    monthly_profit = calculate_monthly_profit(
        price,
        units,
        variable_cost_per_unit,
        fixed_costs,
    )

    # Gross and net profit margins

    gross_margin = calculate_gross_profit_margin(
        monthly_revenue,
        total_variable_costs,
    )

    net_margin = calculate_net_profit_margin(
        monthly_revenue,
        monthly_profit,
    )

    # Break-even

    if price > variable_cost_per_unit:

        break_even_units = calculate_break_even_orders(
            price,
            variable_cost_per_unit,
            fixed_costs,
        )

        break_even_revenue = round(
            break_even_units * price,
            2,
        )

        break_even_text = (
            f"The business needs approximately "
            f"{break_even_units:,} units per month to break even. "
            f"This assumes a selling price of {format_inr(price)} "
            f"and variable cost of "
            f"{format_inr(variable_cost_per_unit)} per unit. "
            f"Required monthly revenue is approximately "
            f"{format_inr(break_even_revenue)}."
        )

    else:

        break_even_text = (
            "Break-even cannot be achieved under the current "
            "unit economics because the selling price does not "
            "exceed the variable cost per unit. Improve the "
            "contribution margin before scaling."
        )

    # ROI

    roi = calculate_roi_percent(
        monthly_profit,
        initial_investment,
    )

    roi_text = (
        f"Illustrative monthly ROI is {roi:.2f}%. "
        f"It is calculated using monthly profit/loss of "
        f"{format_inr(monthly_profit)} divided by initial "
        f"investment of {format_inr(initial_investment)}. "
        "This is not an annualized ROI."
    )

    # Monthly revenue projection

    revenue_projection = project_monthly_revenue(
        monthly_revenue,
        result.monthly_growth_rate_percent,
        result.projection_months,
    )

    # Cash flow

    opening_cash = max(
        budget - initial_investment,
        0,
    )

    cash_flow = calculate_cash_flow(
        opening_cash=opening_cash,
        cash_inflows=monthly_revenue,
        cash_outflows=(
            total_variable_costs + fixed_costs
        ),
    )

    cash_flow_text = (
        f"Opening cash after estimated initial investment: "
        f"{format_inr(cash_flow['opening_cash'])}. "
        f"Monthly cash inflows: "
        f"{format_inr(cash_flow['cash_inflows'])}. "
        f"Monthly cash outflows: "
        f"{format_inr(cash_flow['cash_outflows'])}. "
        f"Net monthly cash flow: "
        f"{format_inr(cash_flow['net_cash_flow'])}. "
        f"Illustrative closing cash: "
        f"{format_inr(cash_flow['closing_cash'])}."
    )

    cash_flow_text += (
        " This is a simplified one-month illustration, "
        "not a complete cash flow forecast."
    )

    if initial_investment > budget:

        cash_flow_text += (
            " Warning: The estimated initial investment exceeds "
            "the available budget. Opening cash is set to zero; "
            "the launch is not fully funded."
        )

    # Budget feasibility

    budget_check = check_budget_feasibility(
        initial_investment,
        budget,
    )

    # Sensitivity analysis

    scenarios = {
        "20_percent_revenue_decline": {
            "revenue": monthly_revenue * 0.80,
        },
        "15_percent_variable_cost_increase": {
            "variable_costs": total_variable_costs * 1.15,
        },
        "15_percent_fixed_cost_increase": {
            "fixed_costs": fixed_costs * 1.15,
        },
    }

    sensitivity_results = run_sensitivity_analysis(
        base_revenue=monthly_revenue,
        base_variable_costs=total_variable_costs,
        base_fixed_costs=fixed_costs,
        scenarios=scenarios,
    )

    sensitivity_text = []

    for scenario_name, scenario in sensitivity_results.items():

        if scenario_name == "base_case":
            label = "Base case"

        elif scenario_name == "20_percent_revenue_decline":
            label = "20% revenue decline"

        elif scenario_name == "15_percent_variable_cost_increase":
            label = "15% increase in variable costs"

        else:
            label = "15% increase in fixed costs"

        sensitivity_text.append(
            f"{label}: Revenue "
            f"{format_inr(scenario['revenue'])}, "
            f"net profit/loss "
            f"{format_inr(scenario['net_profit'])}, "
            f"net margin "
            f"{scenario['net_profit_margin_percent']:.2f}%."
        )

    # Financial viability

    if not budget_check["within_budget"]:

        viability = (
            "The estimated initial investment exceeds the "
            "available budget. The business is not currently "
            "launch-ready without reducing setup costs or "
            "obtaining additional funding. "
        )

    elif monthly_profit > 0:

        viability = (
            "The business shows a positive illustrative monthly "
            "operating profit under the supplied assumptions. "
            "This indicates potential financial viability, but "
            "demand, pricing and actual costs must be validated. "
        )

    else:

        viability = (
            "The business shows an illustrative monthly "
            "operating loss under the supplied assumptions. "
            "It is not currently profitable at the projected "
            "sales volume. "
        )

    viability += (
        f"Calculated monthly profit/loss is "
        f"{format_inr(monthly_profit)}."
    )

    # Return Python-calculated fields

    return {
        "estimated_monthly_revenue": (
            f"Calculated monthly revenue: "
            f"{format_inr(monthly_revenue)}."
        ),

        "estimated_monthly_profit_or_loss": (
            f"Calculated monthly profit/loss: "
            f"{format_inr(monthly_profit)}."
        ),

        "break_even_analysis": break_even_text,

        "roi_estimate": roi_text,

        "financial_viability": viability,

        "gross_profit_margin_percent": gross_margin,

        "net_profit_margin_percent": net_margin,

        "initial_investment_used_inr": initial_investment,

        "monthly_revenue_projection": revenue_projection,

        "cash_flow_analysis": cash_flow_text,

        "sensitivity_analysis": sensitivity_text,
    }


# ==================================================
# 6. FINANCIAL ANALYST AGENT
# ==================================================

def run_financial_analysis(
    business_idea: str,
    location: str,
    budget: float,
    cost_estimation: dict | None = None,
    revision_instruction: str | None = None,
    previous_output: dict | None = None,
) -> FinancialAnalysisOutput:
    """
    Run the Financial Analyst Agent.

    Supports initial analysis and targeted revisions.

    Uses JSON mode instead of tool/function calling.

    LLM generates assumptions.
    Python independently calculates all financial metrics.
    """

    # ----------------------------------------------
    # 1. Input validation
    # ----------------------------------------------

    if (
        not isinstance(business_idea, str)
        or not business_idea.strip()
    ):
        raise ValueError(
            "Business idea cannot be empty."
        )

    if (
        not isinstance(location, str)
        or not location.strip()
    ):
        raise ValueError(
            "Location cannot be empty."
        )

    if isinstance(budget, bool) or not isinstance(
        budget,
        (int, float),
    ):
        raise ValueError(
            "Budget must be a valid number."
        )

    if not math.isfinite(budget) or budget <= 0:
        raise ValueError(
            "Budget must be a finite number greater than zero."
        )

    check_budget_feasibility(0, budget)

    if revision_instruction is not None:

        if (
            not isinstance(revision_instruction, str)
            or not revision_instruction.strip()
        ):
            raise ValueError(
                "Revision instruction must be a non-empty string."
            )

    if previous_output is not None:

        if isinstance(previous_output, BaseModel):
            previous_output = previous_output.model_dump()

        if not isinstance(previous_output, dict):
            raise ValueError(
                "Previous financial analysis must be a dictionary."
            )

    # ----------------------------------------------
    # 2. Prepare cost estimation
    # ----------------------------------------------

    if isinstance(cost_estimation, BaseModel):
        cost_estimation = cost_estimation.model_dump()

    cost_data = (
        cost_estimation
        if isinstance(cost_estimation, dict)
        else {}
    )

    initial_investment = _get_initial_investment(
        cost_data,
        budget,
    )

    cost_json = json.dumps(
        cost_data,
        ensure_ascii=False,
        indent=2,
        default=str,
    )

    previous_output_json = (
        json.dumps(
            previous_output,
            ensure_ascii=False,
            indent=2,
            default=str,
        )
        if previous_output
        else "No previous financial analysis is available."
    )

    instruction_text = (
        revision_instruction.strip()
        if revision_instruction
        else (
            "No revision requested. "
            "Generate the initial financial analysis."
        )
    )

    # ----------------------------------------------
    # 3. Configure JSON-mode LLM
    # ----------------------------------------------

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        FinancialAnalysisOutput,
        method="json_mode",
    )

    chain = prompt | structured_llm

    # ----------------------------------------------
    # 4. Execute with retries
    # ----------------------------------------------

    last_error = None

    for attempt in range(3):

        retry_note = (
            ""
            if attempt == 0
            else (
                "Your previous response failed validation or "
                "processing. Review the requirements carefully "
                "and generate a corrected JSON response."
            )
        )

        try:

            result = chain.invoke({
                "business_idea": business_idea.strip(),
                "location": location.strip(),
                "budget": budget,
                "cost_estimation": cost_json,
                "previous_output": previous_output_json,
                "revision_instruction": instruction_text,
                "retry_note": retry_note,
            })

            # Validate LLM output

            if isinstance(result, FinancialAnalysisOutput):

                validated_result = result

            else:

                validated_result = (
                    FinancialAnalysisOutput.model_validate(
                        result
                    )
                )

            # Python calculates all financial results

            calculated_results = _calculate_financial_results(
                result=validated_result,
                budget=float(budget),
                initial_investment=initial_investment,
            )

            # Replace model-generated calculated fields

            final_result = validated_result.model_copy(
                update=calculated_results
            )

            return final_result

        except Exception as exc:

            last_error = exc

            if attempt < 2:

                print(
                    f"Financial Analyst attempt "
                    f"{attempt + 1} failed: {exc}"
                )

                print(
                    "Retrying Financial Analyst..."
                )

                time.sleep(2)

    raise RuntimeError(
        f"Financial analysis failed after 3 attempts: "
        f"{last_error}"
    ) from last_error
