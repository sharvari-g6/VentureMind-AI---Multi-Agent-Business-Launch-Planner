
import math
import json
import time

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)
from langchain_core.prompts import ChatPromptTemplate

from backend.llm import get_llm
from backend.tools.calculator import check_budget_feasibility


# ==================================================
# 1. STRUCTURED OUTPUT SCHEMA
# ==================================================

class CostEstimatorOutput(BaseModel):

    cost_categories: list[str] = Field(
        min_length=3,
        max_length=7,
        description="Major startup cost categories with illustrative estimated amounts in INR."
    )

    # Increased from 5 to 7 because Groq may generate
    # additional legitimate one-time expense categories.
    # No cost items are silently discarded.
    one_time_costs: list[str] = Field(
        min_length=2,
        max_length=7,
        description="Illustrative one-time startup expenses. Provide 2 to 7 distinct items."
    )

    recurring_costs: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Illustrative recurring monthly operating expenses."
    )

    estimated_initial_investment: str = Field(
        description="Estimated initial investment range in INR, including stated assumptions."
    )

    estimated_initial_investment_min_inr: float = Field(
        ge=0,
        description="Numerical minimum of the estimated initial investment range in INR."
    )

    estimated_initial_investment_max_inr: float = Field(
        ge=0,
        description="Numerical maximum of the estimated initial investment range in INR."
    )

    estimated_monthly_operating_cost: str = Field(
        description="Estimated monthly operating cost range in INR."
    )

    contingency_reserve: str = Field(
        description="Suggested contingency reserve and rationale."
    )

    budget_feasibility: str = Field(
        description="Deterministic assessment of whether the estimated investment fits the available budget."
    )

    cost_reduction_strategies: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Practical ways to reduce initial expenses."
    )

    assumptions: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Cost assumptions and items requiring local verification."
    )

    recommendation: str = Field(
        description="Practical recommendation for launching within the available budget."
    )

    @field_validator(
        "estimated_initial_investment_min_inr",
        "estimated_initial_investment_max_inr"
    )
    @classmethod
    def validate_finite_estimates(cls, value):

        if not math.isfinite(value):
            raise ValueError(
                "Investment estimates must be finite numbers."
            )

        return value

    @model_validator(mode="after")
    def validate_investment_range(self):

        if (
            self.estimated_initial_investment_min_inr
            > self.estimated_initial_investment_max_inr
        ):
            raise ValueError(
                "Minimum investment cannot exceed maximum investment."
            )

        return self

    @field_validator(
        "cost_categories",
        "one_time_costs",
        "recurring_costs",
        "cost_reduction_strategies",
        "assumptions"
    )
    @classmethod
    def validate_unique_items(cls, items):

        normalized = [
            item.strip().casefold()
            for item in items
        ]

        if len(normalized) != len(set(normalized)):
            raise ValueError(
                "List items must be distinct."
            )

        return items


# ==================================================
# 2. SYSTEM PROMPT
# ==================================================

SYSTEM_PROMPT = """
You are a Startup Cost Estimation Analyst.

Estimate the expenses involved in launching and operating
a proposed business in the specified location.

Analyze:
1. Major startup cost categories
2. One-time expenses
3. Recurring monthly expenses
4. Initial investment estimate
5. Monthly operating cost estimate
6. Contingency reserve
7. Budget feasibility
8. Cost reduction strategies
9. Assumptions and uncertainties
10. Launch recommendation

COST ESTIMATION RULES:

- Consider business type, location, scale and budget.
- Use INR for monetary estimates.
- Provide reasonable illustrative ranges rather than
  unsupported exact quotations.
- Distinguish one-time expenses from recurring expenses.
- Avoid double-counting expenses.
- Clearly state what is included in the initial investment.
- Consider working capital where relevant.
- Explain major uncertainties.
- Do not claim estimates are verified vendor prices.
- Do not claim to have obtained actual quotations.
- Do not invent financial data or market statistics.
- Clearly label estimates as illustrative and unverified.

NUMERICAL ESTIMATE RULES:

- Provide the minimum initial investment as a numerical INR value.
- Provide the maximum initial investment as a numerical INR value.
- Both values must represent the same investment range described
  in estimated_initial_investment.
- The minimum must not exceed the maximum.
- Return numbers only in these two numerical fields, without
  currency symbols or commas.

BUDGET FEASIBILITY:

- Provide a preliminary assessment, but the application will
  independently calculate budget feasibility.
- Consider possible budget shortfalls.
- Consider whether a smaller pilot launch is feasible.
- Account for recurring expenses and working capital.

REVISION RULES:

- When revision instructions are supplied, prioritize them.
- Review the previous cost estimation before generating a revision.
- Correct the specific issues identified by the Critic.
- Reconsider affected cost categories and investment ranges.
- Maintain consistency between cost categories, one-time costs,
  recurring costs and the numerical investment range.
- Do not change unrelated estimates without a clear reason.
- Never blindly copy the previous output.
- If no revision instruction is supplied, perform a fresh analysis.

OUTPUT RULES:

- Complete every required field.
- one_time_costs must contain 2 to 7 distinct items.
- All other lists must contain 2 to 5 distinct items,
  except cost_categories which may contain up to 7.
- Avoid repeating the same information.
- Use concise, practical language.
- Do not include markdown headings inside field values.
"""


# ==================================================
# 3. PROMPT TEMPLATE
# ==================================================

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    (
        "human",
        """
Estimate the costs for launching the following business.

Business Idea: {business_idea}
Location: {location}
Available Budget: ₹{budget}

Previous Cost Estimation:
{previous_output}

Orchestrator Revision Instructions:
{revision_instruction}

{retry_note}

Provide a realistic preliminary cost assessment.
Clearly distinguish illustrative estimates from verified costs.
"""
    )
])


# ==================================================
# 4. INDIAN CURRENCY FORMATTING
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
# 5. DETERMINISTIC BUDGET FEASIBILITY CALCULATION
# ==================================================

def _calculate_budget_feasibility(
    minimum_estimate: float,
    maximum_estimate: float,
    budget: float
) -> str:

    minimum_check = check_budget_feasibility(
        minimum_estimate,
        budget
    )

    maximum_check = check_budget_feasibility(
        maximum_estimate,
        budget
    )

    minimum_difference = (
        minimum_check["surplus_or_shortfall"]
    )

    maximum_difference = (
        maximum_check["surplus_or_shortfall"]
    )

    if maximum_check["within_budget"]:

        return (
            "The full estimated initial investment range fits within "
            "the available budget of "
            f"{format_inr(budget)}. "
            "Estimated remaining budget: "
            f"{format_inr(maximum_difference)} "
            "after accounting for the maximum estimate. "
            "This is a preliminary calculation; actual costs and "
            "working capital requirements must still be verified."
        )

    if minimum_check["within_budget"]:

        return (
            "The available budget covers the lower end of the estimated "
            "investment range but not the full range. "
            "The potential shortfall is up to "
            f"{format_inr(abs(maximum_difference))}. "
            "Consider a smaller pilot launch, reducing setup costs, "
            "or increasing the available budget."
        )

    return (
        "The available budget is insufficient even for the lower end "
        "of the estimated investment range. "
        "The minimum estimated shortfall is "
        f"{format_inr(abs(minimum_difference))}. "
        "Reduce the launch scope, explore lower-cost alternatives, "
        "or secure additional funding before proceeding."
    )


# ==================================================
# 6. AGENT EXECUTION
# ==================================================

MAX_ATTEMPTS = 3


def run_cost_estimation(
    business_idea: str,
    location: str,
    budget: float,
    revision_instruction: str | None = None,
    previous_output: dict | None = None
) -> CostEstimatorOutput:

    # ----------------------------------------------
    # Input validation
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

        if not isinstance(previous_output, dict):
            raise ValueError(
                "Previous output must be a dictionary."
            )

    # ----------------------------------------------
    # LLM initialization
    # ----------------------------------------------

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        CostEstimatorOutput
    )

    chain = prompt | structured_llm

    retry_note = ""
    last_error = None

    previous_output_text = (
        json.dumps(
            previous_output,
            ensure_ascii=False,
            indent=2,
            default=str
        )
        if previous_output is not None
        else "No previous cost estimation available."
    )

    revision_instruction_text = (
        revision_instruction
        if revision_instruction
        else "No revision requested. Perform the initial cost analysis."
    )

    # ----------------------------------------------
    # Execution with retry handling
    # ----------------------------------------------

    for attempt in range(1, MAX_ATTEMPTS + 1):

        try:

            result = chain.invoke({
                "business_idea": business_idea.strip(),
                "location": location.strip(),
                "budget": budget,
                "previous_output": previous_output_text,
                "revision_instruction": revision_instruction_text,
                "retry_note": retry_note
            })

            if not isinstance(
                result,
                CostEstimatorOutput
            ):

                result = CostEstimatorOutput.model_validate(
                    result
                )

            # Independently calculate budget feasibility.
            # Do not rely on the LLM-generated assessment.
            feasibility = _calculate_budget_feasibility(
                minimum_estimate=(
                    result.estimated_initial_investment_min_inr
                ),
                maximum_estimate=(
                    result.estimated_initial_investment_max_inr
                ),
                budget=budget
            )

            return result.model_copy(
                update={
                    "budget_feasibility": feasibility
                }
            )

        except Exception as error:

            last_error = error

            if attempt < MAX_ATTEMPTS:

                print(
                    f"Cost Estimator Agent attempt "
                    f"{attempt} failed: {error}"
                )

                retry_note = f"""
Your previous response failed validation or execution.

Previous error:
{str(error)}

Correct the specific issue described above.

Generate the complete structured response again.
Include every required field.

List constraints:
- one_time_costs: 2 to 7 distinct items.
- cost_categories: 3 to 7 distinct items.
- recurring_costs: 2 to 5 distinct items.
- cost_reduction_strategies: 2 to 5 distinct items.
- assumptions: 2 to 5 distinct items.

Do not omit fields.
Do not repeat list items.
Clearly label estimates as illustrative.
Ensure the numerical minimum investment does not
exceed the numerical maximum investment.
Avoid unsupported exact financial claims.
"""

                time.sleep(attempt)

    raise RuntimeError(
        f"Cost Estimator Agent failed after "
        f"{MAX_ATTEMPTS} attempts. "
        f"Last error: {last_error}"
    ) from last_error
