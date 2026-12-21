
import json
import time

from pydantic import BaseModel, Field, field_validator
from langchain_core.prompts import ChatPromptTemplate

from backend.llm import get_llm


# ==================================================
# 1. STRUCTURED OUTPUT SCHEMA
# ==================================================

class MarketingStrategyOutput(BaseModel):

    marketing_objectives: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Specific objectives for the initial marketing campaign."
    )

    brand_positioning: str = Field(
        description="How the business should position itself in the market."
    )

    marketing_channels: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Recommended marketing channels and why they fit."
    )

    campaign_ideas: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Practical marketing campaign ideas."
    )

    customer_acquisition_strategy: str = Field(
        description="How the business can attract and convert its initial customers."
    )

    customer_retention_strategy: str = Field(
        description="How the business can encourage repeat purchases and loyalty."
    )

    # Allow up to 7 in the LLM-facing schema because models
    # occasionally generate more than requested.
    # Extra items are trimmed before returning the final result.
    marketing_budget_allocation: list[str] = Field(
        min_length=2,
        max_length=7,
        description=(
            "Illustrative marketing budget allocation. "
            "Return 2 to 5 distinct items in the final response."
        )
    )

    performance_kpis: list[str] = Field(
        min_length=3,
        max_length=6,
        description="Metrics to monitor marketing performance."
    )

    campaign_timeline: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Suggested phased marketing campaign timeline."
    )

    assumptions: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Marketing assumptions requiring validation."
    )

    recommendation: str = Field(
        description="Practical marketing recommendation for the business launch."
    )

    @field_validator(
        "marketing_objectives",
        "marketing_channels",
        "campaign_ideas",
        "marketing_budget_allocation",
        "performance_kpis",
        "campaign_timeline",
        "assumptions"
    )
    @classmethod
    def validate_unique_items(cls, items):
        normalized = [item.strip().casefold() for item in items]

        if len(normalized) != len(set(normalized)):
            raise ValueError("List items must be distinct.")

        return items


# ==================================================
# 2. SYSTEM PROMPT
# ==================================================

SYSTEM_PROMPT = """
You are a professional Marketing Strategist
working for a business launch planning platform.

Create a practical marketing strategy for a proposed business.

Analyze:

1. Marketing objectives
2. Brand positioning
3. Suitable marketing channels
4. Campaign ideas
5. Customer acquisition
6. Customer retention
7. Marketing budget allocation
8. Performance KPIs
9. Campaign timeline
10. Assumptions and recommendation

INSTRUCTIONS:

- Consider the business idea, location and available budget.
- Consider the intended target audience.
- Recommend practical channels relevant to the audience.
- Prioritize achievable early-stage marketing activities.
- Distinguish customer acquisition from customer retention.
- Every list must contain 2 to 5 distinct items,
  except performance_kpis which must contain 3 to 6.
- Marketing budget allocation must contain no more than 5 items.
- Avoid repetitive recommendations.
- Keep recommendations specific and actionable.

BUDGET:

- Respect the available marketing budget provided.
- Marketing allocations must not silently exceed it.
- Clearly label allocations as illustrative.
- Do not assume the entire business budget is available
  for marketing.
- Do not invent advertising rates or guaranteed results.
- Explain when a separate marketing budget must be decided.

RELIABILITY:

- Do not claim campaigns have already been executed.
- Do not invent conversion rates, customer counts,
  engagement statistics or guaranteed ROI.
- KPIs should be suggested metrics, not fabricated results.
- Clearly identify assumptions requiring validation.

REVISION RULES:

- When revision instructions are supplied, prioritize them.
- Review the previous marketing strategy before revising.
- Correct the specific issues identified by the Critic.
- Reconsider affected channels, campaigns, budget allocations
  and campaign timelines.
- Maintain consistency with the target audience and available
  marketing budget.
- Do not change unrelated recommendations without a reason.
- Never blindly copy the previous output.
- If no revision instruction is supplied, perform a fresh analysis.

OUTPUT:

- Complete every required field.
- Use clear and concise language.
- Do not include markdown headings inside field values.
- Return no more than 5 marketing budget allocation items.
"""


# ==================================================
# 3. PROMPT TEMPLATE
# ==================================================

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    (
        "human",
        """
Develop a marketing strategy for the following business.

Business Idea: {business_idea}
Location: {location}
Available Marketing Budget: ₹{budget}

Previous Marketing Strategy:
{previous_output}

Orchestrator Revision Instructions:
{revision_instruction}

{retry_note}

Provide a realistic and actionable launch marketing strategy.

Clearly distinguish illustrative allocations from actual expenses.
Return no more than 5 marketing budget allocation items.
"""
    )
])


# ==================================================
# 4. AGENT CONFIGURATION
# ==================================================

MAX_ATTEMPTS = 3
MAX_BUDGET_ALLOCATION_ITEMS = 5


# ==================================================
# 5. AGENT EXECUTION
# ==================================================

def run_marketing_strategy(
    business_idea: str,
    location: str,
    budget: float,
    revision_instruction: str | None = None,
    previous_output: dict | None = None
) -> MarketingStrategyOutput:

    # ----------------------------------------------
    # Input validation
    # ----------------------------------------------

    if (
        not isinstance(business_idea, str)
        or not business_idea.strip()
    ):
        raise ValueError("Business idea cannot be empty.")

    if (
        not isinstance(location, str)
        or not location.strip()
    ):
        raise ValueError("Location cannot be empty.")

    if (
        isinstance(budget, bool)
        or not isinstance(budget, (int, float))
        or budget < 0
    ):
        raise ValueError(
            "Marketing budget must be a non-negative number."
        )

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
    # Prepare prompt inputs
    # ----------------------------------------------

    previous_output_text = (
        json.dumps(
            previous_output,
            ensure_ascii=False,
            indent=2
        )
        if previous_output is not None
        else "No previous marketing strategy available."
    )

    revision_instruction_text = (
        revision_instruction
        if revision_instruction
        else "No revision requested. Perform the initial marketing analysis."
    )

    # ----------------------------------------------
    # Initialize LLM
    # ----------------------------------------------

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        MarketingStrategyOutput
    )

    chain = prompt | structured_llm

    retry_note = ""
    last_error = None

    # ----------------------------------------------
    # Execute with retries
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

            if not isinstance(result, MarketingStrategyOutput):
                result = MarketingStrategyOutput.model_validate(result)

            # --------------------------------------
            # Normalize budget allocation list
            # --------------------------------------

            allocations = result.marketing_budget_allocation

            if len(allocations) > MAX_BUDGET_ALLOCATION_ITEMS:

                print(
                    "[MARKETING STRATEGIST] Generated "
                    f"{len(allocations)} budget allocations. "
                    f"Keeping the first "
                    f"{MAX_BUDGET_ALLOCATION_ITEMS}."
                )

                result = result.model_copy(
                    update={
                        "marketing_budget_allocation": allocations[
                            :MAX_BUDGET_ALLOCATION_ITEMS
                        ]
                    }
                )

            print(
                "[MARKETING STRATEGIST] Strategy generated successfully."
            )

            return result

        except Exception as error:

            last_error = error

            if attempt < MAX_ATTEMPTS:

                print(
                    f"Marketing Strategist Agent attempt "
                    f"{attempt} failed. Retrying..."
                )

                retry_note = f"""
Your previous response failed.

Previous error:
{str(error)[:1000]}

Generate the complete structured response again.

Important constraints:
- Include every required field.
- Every list must respect its specified item limits.
- Marketing budget allocation must contain between 2 and 5 items.
- Do not generate 6 or more budget allocation items.
- Ensure all list items are distinct.
- Clearly label illustrative budget allocations.
- Do not invent campaign performance statistics.
- Respect the available marketing budget.
"""

                time.sleep(attempt)

    # ----------------------------------------------
    # Final failure
    # ----------------------------------------------

    raise RuntimeError(
        f"Marketing Strategist Agent failed after "
        f"{MAX_ATTEMPTS} attempts."
    ) from last_error
