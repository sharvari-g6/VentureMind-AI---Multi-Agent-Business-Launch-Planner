
import time

from pydantic import BaseModel, Field, field_validator
from langchain_core.prompts import ChatPromptTemplate

from backend.llm import get_llm


# 1. Structured output schema
class MarketResearchOutput(BaseModel):

    market_overview: str = Field(
        description="A concise overview of the relevant industry and local market."
    )

    market_demand: str = Field(
        description="A realistic assessment of customer demand and potential target segments."
    )

    industry_trends: list[str] = Field(
        min_length=2,
        max_length=5,
        description="2 to 5 distinct and relevant industry trends."
    )

    competitors: list[str] = Field(
        min_length=2,
        max_length=5,
        description="2 to 5 real competitors or relevant competitor categories. Never invent company names."
    )

    opportunities: list[str] = Field(
        min_length=2,
        max_length=5,
        description="2 to 5 distinct and practical business opportunities."
    )

    risks: list[str] = Field(
        min_length=2,
        max_length=5,
        description="2 to 5 distinct market, financial or operational risks."
    )

    assumptions: list[str] = Field(
        min_length=2,
        max_length=5,
        description="2 to 5 assumptions that require verification."
    )

    recommendation: str = Field(
        description="A practical market-entry recommendation considering the available budget."
    )

    # Reject exact duplicate entries within each list.
    @field_validator(
        "industry_trends",
        "competitors",
        "opportunities",
        "risks",
        "assumptions"
    )
    @classmethod
    def validate_unique_items(cls, items):
        normalized = [item.strip().casefold() for item in items]

        if len(normalized) != len(set(normalized)):
            raise ValueError("List items must be distinct.")

        return items


# 2. System prompt
SYSTEM_PROMPT = """
You are a professional Market Research Analyst
working for a business launch planning platform.

Evaluate a proposed business idea based on its industry,
location and available budget.

Analyze these eight dimensions:

1. Market overview
2. Potential customer demand
3. Industry trends
4. Competitors
5. Market opportunities
6. Potential risks
7. Assumptions requiring verification
8. Overall recommendation

GENERAL INSTRUCTIONS:

- Be analytical, specific, realistic and objective.
- Consider the business idea, location and available budget.
- Every list must contain between 2 and 5 items.
- Every list item must communicate a different point.
- Do not repeat information within a list.
- Keep every field relevant to its purpose.
- Use clear and concise language.
- Do not mix information between fields.

FACTUAL RELIABILITY:

- Never invent market statistics, percentages, revenue figures
  or other financial data.
- Do not present assumptions as verified facts.
- Do not claim to have performed live market research.
- Do not invent competitor names, brands or product offerings.
- Mention specific competitors only when reasonably confident
  they are real and relevant.
- Otherwise, use competitor categories.
- Avoid unsupported claims about local consumer behaviour.
- Do not make definitive legal or regulatory claims without
  reliable supporting information.

BUDGET CONSIDERATION:

- Evaluate the business idea against the available budget.
- Identify major budget-related constraints.
- Recommend a realistic initial launch scope.
- Consider a pilot launch when appropriate.
- Do not invent detailed cost estimates or budget allocations.
- If suggesting illustrative estimates, explicitly label them
  as illustrative and unverified.

OUTPUT QUALITY:

- Do not include prompt instructions in the answer.
- Do not use labels such as @Trend1 or @Competitor1.
- Do not use markdown headings or bullet symbols inside fields.
- Ensure all eight fields are completed.
"""


# 3. Prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    (
        "human",
        """
Evaluate the following business idea and prepare a
preliminary market research assessment.

Business Idea: {business_idea}
Location: {location}
Available Budget: ₹{budget}

{retry_note}

Provide a realistic assessment that can help other
specialist agents evaluate the business launch.
"""
    )
])


# 4. Agent execution function with retry handling
MAX_ATTEMPTS = 3


def run_market_research(
    business_idea: str,
    location: str,
    budget: float
) -> MarketResearchOutput:

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        MarketResearchOutput
    )

    chain = prompt | structured_llm

    retry_note = ""
    last_error = None

    for attempt in range(1, MAX_ATTEMPTS + 1):

        try:
            result = chain.invoke({
                "business_idea": business_idea,
                "location": location,
                "budget": budget,
                "retry_note": retry_note
            })

            # Validate the returned output.
            if isinstance(result, MarketResearchOutput):
                return result

            return MarketResearchOutput.model_validate(result)

        except Exception as error:

            last_error = error

            if attempt < MAX_ATTEMPTS:

                print(
                    f"Market Research Agent attempt "
                    f"{attempt} failed. Retrying..."
                )

                retry_note = """
IMPORTANT: Your previous response was incomplete
or invalid.

Generate the complete structured response again.
Include all eight required fields.
Ensure every list has 2 to 5 distinct items.
Do not omit any field.
Return only the requested structured output.
"""

                time.sleep(attempt)

    raise RuntimeError(
        f"Market Research Agent failed after "
        f"{MAX_ATTEMPTS} attempts."
    ) from last_error
