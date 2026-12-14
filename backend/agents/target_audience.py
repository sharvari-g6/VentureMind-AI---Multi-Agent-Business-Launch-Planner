
import json
import time

from pydantic import BaseModel, Field, field_validator
from langchain_core.prompts import ChatPromptTemplate

from backend.llm import get_llm


# 1. Structured output schema
class TargetAudienceOutput(BaseModel):

    target_segments: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Potential customer segments relevant to the business."
    )

    primary_persona: str = Field(
        description="A detailed description of the most promising potential customer."
    )

    demographics: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Potential demographic characteristics of target customers."
    )

    psychographics: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Potential customer interests, preferences and motivations."
    )

    pain_points: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Problems the proposed business could solve for customers."
    )

    buying_behaviour: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Potential purchase motivations and buying patterns."
    )

    preferred_channels: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Potential channels for reaching and engaging customers."
    )

    willingness_to_pay: str = Field(
        description="Qualitative assessment of potential willingness to pay. Avoid unsupported precise figures."
    )

    assumptions: list[str] = Field(
        min_length=2,
        max_length=5,
        description="Customer-related assumptions requiring validation."
    )

    recommendation: str = Field(
        description="Practical recommendation for targeting and validating the primary audience."
    )

    @field_validator(
        "target_segments",
        "demographics",
        "psychographics",
        "pain_points",
        "buying_behaviour",
        "preferred_channels",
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
You are a professional Customer Research and Target Audience Analyst.

Your task is to identify potential customers for a proposed business.

Analyze:
1. Potential target customer segments
2. Primary customer persona
3. Demographic characteristics
4. Psychographic characteristics
5. Customer pain points
6. Buying behaviour
7. Preferred marketing channels
8. Qualitative willingness to pay
9. Customer assumptions requiring validation
10. Targeting recommendation

INSTRUCTIONS:

- Consider the business idea, location and available budget.
- Identify realistic and relevant customer segments.
- Explain why the identified customers might need the product.
- Distinguish the primary audience from secondary audiences.
- Every list must contain 2 to 5 distinct items.
- Avoid repeating the same information across list items.
- Keep the response structured and concise.

FACTUAL RELIABILITY:

- Do not present assumptions as verified customer research.
- Do not invent survey results, statistics or customer data.
- Do not claim to have interviewed or surveyed customers.
- Avoid unsupported exact age, income or spending figures.
- Clearly identify demographic and behavioural characteristics
  as potential profiles, not established facts.
- Do not invent precise willingness-to-pay figures.
- Identify assumptions that require real-world validation.

BUDGET CONSIDERATION:

- Consider whether the proposed audience is reachable
  within the available business budget.
- Recommend practical customer acquisition channels.
- Prefer focused initial customer segments over
  unnecessarily broad targeting.

REVISION INSTRUCTIONS:

- If revision instructions are provided, address them carefully.
- Use the previous output as context when revising.
- Improve the specific sections identified by the Critic.
- Preserve valid information that does not need revision.
- Do not introduce unsupported customer research or statistics.
- Ensure the revised output remains consistent with the
  business idea, location and available budget.
- Do not blindly repeat the previous output.

OUTPUT:

- Complete every required field.
- Do not include markdown headings inside field values.
- Do not return prompt instructions.
- Use clear and professional language.
"""


# 3. Prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    (
        "human",
        """
Analyze the potential target audience for this business.

Business Idea: {business_idea}
Location: {location}
Available Budget: ₹{budget}

PREVIOUS OUTPUT:
{previous_output}

REVISION INSTRUCTIONS:
{revision_instruction}

{retry_note}

Identify realistic potential customers and explain
how the business could effectively reach them.

If this is a revision, use the previous output and
revision instructions to improve the analysis.
"""
    )
])


# 4. Agent execution
MAX_ATTEMPTS = 3


def run_target_audience(
    business_idea: str,
    location: str,
    budget: float,
    revision_instruction: str | None = None,
    previous_output: dict | None = None
) -> TargetAudienceOutput:

    llm = get_llm()

    structured_llm = llm.with_structured_output(
        TargetAudienceOutput
    )

    chain = prompt | structured_llm

    retry_note = ""
    last_error = None

    previous_output_context = (
        json.dumps(previous_output, indent=2, ensure_ascii=False)
        if previous_output is not None
        else "No previous output. This is the initial analysis."
    )

    revision_context = (
        revision_instruction.strip()
        if revision_instruction and revision_instruction.strip()
        else "No revision instructions. Perform the initial analysis."
    )

    for attempt in range(1, MAX_ATTEMPTS + 1):

        try:
            result = chain.invoke({
                "business_idea": business_idea,
                "location": location,
                "budget": budget,
                "previous_output": previous_output_context,
                "revision_instruction": revision_context,
                "retry_note": retry_note
            })

            if isinstance(result, TargetAudienceOutput):
                return result

            return TargetAudienceOutput.model_validate(result)

        except Exception as error:

            last_error = error

            if attempt < MAX_ATTEMPTS:

                print(
                    f"Target Audience Agent attempt "
                    f"{attempt} failed. Retrying..."
                )

                retry_note = """
Your previous response was incomplete or invalid.

Generate the complete structured response again.
Include every required field.
Ensure all lists contain 2 to 5 distinct items.
Do not omit any fields.
Avoid unsupported factual claims.
Follow the revision instructions if provided.
"""

                time.sleep(attempt)

    raise RuntimeError(
        f"Target Audience Agent failed after "
        f"{MAX_ATTEMPTS} attempts."
    ) from last_error
