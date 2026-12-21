
import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.llm import get_llm


# ==================================================
# CRITIC OUTPUT SCHEMA
# ==================================================

class CriticOutput(BaseModel):
    """
    Structured evaluation produced by the Critic Agent.
    """

    quality_score: float = Field(
        ge=0,
        le=100,
        description="Overall business plan quality score from 0 to 100."
    )

    review_status: Literal[
        "revision_required",
        "ready_for_human_review"
    ]

    strengths: list[str] = Field(
        description="Strong points found across the agent outputs."
    )

    critical_issues: list[str] = Field(
        description="Important problems that should be addressed."
    )

    warnings: list[str] = Field(
        description="Potential weaknesses or risks that need attention."
    )

    recommendations: list[str] = Field(
        description="Specific and actionable recommendations."
    )

    revision_required: bool = Field(
        description="Whether the business plan needs another revision."
    )

    reasoning_summary: str = Field(
        description="Short explanation supporting the evaluation."
    )


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def _to_dict(value: Any) -> dict:
    """Convert a Pydantic model or dictionary into a dictionary."""

    if isinstance(value, dict):
        return value

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")

    return {}


def _has_validation_errors(validation_report: dict) -> bool:
    """
    Determine whether deterministic validation found errors.

    Validation errors always require revision.
    """

    error_count = validation_report.get("error_count", 0)

    try:
        if int(error_count) > 0:
            return True
    except (TypeError, ValueError):
        pass

    issues = validation_report.get("issues", [])

    if isinstance(issues, list):
        for issue in issues:
            if (
                isinstance(issue, dict)
                and issue.get("severity") == "error"
            ):
                return True

    return validation_report.get("validation_status") == "issues_found"


# ==================================================
# CRITIC AGENT
# ==================================================

def run_critic_review(
    business_input: dict,
    agent_outputs: dict,
    validation_report: dict,
) -> CriticOutput:
    """
    Review specialist agent outputs and the cross-agent
    validation report.

    Uses function calling to enforce the CriticOutput schema.
    """

    business_input = _to_dict(business_input)
    agent_outputs = _to_dict(agent_outputs)
    validation_report = _to_dict(validation_report)

    if not business_input:
        raise ValueError("Business input cannot be empty.")

    if not agent_outputs:
        raise ValueError("Agent outputs cannot be empty.")

    if not validation_report:
        raise ValueError("Validation report cannot be empty.")

    required_agents = [
        "market_research",
        "target_audience",
        "cost_estimation",
        "marketing_strategy",
        "financial_analysis",
    ]

    missing_agents = [
        agent
        for agent in required_agents
        if not isinstance(agent_outputs.get(agent), dict)
        or not agent_outputs.get(agent)
    ]

    if missing_agents:
        raise ValueError(
            "Missing or empty agent outputs: "
            + ", ".join(missing_agents)
        )

    # --------------------------------------------------
    # PREPARE REVIEW CONTEXT
    # --------------------------------------------------

    review_context = {
        "business_input": business_input,
        "agent_outputs": agent_outputs,
        "validation_report": validation_report,
    }

    context_json = json.dumps(
        review_context,
        indent=2,
        ensure_ascii=False,
        default=str,
    )

    prompt = f"""
You are the Critic Agent in VentureMind AI,
a multi-agent business launch planning system.

Your responsibility is to independently evaluate the
business plan produced by five specialist agents.

Review the following information carefully:

{context_json}

EVALUATION CRITERIA

1. Market Research
   - Is the market analysis relevant?
   - Are claims and competitor observations credible?
   - Are important market risks identified?

2. Target Audience
   - Is the target audience clearly defined?
   - Does it align with the business idea and market research?
   - Are customer assumptions realistic?

3. Cost Estimation
   - Are investment estimates reasonable?
   - Are setup and operating costs considered?
   - Is the investment compatible with the available budget?

4. Marketing Strategy
   - Does the strategy target the identified audience?
   - Are marketing allocations reasonable?
   - Are acquisition targets realistic?

5. Financial Analysis
   - Are revenue and cost assumptions reasonable?
   - Is projected profitability credible?
   - Are break-even, ROI, cash flow and financial risks considered?
   - Does the financial analysis align with cost estimation?

6. Cross-Agent Consistency
   - Review every issue in the validation report.
   - Identify contradictions between specialist agents.
   - Pay particular attention to budget and financial inconsistencies.

IMPORTANT RULES

- Do not invent facts or figures.
- Do not treat unsupported assumptions as verified facts.
- Do not blindly trust an agent's conclusions.
- Give specific and actionable feedback.
- Distinguish critical issues from warnings.
- Support the quality score using the actual outputs.
- Mention important missing information.
- Do not recommend accepting a plan with unresolved critical problems.

REVISION DECISION

Set revision_required to true when important problems need
correction by one or more specialist agents.

Set review_status to:
- "revision_required" when revisions are needed.
- "ready_for_human_review" when the plan is sufficiently
  consistent and can proceed to human review.

QUALITY SCORE

Assign a realistic score from 0 to 100:
- 90–100: Excellent.
- 75–89: Good.
- 60–74: Moderate.
- 40–59: Weak.
- 0–39: Very poor or incomplete.

OUTPUT REQUIREMENTS

Return ALL the fields defined in the CriticOutput schema.

The required fields are:

1. quality_score
2. review_status
3. strengths
4. critical_issues
5. warnings
6. recommendations
7. revision_required
8. reasoning_summary

Do not replace these fields with alternative names.

Every list field must contain a list of strings.
Do not omit any required field.
"""


    # --------------------------------------------------
    # STRUCTURED OUTPUT GENERATION
    # --------------------------------------------------

    last_error = None

    for attempt in range(1, 4):

        try:
            print(
                f"\n[CRITIC AGENT] Generating structured review "
                f"(attempt {attempt}/3)..."
            )

            llm = get_llm()

            # Function calling supplies the Pydantic schema
            # to the model instead of relying on prompt-only JSON.
            structured_llm = llm.with_structured_output(
                CriticOutput,
                method="function_calling",
            )

            retry_prompt = prompt

            if last_error is not None:
                retry_prompt += f"""

PREVIOUS ATTEMPT ERROR

Your previous response could not be validated.

Error:
{str(last_error)}

Correct the previous issue.

Return the complete CriticOutput structure.
Do not omit any required fields.
"""

            result = structured_llm.invoke(retry_prompt)

            if isinstance(result, CriticOutput):
                critic_output = result

            elif isinstance(result, dict):
                critic_output = CriticOutput.model_validate(result)

            else:
                raise TypeError(
                    "Critic returned an unsupported output type: "
                    f"{type(result).__name__}"
                )

            # --------------------------------------------------
            # DETERMINISTIC VALIDATION SAFEGUARD
            # --------------------------------------------------

            if _has_validation_errors(validation_report):

                critic_output.revision_required = True
                critic_output.review_status = "revision_required"

                for issue in validation_report.get("issues", []):

                    if (
                        isinstance(issue, dict)
                        and issue.get("severity") == "error"
                    ):
                        message = issue.get("message", "")

                        if (
                            message
                            and message not in critic_output.critical_issues
                        ):
                            critic_output.critical_issues.append(message)

                if not critic_output.reasoning_summary:
                    critic_output.reasoning_summary = (
                        "Revision is mandatory because the "
                        "Cross-Agent Validator detected errors."
                    )

            # --------------------------------------------------
            # SUCCESS
            # --------------------------------------------------

            print(
                "\n[CRITIC AGENT] Review completed. "
                f"Quality Score: {critic_output.quality_score}/100"
            )

            print(
                "[CRITIC AGENT] Review Status: "
                f"{critic_output.review_status}"
            )

            print(
                "[CRITIC AGENT] Critical Issues: "
                f"{len(critic_output.critical_issues)}"
            )

            return critic_output

        except Exception as error:

            last_error = error

            print(
                f"[CRITIC AGENT] Attempt {attempt}/3 failed: "
                f"{type(error).__name__}: {error}"
            )

    raise RuntimeError(
        "Critic Agent failed after 3 attempts. "
        f"Last error: {last_error}"
    )
