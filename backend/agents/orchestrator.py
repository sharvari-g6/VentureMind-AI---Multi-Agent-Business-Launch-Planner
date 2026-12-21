
from typing import Literal, Any
import json
import time

from pydantic import BaseModel, Field

from backend.llm import get_llm


# ==================================================
# CONSTANTS
# ==================================================

SPECIALIST_AGENTS = [
    "market_research",
    "target_audience",
    "cost_estimation",
    "marketing_strategy",
    "financial_analysis",
]

MAX_ATTEMPTS = 3


# ==================================================
# PYDANTIC OUTPUT MODEL
# ==================================================

class OrchestratorOutput(BaseModel):

    decision: Literal[
        "revise",
        "ready_for_human_review"
    ]

    agents_to_revise: list[
        Literal[
            "market_research",
            "target_audience",
            "cost_estimation",
            "marketing_strategy",
            "financial_analysis",
        ]
    ] = Field(default_factory=list)

    revision_instructions: dict[str, str] = Field(
        default_factory=dict
    )

    reasoning_summary: str


# ==================================================
# HELPER
# ==================================================

def convert_to_dict(value: Any) -> dict:

    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")

    if isinstance(value, dict):
        return value

    raise TypeError(
        f"Unsupported input type: {type(value).__name__}"
    )


# ==================================================
# ORCHESTRATOR AGENT
# ==================================================

def run_orchestrator(
    business_input: dict,
    agent_outputs: dict,
    validation_report: dict,
    critic_feedback: dict,
    revision_count: int = 0,
    max_revisions: int = 2,
) -> OrchestratorOutput:

    """
    Decide whether specialist agents need to revise
    their outputs or whether the plan is ready
    for human review.
    """

    # --------------------------------------------------
    # 1. INPUT VALIDATION
    # --------------------------------------------------

    if not isinstance(business_input, dict):
        raise ValueError("business_input must be a dictionary")

    if not isinstance(agent_outputs, dict):
        raise ValueError("agent_outputs must be a dictionary")

    if not isinstance(validation_report, dict):
        raise ValueError("validation_report must be a dictionary")

    if not isinstance(critic_feedback, dict):
        raise ValueError("critic_feedback must be a dictionary")

    required_inputs = [
        "business_idea",
        "location",
        "budget",
    ]

    for field in required_inputs:
        if field not in business_input:
            raise ValueError(
                f"Missing business input: {field}"
            )

    for agent in SPECIALIST_AGENTS:
        if not agent_outputs.get(agent):
            raise ValueError(
                f"Missing agent output: {agent}"
            )

    if "revision_required" not in critic_feedback:
        raise ValueError(
            "Critic feedback must contain revision_required"
        )

    if (
        isinstance(revision_count, bool)
        or not isinstance(revision_count, int)
        or revision_count < 0
    ):
        raise ValueError(
            "revision_count must be a non-negative integer"
        )

    if (
        isinstance(max_revisions, bool)
        or not isinstance(max_revisions, int)
        or max_revisions < 0
    ):
        raise ValueError(
            "max_revisions must be a non-negative integer"
        )

    # --------------------------------------------------
    # 2. CHECK CRITIC DECISION
    # --------------------------------------------------

    critic_requires_revision = bool(
        critic_feedback["revision_required"]
    )

    # --------------------------------------------------
    # 3. MAXIMUM REVISION SAFEGUARD
    # --------------------------------------------------

    if revision_count >= max_revisions and critic_requires_revision:

        return OrchestratorOutput(
            decision="ready_for_human_review",
            agents_to_revise=[],
            revision_instructions={},
            reasoning_summary=(
                "The maximum revision limit has been reached. "
                "The plan is being forwarded for human review "
                "with the remaining Critic feedback visible."
            ),
        )

    # --------------------------------------------------
    # 4. IF CRITIC APPROVES, SKIP REVISION
    # --------------------------------------------------

    if not critic_requires_revision:

        return OrchestratorOutput(
            decision="ready_for_human_review",
            agents_to_revise=[],
            revision_instructions={},
            reasoning_summary=(
                "The Critic has not requested revisions. "
                "The plan is ready for human review."
            ),
        )

    # --------------------------------------------------
    # 5. PREPARE ORCHESTRATOR PROMPT
    # --------------------------------------------------

    prompt_data = {
        "business_input": business_input,
        "agent_outputs": agent_outputs,
        "validation_report": validation_report,
        "critic_feedback": critic_feedback,
        "revision_count": revision_count,
        "max_revisions": max_revisions,
        "available_agents": SPECIALIST_AGENTS,
    }

    prompt = f"""
You are the Orchestrator Agent of VentureMind AI.

Your responsibility is to coordinate specialist agents
and improve the business launch plan.

Review the following information:

{json.dumps(prompt_data, ensure_ascii=False, indent=2, default=str)}

The available specialist agents are:

1. market_research
2. target_audience
3. cost_estimation
4. marketing_strategy
5. financial_analysis

YOUR TASKS:

1. Study the Critic's critical issues and recommendations.
2. Study the cross-agent validation report.
3. Identify which specialist agents produced outputs
   that need correction.
4. Select only the agents that genuinely need revision.
5. Provide specific revision instructions for each
   selected agent.
6. Avoid asking unrelated agents to rerun.

IMPORTANT RULES:

- The Critic has requested revision.
- Your decision must therefore be "revise".
- Select at least one specialist agent.
- Use only the exact agent names listed above.
- Every selected agent must have a corresponding
  revision instruction.
- Instructions must be specific and actionable.
- Do not invent business information.
- Do not modify the original business requirements.
- Do not select every agent unless every agent
  genuinely requires revision.

OUTPUT FORMAT:

Return ONLY a valid JSON object.

The JSON object must follow this structure:

{{
    "decision": "revise",
    "agents_to_revise": [
        "cost_estimation"
    ],
    "revision_instructions": {{
        "cost_estimation": "Specific correction instructions."
    }},
    "reasoning_summary": "Explain why these agents need revision."
}}

The example above is illustrative.
Select agents based on the actual evidence.

Your response must be valid JSON.
"""

    # --------------------------------------------------
    # 6. CALL LLM WITH RETRIES
    # --------------------------------------------------

    last_error = None
    retry_note = ""

    llm = get_llm().with_structured_output(
        OrchestratorOutput,
        method="json_mode",
    )

    for attempt in range(1, MAX_ATTEMPTS + 1):

        try:

            current_prompt = prompt + retry_note

            result = llm.invoke(current_prompt)

            output = convert_to_dict(result)

            orchestrator_output = OrchestratorOutput(
                **output
            )

            # --------------------------------------------------
            # 7. ENFORCE DECISION SAFEGUARDS
            # --------------------------------------------------

            if orchestrator_output.decision != "revise":
                orchestrator_output.decision = "revise"

            selected_agents = list(
                dict.fromkeys(
                    orchestrator_output.agents_to_revise
                )
            )

            # Remove any unexpected agent names defensively.
            selected_agents = [
                agent
                for agent in selected_agents
                if agent in SPECIALIST_AGENTS
            ]

            # If the LLM did not select an agent,
            # conservatively request all agents to review.
            if not selected_agents:
                selected_agents = SPECIALIST_AGENTS.copy()

            instructions = (
                orchestrator_output.revision_instructions.copy()
            )

            # Ensure every selected agent has instructions.
            for agent in selected_agents:

                if not instructions.get(agent):

                    instructions[agent] = (
                        "Review your existing output against "
                        "the Critic feedback and validation report. "
                        "Correct relevant issues without inventing "
                        "unsupported information."
                    )

            final_output = OrchestratorOutput(
                decision="revise",
                agents_to_revise=selected_agents,
                revision_instructions={
                    agent: instructions[agent]
                    for agent in selected_agents
                },
                reasoning_summary=(
                    orchestrator_output.reasoning_summary
                ),
            )

            print(
                "[ORCHESTRATOR] Review completed successfully."
            )

            print(
                "[ORCHESTRATOR] Selected agents:",
                ", ".join(final_output.agents_to_revise)
            )

            return final_output

        except Exception as error:

            last_error = error

            print(
                f"[ORCHESTRATOR] Attempt "
                f"{attempt}/{MAX_ATTEMPTS} failed: {error}"
            )

            if attempt < MAX_ATTEMPTS:

                retry_note = f"""

RETRY INSTRUCTION:

Your previous attempt failed.

Previous error:
{str(error)[:1000]}

Generate the complete response again.
Return a valid JSON object matching the required schema.
Include all required fields and valid agent names.
"""

                time.sleep(attempt)

    # --------------------------------------------------
    # 8. FAIL SAFELY
    # --------------------------------------------------

    raise RuntimeError(
        f"Orchestrator failed after {MAX_ATTEMPTS} attempts"
    ) from last_error
