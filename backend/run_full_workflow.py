
import json
import uuid
from pathlib import Path
from typing import Any

from langgraph.types import Command

from backend.graph.workflow import business_graph


# ==================================================
# BUSINESS INPUT
# ==================================================

BUSINESS_INPUT = {
    "business_idea": "Healthy meal subscription startup",
    "location": "Mumbai, India",
    "budget": 500000,
    "revision_count": 0,
    "max_revisions": 2,
}


# ==================================================
# OUTPUT DIRECTORY
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"


# ==================================================
# JSON SERIALIZATION
# ==================================================

def json_serializer(value: Any):
    """Convert supported objects into JSON-compatible values."""

    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")

    if hasattr(value, "dict"):
        return value.dict()

    if hasattr(value, "value"):
        return value.value

    if hasattr(value, "__dict__"):
        return value.__dict__

    return str(value)


def save_json(filename: str, data: Any):
    """Save workflow output as formatted JSON."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / filename

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            default=json_serializer,
        )

    print(f"\n[SAVED] {output_path}")


# ==================================================
# DISPLAY HELPERS
# ==================================================

def print_section(title: str):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def display_review_data(interrupt_info):
    """Display the business proposal presented for human review."""

    if isinstance(interrupt_info, dict):
        review_data = interrupt_info.get("review_data", {})
        message = interrupt_info.get("message", "")
    else:
        review_data = getattr(interrupt_info, "value", {})
        message = ""

    print_section("HUMAN REVIEW REQUIRED")

    if message:
        print(message)

    print("\nBUSINESS PROPOSAL:")
    print(
        json.dumps(
            review_data,
            indent=4,
            ensure_ascii=False,
            default=json_serializer,
        )
    )


# ==================================================
# TERMINAL HUMAN APPROVAL
# ==================================================

def get_human_decision():
    """
    Collect approval or rejection from the terminal.

    Rejection requires feedback.
    """

    while True:
        print("\n" + "-" * 65)
        print("HUMAN APPROVAL")
        print("-" * 65)

        decision = input(
            "\nApprove this business proposal? (yes/no): "
        ).strip().lower()

        if decision in ("yes", "y", "approve", "approved"):
            feedback = input(
                "Optional approval comments: "
            ).strip()

            return {
                "approved": True,
                "feedback": feedback,
            }

        if decision in ("no", "n", "reject", "rejected"):
            feedback = input(
                "\nEnter your feedback for revision: "
            ).strip()

            if not feedback:
                print(
                    "\nFeedback is required when rejecting "
                    "the proposal."
                )
                continue

            return {
                "approved": False,
                "feedback": feedback,
            }

        print("Invalid choice. Please enter yes or no.")


# ==================================================
# INTERRUPT HANDLING
# ==================================================

def get_interrupts(result):
    """Return LangGraph interrupt information, if present."""

    if not isinstance(result, dict):
        return []

    interrupts = result.get("__interrupt__", [])

    if not interrupts:
        return []

    return list(interrupts)


def get_interrupt_value(interrupt_info):
    """Extract the value from a LangGraph Interrupt object."""

    if isinstance(interrupt_info, dict):
        return interrupt_info

    return getattr(interrupt_info, "value", {})


# ==================================================
# MAIN WORKFLOW
# ==================================================

def main():

    print_section("VENTUREMIND AI")
    print("Multi-Agent Business Launch Planner")

    print("\nBUSINESS INPUT")
    print(f"Business Idea : {BUSINESS_INPUT['business_idea']}")
    print(f"Location      : {BUSINESS_INPUT['location']}")
    print(f"Budget        : ₹{BUSINESS_INPUT['budget']:,.2f}")
    print(f"Max Revisions : {BUSINESS_INPUT['max_revisions']}")

    # --------------------------------------------------
    # INITIALIZE COMPLETE BUSINESS STATE
    # --------------------------------------------------

    initial_state = {
        **BUSINESS_INPUT,

        "market_research": None,
        "target_audience": None,
        "cost_estimation": None,
        "marketing_strategy": None,
        "financial_analysis": None,

        "validation_report": None,
        "critic_feedback": None,
        "quality_score": None,

        "orchestrator_decision": None,
        "agents_to_revise": [],
        "revision_instructions": {},

        "human_approval": None,
        "human_feedback": None,
        "workflow_status": "started",

        "final_plan": None,
    }

    # A unique thread ID keeps this execution's checkpoint separate.
    thread_id = str(uuid.uuid4())

    config = {
        "configurable": {
            "thread_id": thread_id,
        }
    }

    print(f"\nWorkflow Thread ID: {thread_id}")

    try:

        # --------------------------------------------------
        # START REAL LANGGRAPH EXECUTION
        # --------------------------------------------------

        print_section("STARTING REAL AGENTIC WORKFLOW")

        print(
            "\n[WORKFLOW] Executing specialist agents, "
            "validation, Critic and Orchestrator..."
        )

        result = business_graph.invoke(
            initial_state,
            config=config,
        )

        # --------------------------------------------------
        # HUMAN-IN-THE-LOOP RESUME CYCLE
        # --------------------------------------------------

        while True:

            interrupts = get_interrupts(result)

            if not interrupts:
                break

            interrupt_info = interrupts[0]
            interrupt_value = get_interrupt_value(interrupt_info)

            display_review_data(interrupt_value)

            human_response = get_human_decision()

            if human_response["approved"]:
                print("\n[HUMAN] Proposal approved.")
            else:
                print("\n[HUMAN] Proposal rejected.")
                print(
                    "[HUMAN] Revision feedback: "
                    f"{human_response['feedback']}"
                )

            print(
                "\n[LANGGRAPH] Resuming workflow "
                "from the saved checkpoint..."
            )

            # Resume the paused graph. The existing checkpoint
            # preserves the completed workflow state.
            result = business_graph.invoke(
                Command(resume=human_response),
                config=config,
            )

        # --------------------------------------------------
        # FINAL WORKFLOW RESULT
        # --------------------------------------------------

        print_section("WORKFLOW EXECUTION COMPLETED")

        final_state = result

        if not isinstance(final_state, dict):
            raise TypeError(
                "Expected the workflow to return a state dictionary."
            )

        workflow_status = final_state.get("workflow_status")

        print(f"\nWorkflow Status : {workflow_status}")
        print(
            "Revision Count  : "
            f"{final_state.get('revision_count', 0)}"
        )
        print(
            "Human Approval  : "
            f"{final_state.get('human_approval')}"
        )

        # --------------------------------------------------
        # SAVE COMPLETE WORKFLOW STATE
        # --------------------------------------------------

        save_json(
            "full_workflow_run.json",
            final_state,
        )

        # --------------------------------------------------
        # SAVE FINAL BUSINESS PLAN
        # --------------------------------------------------

        final_plan = final_state.get("final_plan")

        if final_plan:

            print_section("FINAL BUSINESS PLAN GENERATED")

            print(
                json.dumps(
                    final_plan,
                    indent=4,
                    ensure_ascii=False,
                    default=json_serializer,
                )
            )

            save_json(
                "final_business_plan.json",
                final_plan,
            )

            print_section("SUCCESS")
            print(
                "The complete business launch plan "
                "was generated after human approval."
            )

        elif workflow_status == "rejected_revision_limit_reached":

            print_section("WORKFLOW STOPPED")
            print(
                "The proposal was rejected and the maximum "
                "revision limit was reached."
            )
            print(
                "No final business plan was generated."
            )

        else:

            print_section("WORKFLOW FINISHED WITHOUT FINAL PLAN")
            print(
                "Check the saved workflow state to investigate "
                "the final workflow status."
            )

    except Exception as error:

        print_section("WORKFLOW EXECUTION FAILED")

        print(f"\nError Type : {type(error).__name__}")
        print(f"Error      : {error}")

        raise


# ==================================================
# ENTRY POINT
# ==================================================

if __name__ == "__main__":
    main()
