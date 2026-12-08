
import json
from pathlib import Path

from backend.agents.market_research import run_market_research
from backend.agents.target_audience import run_target_audience
from backend.agents.cost_estimator import run_cost_estimation
from backend.agents.marketing_strategist import run_marketing_strategy
from backend.agents.financial_analyst import run_financial_analysis

from backend.tools.cross_agent_validator import validate_agent_consistency


# --------------------------------------------------
# TEST BUSINESS INPUT
# --------------------------------------------------

BUSINESS_INPUT = {
    "business_idea": "Healthy meal subscription startup",
    "location": "Mumbai, India",
    "budget": 500000
}


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def convert_to_dict(result):
    """Convert a Pydantic model into a JSON-compatible dictionary."""

    if hasattr(result, "model_dump"):
        return result.model_dump(mode="json")

    if isinstance(result, dict):
        return result

    raise TypeError(
        f"Unsupported agent output type: {type(result).__name__}"
    )


def print_output(agent_name, result):
    """Print an agent's structured output."""

    print("\n" + "=" * 70)
    print(f"{agent_name.upper()} OUTPUT")
    print("=" * 70)

    print(json.dumps(
        convert_to_dict(result),
        indent=4,
        ensure_ascii=False
    ))


def print_validation_report(report):
    """Print the cross-agent consistency validation report."""

    print("\n" + "=" * 70)
    print("CROSS-AGENT CONSISTENCY VALIDATION")
    print("=" * 70)

    print(json.dumps(
        report,
        indent=4,
        ensure_ascii=False
    ))


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

def main():

    idea = BUSINESS_INPUT["business_idea"]
    location = BUSINESS_INPUT["location"]
    budget = BUSINESS_INPUT["budget"]

    results = {}

    print("\n" + "#" * 70)
    print("VENTUREMIND AI - REAL AGENT EXECUTION")
    print("#" * 70)

    print(f"\nBusiness Idea : {idea}")
    print(f"Location      : {location}")
    print(f"Budget        : Rs. {budget:,.2f}")

    try:

        # 1. MARKET RESEARCH AGENT
        print("\n[1/5] Running Market Research Agent...")

        market_result = run_market_research(
            business_idea=idea,
            location=location,
            budget=budget
        )

        results["market_research"] = convert_to_dict(market_result)

        print_output("Market Research", market_result)


        # 2. TARGET AUDIENCE AGENT
        print("\n[2/5] Running Target Audience Agent...")

        audience_result = run_target_audience(
            business_idea=idea,
            location=location,
            budget=budget
        )

        results["target_audience"] = convert_to_dict(audience_result)

        print_output("Target Audience", audience_result)


        # 3. COST ESTIMATOR AGENT
        print("\n[3/5] Running Cost Estimator Agent...")

        cost_result = run_cost_estimation(
            business_idea=idea,
            location=location,
            budget=budget
        )

        results["cost_estimation"] = convert_to_dict(cost_result)

        print_output("Cost Estimator", cost_result)


        # 4. MARKETING STRATEGIST AGENT
        print("\n[4/5] Running Marketing Strategist Agent...")

        minimum_investment = (
            cost_result.estimated_initial_investment_min_inr
        )

        provisional_remaining_budget = max(
            0,
            budget - minimum_investment
        )

        print(
            "\nProvisional Marketing Budget: "
            f"Rs. {provisional_remaining_budget:,.2f}"
        )

        marketing_result = run_marketing_strategy(
            business_idea=idea,
            location=location,
            budget=provisional_remaining_budget
        )

        results["marketing_strategy"] = convert_to_dict(marketing_result)

        print_output("Marketing Strategist", marketing_result)


        # 5. FINANCIAL ANALYST AGENT
        print("\n[5/5] Running Financial Analyst Agent...")

        finance_result = run_financial_analysis(
            business_idea=idea,
            location=location,
            budget=budget,
            cost_estimation=results["cost_estimation"]
        )

        results["financial_analysis"] = convert_to_dict(finance_result)

        print_output("Financial Analyst", finance_result)


        # --------------------------------------------------
        # 6. CROSS-AGENT CONSISTENCY VALIDATION
        # --------------------------------------------------

        print("\n[6/6] Running Cross-Agent Consistency Validator...")

        validation_report = validate_agent_consistency(
            business_input=BUSINESS_INPUT,
            agent_outputs=results
        )

        print_validation_report(validation_report)


        # --------------------------------------------------
        # SAVE COMPLETE RESULTS
        # --------------------------------------------------

        final_output = {
            "business_input": BUSINESS_INPUT,
            "agent_outputs": results,
            "validation_report": validation_report
        }

        project_root = Path(__file__).resolve().parent.parent

        output_directory = project_root / "outputs"
        output_directory.mkdir(parents=True, exist_ok=True)

        output_file = output_directory / "real_agent_run.json"

        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(
                final_output,
                file,
                indent=4,
                ensure_ascii=False
            )

        print("\n" + "=" * 70)
        print("ALL FIVE AGENTS EXECUTED SUCCESSFULLY")
        print("CROSS-AGENT VALIDATION COMPLETED")
        print("=" * 70)

        print(f"\nValidation Status: {validation_report['validation_status']}")
        print(f"Total Issues     : {validation_report['total_issues']}")

        print(f"\nResults saved to:\n{output_file}")

    except Exception as error:

        print("\n" + "=" * 70)
        print("AGENT EXECUTION FAILED")
        print("=" * 70)

        print(f"\nError: {type(error).__name__}: {error}")

        raise


if __name__ == "__main__":
    main()
