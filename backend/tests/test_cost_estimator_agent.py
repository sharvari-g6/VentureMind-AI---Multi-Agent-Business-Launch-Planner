
from copy import deepcopy

from langchain_core.runnables import RunnableLambda

from backend.agents.cost_estimator import (
    CostEstimatorOutput,
    run_cost_estimation,
)


MOCK_RESPONSE = {
    "cost_categories": [
        "Equipment and kitchen setup: illustrative ₹2–3 lakh",
        "Initial inventory: illustrative ₹50,000–₹1 lakh",
        "Marketing and launch: illustrative ₹30,000–₹60,000"
    ],
    "one_time_costs": [
        "Initial equipment purchase",
        "Branding and setup expenses"
    ],
    "recurring_costs": [
        "Monthly rent and utilities",
        "Staff and operating expenses"
    ],
    "estimated_initial_investment": (
        "Illustrative ₹4–7 lakh, subject to local quotations."
    ),
    "estimated_initial_investment_min_inr": 400000,
    "estimated_initial_investment_max_inr": 700000,
    "estimated_monthly_operating_cost": (
        "Illustrative ₹1–2 lakh, depending on scale."
    ),
    "contingency_reserve": (
        "Consider reserving approximately 10–15% "
        "of the planned startup budget; validate requirements."
    ),
    "budget_feasibility": "This value should be overridden by the calculator.",
    "cost_reduction_strategies": [
        "Begin with a limited menu and delivery area",
        "Use rented or shared facilities where practical"
    ],
    "assumptions": [
        "Local equipment prices remain within estimated ranges",
        "The business begins with a small operating scale"
    ],
    "recommendation": (
        "Obtain local quotations and validate working capital "
        "before committing to a full launch."
    )
}


class FakeLLM:

    def with_structured_output(self, schema):
        assert schema == CostEstimatorOutput

        return RunnableLambda(
            lambda prompt_value: schema.model_validate(
                deepcopy(MOCK_RESPONSE)
            )
        )


def setup_fake_llm(monkeypatch):
    monkeypatch.setattr(
        "backend.agents.cost_estimator.get_llm",
        lambda: FakeLLM()
    )


def test_cost_estimator_returns_structured_output(monkeypatch):

    setup_fake_llm(monkeypatch)

    result = run_cost_estimation(
        "Healthy food delivery startup",
        "Mumbai",
        1000000
    )

    assert isinstance(result, CostEstimatorOutput)


def test_cost_estimator_contains_required_fields(monkeypatch):

    setup_fake_llm(monkeypatch)

    result = run_cost_estimation(
        "Healthy food delivery startup",
        "Mumbai",
        1000000
    )

    assert result.cost_categories
    assert result.one_time_costs
    assert result.recurring_costs
    assert result.estimated_initial_investment
    assert result.estimated_initial_investment_min_inr == 400000
    assert result.estimated_initial_investment_max_inr == 700000
    assert result.estimated_monthly_operating_cost
    assert result.contingency_reserve
    assert result.budget_feasibility
    assert result.cost_reduction_strategies
    assert result.assumptions
    assert result.recommendation


def test_cost_estimator_lists_have_valid_lengths(monkeypatch):

    setup_fake_llm(monkeypatch)

    result = run_cost_estimation(
        "Healthy food delivery startup",
        "Mumbai",
        1000000
    )

    assert 3 <= len(result.cost_categories) <= 7
    assert 2 <= len(result.one_time_costs) <= 5
    assert 2 <= len(result.recurring_costs) <= 5
    assert 2 <= len(result.cost_reduction_strategies) <= 5
    assert 2 <= len(result.assumptions) <= 5


def test_cost_estimator_lists_are_distinct(monkeypatch):

    setup_fake_llm(monkeypatch)

    result = run_cost_estimation(
        "Healthy food delivery startup",
        "Mumbai",
        1000000
    )

    for items in [
        result.cost_categories,
        result.one_time_costs,
        result.recurring_costs,
        result.cost_reduction_strategies,
        result.assumptions,
    ]:
        normalized = [item.strip().casefold() for item in items]
        assert len(normalized) == len(set(normalized))


def test_budget_feasibility_when_full_range_fits(monkeypatch):

    setup_fake_llm(monkeypatch)

    result = run_cost_estimation(
        "Healthy food delivery startup",
        "Mumbai",
        1000000
    )

    assert "full estimated initial investment range fits" in (
        result.budget_feasibility
    )
    assert "₹3,00,000.00" in result.budget_feasibility


def test_budget_feasibility_when_only_lower_range_fits(monkeypatch):

    setup_fake_llm(monkeypatch)

    result = run_cost_estimation(
        "Healthy food delivery startup",
        "Mumbai",
        500000
    )

    assert "covers the lower end" in result.budget_feasibility
    assert "₹2,00,000.00" in result.budget_feasibility


def test_budget_feasibility_when_budget_is_insufficient(monkeypatch):

    setup_fake_llm(monkeypatch)

    result = run_cost_estimation(
        "Healthy food delivery startup",
        "Mumbai",
        300000
    )

    assert "insufficient even for the lower end" in (
        result.budget_feasibility
    )
    assert "₹1,00,000.00" in result.budget_feasibility


def test_cost_estimator_rejects_invalid_investment_range(monkeypatch):

    setup_fake_llm(monkeypatch)

    MOCK_RESPONSE["estimated_initial_investment_min_inr"] = 800000
    MOCK_RESPONSE["estimated_initial_investment_max_inr"] = 400000

    try:
        try:
            run_cost_estimation(
                "Healthy food delivery startup",
                "Mumbai",
                1000000
            )
            assert False, "Expected invalid investment range to fail."
        except RuntimeError:
            pass
    finally:
        MOCK_RESPONSE["estimated_initial_investment_min_inr"] = 400000
        MOCK_RESPONSE["estimated_initial_investment_max_inr"] = 700000


def test_cost_estimator_rejects_negative_budget(monkeypatch):

    setup_fake_llm(monkeypatch)

    try:
        run_cost_estimation(
            "Healthy food delivery startup",
            "Mumbai",
            -1000
        )
        assert False, "Expected negative budget to fail."
    except ValueError as error:
        assert "non-negative" in str(error)


def test_cost_estimator_rejects_empty_business_idea(monkeypatch):

    setup_fake_llm(monkeypatch)

    try:
        run_cost_estimation("", "Mumbai", 1000000)
        assert False, "Expected empty business idea to fail."
    except ValueError as error:
        assert "Business idea" in str(error)
