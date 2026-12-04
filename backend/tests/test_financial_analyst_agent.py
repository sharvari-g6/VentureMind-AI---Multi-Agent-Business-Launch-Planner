
import pytest

from langchain_core.runnables import RunnableLambda

from backend.agents.financial_analyst import (
    FinancialAnalysisOutput,
    run_financial_analysis,
)


MOCK_RESPONSE = {
    "revenue_assumptions": [
        "Revenue depends on monthly order volume",
        "Customer demand requires validation",
    ],

    "average_selling_price_inr": 250,
    "monthly_units": 1000,
    "variable_cost_per_unit_inr": 30,
    "fixed_monthly_cost_inr": 100000,

    "monthly_growth_rate_percent": 10,
    "projection_months": 3,

    # Deliberately incorrect values.
    # Python calculations should replace these.
    "estimated_monthly_revenue": "₹99,99,999",
    "estimated_monthly_profit_or_loss": "₹50,00,000 profit",
    "break_even_analysis": "Break-even at 10 orders",
    "roi_estimate": "ROI is 500%",
    "financial_viability": "Guaranteed profitable",

    "financial_risks": [
        "Lower-than-expected sales",
        "Higher operating expenses",
    ],

    "sensitivity_analysis": [
        "Sales may decrease",
        "Operating costs may increase",
    ],

    "assumptions": [
        "Illustrative monthly sales assumptions",
        "Operating costs remain within estimated ranges",
    ],

    "recommendation": (
        "Run a small pilot and validate unit economics"
    ),
}


COST_ESTIMATION = {
    "estimated_initial_investment_min_inr": 400000,
    "estimated_initial_investment_max_inr": 600000,
}


class FakeLLM:

    def with_structured_output(self, schema, **kwargs):

        return RunnableLambda(
            lambda _: schema.model_validate(
                MOCK_RESPONSE
            )
        )


def setup_fake_llm(monkeypatch):

    monkeypatch.setattr(
        "backend.agents.financial_analyst.get_llm",
        lambda: FakeLLM(),
    )


def run_test_analysis(monkeypatch):

    setup_fake_llm(monkeypatch)

    return run_financial_analysis(
        business_idea="Healthy food delivery startup",
        location="Mumbai",
        budget=1000000,
        cost_estimation=COST_ESTIMATION,
    )


# --------------------------------------------------
# 1. Basic structured output tests
# --------------------------------------------------

def test_financial_analysis_returns_structured_output(monkeypatch):

    result = run_test_analysis(monkeypatch)

    assert isinstance(
        result,
        FinancialAnalysisOutput
    )


def test_financial_analysis_contains_required_fields(monkeypatch):

    result = run_test_analysis(monkeypatch)

    assert result.estimated_monthly_revenue
    assert result.estimated_monthly_profit_or_loss
    assert result.break_even_analysis
    assert result.roi_estimate
    assert result.financial_viability
    assert result.cash_flow_analysis
    assert result.recommendation


def test_financial_analysis_lists_have_valid_lengths(monkeypatch):

    result = run_test_analysis(monkeypatch)

    assert 2 <= len(result.revenue_assumptions) <= 5
    assert 2 <= len(result.financial_risks) <= 5
    assert 2 <= len(result.sensitivity_analysis) <= 5
    assert 2 <= len(result.assumptions) <= 5


# --------------------------------------------------
# 2. Deterministic calculator integration tests
# --------------------------------------------------

def test_monthly_revenue_is_calculated_correctly(monkeypatch):

    result = run_test_analysis(monkeypatch)

    # ₹250 × 1,000 units = ₹2,50,000
    assert result.estimated_monthly_revenue == (
        "Calculated monthly revenue: ₹2,50,000.00."
    )


def test_monthly_profit_is_calculated_correctly(monkeypatch):

    result = run_test_analysis(monkeypatch)

    # 250000 - 30000 - 100000 = 120000
    assert result.estimated_monthly_profit_or_loss == (
        "Calculated monthly profit/loss: ₹1,20,000.00."
    )


def test_gross_and_net_profit_margins(monkeypatch):

    result = run_test_analysis(monkeypatch)

    assert result.gross_profit_margin_percent == 88.0
    assert result.net_profit_margin_percent == 48.0


def test_break_even_is_calculated_correctly(monkeypatch):

    result = run_test_analysis(monkeypatch)

    # 100000 / (250 - 30) = 454.54...
    # Rounded up = 455 units.
    assert "455 units per month" in result.break_even_analysis
    assert "₹1,13,750.00" in result.break_even_analysis


def test_roi_uses_initial_investment_midpoint(monkeypatch):

    result = run_test_analysis(monkeypatch)

    # Midpoint of ₹4L and ₹6L = ₹5L
    # Monthly profit = ₹1.2L
    # ROI = 120000 / 500000 × 100 = 24%
    assert result.initial_investment_used_inr == 500000
    assert "24.00%" in result.roi_estimate
    assert "not an annualized ROI" in result.roi_estimate


# --------------------------------------------------
# 3. Financial utility integration tests
# --------------------------------------------------

def test_monthly_revenue_projection(monkeypatch):

    result = run_test_analysis(monkeypatch)

    assert len(result.monthly_revenue_projection) == 3

    assert result.monthly_revenue_projection == [
        {
            "month": 1,
            "projected_revenue": 275000.0,
        },
        {
            "month": 2,
            "projected_revenue": 302500.0,
        },
        {
            "month": 3,
            "projected_revenue": 332750.0,
        },
    ]


def test_cash_flow_is_calculated_correctly(monkeypatch):

    result = run_test_analysis(monkeypatch)

    assert "₹5,00,000.00" in result.cash_flow_analysis
    assert "₹2,50,000.00" in result.cash_flow_analysis
    assert "₹1,30,000.00" in result.cash_flow_analysis
    assert "₹6,20,000.00" in result.cash_flow_analysis


def test_sensitivity_analysis_uses_calculated_values(monkeypatch):

    result = run_test_analysis(monkeypatch)

    assert len(result.sensitivity_analysis) == 4

    assert any(
        "Base case" in item
        and "₹1,20,000.00" in item
        for item in result.sensitivity_analysis
    )

    assert any(
        "20% revenue decline" in item
        and "₹70,000.00" in item
        for item in result.sensitivity_analysis
    )


# --------------------------------------------------
# 4. LLM output cannot override calculations
# --------------------------------------------------

def test_python_calculations_override_llm_financial_values(
    monkeypatch
):

    result = run_test_analysis(monkeypatch)

    assert "₹99,99,999" not in result.estimated_monthly_revenue
    assert "₹1,20,000.00" in (
        result.estimated_monthly_profit_or_loss
    )

    assert "Guaranteed profitable" not in (
        result.financial_viability
    )

    assert "455 units per month" in (
        result.break_even_analysis
    )


def test_financial_viability_uses_calculated_profit(monkeypatch):

    result = run_test_analysis(monkeypatch)

    assert "positive illustrative monthly" in (
        result.financial_viability
    )


# --------------------------------------------------
# 5. Initial investment fallback
# --------------------------------------------------

def test_initial_investment_falls_back_to_budget(monkeypatch):

    setup_fake_llm(monkeypatch)

    result = run_financial_analysis(
        business_idea="Healthy food delivery startup",
        location="Mumbai",
        budget=1000000,
        cost_estimation=None,
    )

    assert result.initial_investment_used_inr == 1000000


# --------------------------------------------------
# 6. Validation tests
# --------------------------------------------------

def test_financial_analysis_rejects_duplicate_list_items():

    invalid_response = MOCK_RESPONSE.copy()

    invalid_response["financial_risks"] = [
        "Sales uncertainty",
        "Sales uncertainty",
    ]

    with pytest.raises(ValueError):

        FinancialAnalysisOutput.model_validate(
            invalid_response
        )


def test_financial_analysis_rejects_non_positive_budget():

    with pytest.raises(ValueError):

        run_financial_analysis(
            "Healthy food delivery startup",
            "Mumbai",
            0,
        )


def test_financial_analysis_rejects_negative_budget():

    with pytest.raises(ValueError):

        run_financial_analysis(
            "Healthy food delivery startup",
            "Mumbai",
            -1000,
        )


def test_financial_analysis_rejects_empty_business_idea():

    with pytest.raises(ValueError):

        run_financial_analysis(
            "",
            "Mumbai",
            1000000,
        )


def test_financial_analysis_rejects_invalid_growth_rate():

    invalid_response = MOCK_RESPONSE.copy()

    invalid_response["monthly_growth_rate_percent"] = -100

    with pytest.raises(ValueError):

        FinancialAnalysisOutput.model_validate(
            invalid_response
        )


def test_financial_analysis_rejects_invalid_monthly_units():

    invalid_response = MOCK_RESPONSE.copy()

    invalid_response["monthly_units"] = 0

    with pytest.raises(ValueError):

        FinancialAnalysisOutput.model_validate(
            invalid_response
        )
