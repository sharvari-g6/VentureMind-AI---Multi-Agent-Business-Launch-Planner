
from backend.agents import market_research as market_module
from backend.agents import cost_estimator as cost_module
from backend.agents import financial_analyst as finance_module


# --------------------------------------------------
# Shared test helpers
# --------------------------------------------------

class FakeChain:
    """Returns a controlled response instead of calling Groq."""

    def __init__(self, response):
        self.response = response

    def invoke(self, inputs):
        return self.response


class FakePrompt:
    """Replaces the prompt chain while preserving agent logic."""

    def __init__(self, response):
        self.response = response

    def __or__(self, structured_llm):
        return FakeChain(self.response)


class FakeLLM:
    def with_structured_output(self, schema, **kwargs):
        return object()


def configure_fake_llm(monkeypatch, module, response):
    monkeypatch.setattr(
        module,
        "get_llm",
        lambda: FakeLLM()
    )

    monkeypatch.setattr(
        module,
        "prompt",
        FakePrompt(response)
    )


# --------------------------------------------------
# 1. Market Research + Tavily integration
# --------------------------------------------------

def test_market_research_integrates_with_search(monkeypatch):

    search_results = {
        "results": [
            {
                "title": "Food Delivery Market Report",
                "url": "https://example.com/food-market",
                "content": "The food delivery industry is growing."
            },
            {
                "title": "Restaurant Industry Trends",
                "url": "https://example.com/restaurant-trends",
                "content": "Digital ordering is increasingly popular."
            }
        ]
    }

    captured_queries = []

    def fake_search(query):
        captured_queries.append(query)
        return search_results

    monkeypatch.setattr(
        market_module,
        "search_market_information",
        fake_search
    )

    llm_response = market_module.MarketResearchOutput(
        market_overview="A competitive local food delivery market.",
        market_demand="Demand may exist among working professionals.",
        industry_trends=[
            "Growth of digital ordering",
            "Increasing demand for convenience"
        ],
        competitors=[
            "Established food delivery platforms",
            "Local restaurants offering delivery"
        ],
        opportunities=[
            "Focus on underserved neighbourhoods",
            "Offer specialised meal subscriptions"
        ],
        risks=[
            "Strong existing competition",
            "High delivery operating costs"
        ],
        assumptions=[
            "Customers will adopt the proposed service",
            "Local restaurants will participate"
        ],
        recommendation="Start with a focused pilot launch."
    )

    configure_fake_llm(
        monkeypatch,
        market_module,
        llm_response
    )

    result = market_module.run_market_research(
        business_idea="Food delivery startup",
        location="Mumbai",
        budget=500000
    )

    assert len(captured_queries) == 1
    assert "Food delivery startup" in captured_queries[0]
    assert "Mumbai" in captured_queries[0]

    assert result.research_status == "live_search_completed"

    assert len(result.research_sources) == 2

    assert (
        "Food Delivery Market Report — "
        "https://example.com/food-market"
        in result.research_sources
    )

    assert (
        "Restaurant Industry Trends — "
        "https://example.com/restaurant-trends"
        in result.research_sources
    )


# --------------------------------------------------
# 2. Cost Estimator + Calculator integration
# --------------------------------------------------

def test_cost_estimator_uses_calculator_for_budget_feasibility(
    monkeypatch
):

    llm_response = cost_module.CostEstimatorOutput(
        cost_categories=[
            "Equipment",
            "Technology setup",
            "Initial inventory"
        ],
        one_time_costs=[
            "Equipment purchase",
            "Website development"
        ],
        recurring_costs=[
            "Monthly rent",
            "Staff salaries"
        ],
        estimated_initial_investment="₹80,000 to ₹1,20,000",
        estimated_initial_investment_min_inr=80000,
        estimated_initial_investment_max_inr=120000,
        estimated_monthly_operating_cost="₹30,000 to ₹40,000",
        contingency_reserve="Maintain a contingency reserve.",
        budget_feasibility="LLM-generated assessment",
        cost_reduction_strategies=[
            "Start with rented equipment",
            "Use a smaller launch location"
        ],
        assumptions=[
            "Equipment prices require verification",
            "Rental costs may vary by location"
        ],
        recommendation="Begin with a smaller pilot."
    )

    configure_fake_llm(
        monkeypatch,
        cost_module,
        llm_response
    )

    result = cost_module.run_cost_estimation(
        business_idea="Food delivery startup",
        location="Mumbai",
        budget=100000
    )

    assert result.estimated_initial_investment_min_inr == 80000
    assert result.estimated_initial_investment_max_inr == 120000

    # The lower estimate fits, but the upper estimate does not.
    assert "lower end" in result.budget_feasibility
    assert "₹20,000.00" in result.budget_feasibility

    # Confirms the LLM's feasibility text was replaced.
    assert result.budget_feasibility != "LLM-generated assessment"


# --------------------------------------------------
# 3. Cost Estimator + Financial Analyst integration
# --------------------------------------------------

def test_financial_analyst_uses_cost_estimator_output(
    monkeypatch
):

    cost_estimation = {
        "estimated_initial_investment_min_inr": 80000,
        "estimated_initial_investment_max_inr": 120000
    }

    llm_response = finance_module.FinancialAnalysisOutput(
        revenue_assumptions=[
            "100 monthly orders are expected",
            "Average selling price is ₹500"
        ],
        average_selling_price_inr=500,
        monthly_units=100,
        variable_cost_per_unit_inr=200,
        fixed_monthly_cost_inr=10000,
        monthly_growth_rate_percent=10,
        projection_months=2,

        estimated_monthly_revenue="LLM estimate",
        estimated_monthly_profit_or_loss="LLM estimate",
        break_even_analysis="LLM estimate",
        roi_estimate="LLM estimate",
        financial_viability="LLM estimate",

        gross_profit_margin_percent=0,
        net_profit_margin_percent=0,
        initial_investment_used_inr=0,
        monthly_revenue_projection=[],
        cash_flow_analysis="",

        financial_risks=[
            "Customer demand may be lower than expected",
            "Operating costs may increase"
        ],
        sensitivity_analysis=[
            "Revenue may decline",
            "Variable costs may increase"
        ],
        assumptions=[
            "Monthly sales assumptions require validation",
            "Pricing assumptions require validation"
        ],
        recommendation="Validate demand before expansion."
    )

    configure_fake_llm(
        monkeypatch,
        finance_module,
        llm_response
    )

    result = finance_module.run_financial_analysis(
        business_idea="Food delivery startup",
        location="Mumbai",
        budget=150000,
        cost_estimation=cost_estimation
    )

    # Midpoint of ₹80,000 and ₹1,20,000.
    assert result.initial_investment_used_inr == 100000

    # Revenue = ₹500 × 100 units.
    assert "₹50,000.00" in result.estimated_monthly_revenue

    # Profit = ₹50,000 - ₹20,000 variable - ₹10,000 fixed.
    assert "₹20,000.00" in result.estimated_monthly_profit_or_loss

    assert result.gross_profit_margin_percent == 60
    assert result.net_profit_margin_percent == 40

    # Monthly ROI = ₹20,000 / ₹1,00,000 × 100.
    assert "20.00%" in result.roi_estimate

    # Month 1 projection applies 10% growth.
    assert result.monthly_revenue_projection[0]["projected_revenue"] == 55000

    assert len(result.monthly_revenue_projection) == 2
    assert "₹50,000.00" in result.cash_flow_analysis

    # Python calculations must replace the LLM placeholders.
    assert result.estimated_monthly_revenue != "LLM estimate"
    assert result.estimated_monthly_profit_or_loss != "LLM estimate"
    assert result.break_even_analysis != "LLM estimate"
    assert result.financial_viability != "LLM estimate"
