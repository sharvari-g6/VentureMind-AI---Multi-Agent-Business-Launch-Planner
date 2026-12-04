
from langchain_core.runnables import RunnableLambda

from backend.agents.marketing_strategist import (
    MarketingStrategyOutput,
    run_marketing_strategy,
)


MOCK_RESPONSE = {
    "marketing_objectives": [
        "Build awareness among initial target customers",
        "Acquire and validate the first paying customers"
    ],
    "brand_positioning": (
        "Position the business as a convenient and accessible "
        "healthy meal option for busy urban customers."
    ),
    "marketing_channels": [
        "Social media marketing",
        "Local partnerships and referral campaigns"
    ],
    "campaign_ideas": [
        "Offer introductory meal trials",
        "Partner with local fitness communities"
    ],
    "customer_acquisition_strategy": (
        "Use targeted local campaigns and introductory offers "
        "to attract potential customers."
    ),
    "customer_retention_strategy": (
        "Encourage repeat purchases through feedback, "
        "consistent quality and optional loyalty offers."
    ),
    "marketing_budget_allocation": [
        "Social media promotion: illustrative allocation",
        "Introductory offers: illustrative allocation"
    ],
    "performance_kpis": [
        "Customer acquisition cost",
        "Campaign conversion rate",
        "Repeat purchase rate"
    ],
    "campaign_timeline": [
        "Pre-launch: build awareness and gather interest",
        "Launch: introduce trial offers and measure response"
    ],
    "assumptions": [
        "Potential customers use digital channels",
        "Introductory offers may encourage trial purchases"
    ],
    "recommendation": (
        "Begin with a focused local pilot, measure acquisition "
        "and retention, then expand campaigns based on results."
    )
}


class FakeLLM:

    def with_structured_output(self, schema):
        assert schema == MarketingStrategyOutput

        return RunnableLambda(
            lambda prompt_value: schema.model_validate(MOCK_RESPONSE)
        )


def test_marketing_agent_returns_structured_output(monkeypatch):

    monkeypatch.setattr(
        "backend.agents.marketing_strategist.get_llm",
        lambda: FakeLLM()
    )

    result = run_marketing_strategy(
        "Healthy food delivery startup",
        "Mumbai",
        1000000
    )

    assert isinstance(result, MarketingStrategyOutput)


def test_marketing_agent_contains_required_fields(monkeypatch):

    monkeypatch.setattr(
        "backend.agents.marketing_strategist.get_llm",
        lambda: FakeLLM()
    )

    result = run_marketing_strategy(
        "Healthy food delivery startup",
        "Mumbai",
        1000000
    )

    assert result.marketing_objectives
    assert result.brand_positioning
    assert result.marketing_channels
    assert result.campaign_ideas
    assert result.customer_acquisition_strategy
    assert result.customer_retention_strategy
    assert result.marketing_budget_allocation
    assert result.performance_kpis
    assert result.campaign_timeline
    assert result.assumptions
    assert result.recommendation


def test_marketing_agent_lists_have_valid_lengths(monkeypatch):

    monkeypatch.setattr(
        "backend.agents.marketing_strategist.get_llm",
        lambda: FakeLLM()
    )

    result = run_marketing_strategy(
        "Healthy food delivery startup",
        "Mumbai",
        1000000
    )

    assert 2 <= len(result.marketing_objectives) <= 5
    assert 2 <= len(result.marketing_channels) <= 5
    assert 2 <= len(result.campaign_ideas) <= 5
    assert 2 <= len(result.marketing_budget_allocation) <= 5
    assert 3 <= len(result.performance_kpis) <= 6
    assert 2 <= len(result.campaign_timeline) <= 5
    assert 2 <= len(result.assumptions) <= 5


def test_marketing_agent_lists_are_distinct(monkeypatch):

    monkeypatch.setattr(
        "backend.agents.marketing_strategist.get_llm",
        lambda: FakeLLM()
    )

    result = run_marketing_strategy(
        "Healthy food delivery startup",
        "Mumbai",
        1000000
    )

    for items in [
        result.marketing_objectives,
        result.marketing_channels,
        result.campaign_ideas,
        result.marketing_budget_allocation,
        result.performance_kpis,
        result.campaign_timeline,
        result.assumptions,
    ]:
        normalized = [item.strip().casefold() for item in items]
        assert len(normalized) == len(set(normalized))
