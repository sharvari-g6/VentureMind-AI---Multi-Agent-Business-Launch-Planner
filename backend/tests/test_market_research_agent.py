
import pytest

from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from backend.agents import market_research
from backend.agents.market_research import (
    MarketResearchOutput,
    run_market_research
)



MOCK_RESPONSE = {
    "market_overview": "The food delivery industry has opportunities in urban markets.",

    "market_demand": "Urban customers may seek convenient and nutritious meal options.",

    "industry_trends": [
        "Increasing interest in healthier meal options",
        "Growth of online food ordering"
    ],

    "competitors": [
        "Swiggy",
        "Zomato"
    ],

    "opportunities": [
        "Subscription-based healthy meal plans",
        "Customized dietary meal options"
    ],

    "risks": [
        "High competition",
        "Food delivery and operational costs"
    ],

    "assumptions": [
        "Customers are willing to pay for healthy meals",
        "Sufficient local demand exists in the target area"
    ],

    "recommendation": "Validate local demand and test a small delivery model before scaling."
}



# Fake structured LLM for unit testing
class FakeLLM:
    def with_structured_output(self, schema):
        assert schema == MarketResearchOutput

        return RunnableLambda(
            lambda prompt_value: schema.model_validate(MOCK_RESPONSE)
        )


def test_market_research_agent_success(monkeypatch):

    monkeypatch.setattr(
        market_research,
        "get_llm",
        lambda: FakeLLM()
    )

    result = run_market_research(
        business_idea="Healthy food delivery startup",
        location="Mumbai",
        budget=1000000
    )

    assert isinstance(result, MarketResearchOutput)
    assert result.market_overview
    assert result.market_demand
    assert len(result.industry_trends) > 0
    assert len(result.competitors) > 0
    assert len(result.opportunities) > 0
    assert len(result.risks) > 0
    assert result.recommendation


def test_market_research_output_validation():

    with pytest.raises(ValidationError):

        MarketResearchOutput(
            market_overview="Test market"
        )


def test_market_research_lists_have_valid_lengths():

    result = MarketResearchOutput(**MOCK_RESPONSE)

    assert 2 <= len(result.industry_trends) <= 5
    assert 2 <= len(result.competitors) <= 5
    assert 2 <= len(result.opportunities) <= 5
    assert 2 <= len(result.risks) <= 5
    assert 2 <= len(result.assumptions) <= 5


def test_market_research_rejects_excessive_entries():

    invalid_response = MOCK_RESPONSE.copy()

    invalid_response["competitors"] = [
        f"Competitor {i}" for i in range(10)
    ]

    with pytest.raises(ValidationError):
        MarketResearchOutput(**invalid_response)
