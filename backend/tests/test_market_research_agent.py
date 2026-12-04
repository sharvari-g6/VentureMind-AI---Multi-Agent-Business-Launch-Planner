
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


MOCK_SEARCH_RESPONSE = {
    "query": "healthy food delivery Mumbai",
    "results": [
        {
            "title": "Healthy Food Market Overview",
            "url": "https://example.com/market-overview",
            "content": "Example market research snippet."
        },
        {
            "title": "Food Delivery Industry Trends",
            "url": "https://example.com/industry-trends",
            "content": "Example industry trend snippet."
        }
    ]
}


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

    monkeypatch.setattr(
        market_research,
        "search_market_information",
        lambda query: MOCK_SEARCH_RESPONSE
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

    assert result.research_status == "live_search_completed"
    assert len(result.research_sources) == 2
    assert "https://example.com/market-overview" in result.research_sources[0]


def test_market_research_search_query_contains_business_and_location(
    monkeypatch
):

    captured = {}

    def fake_search(query):
        captured["query"] = query
        return MOCK_SEARCH_RESPONSE

    monkeypatch.setattr(
        market_research,
        "search_market_information",
        fake_search
    )

    monkeypatch.setattr(
        market_research,
        "get_llm",
        lambda: FakeLLM()
    )

    run_market_research(
        business_idea="Healthy food delivery",
        location="Mumbai",
        budget=500000
    )

    assert "Healthy food delivery" in captured["query"]
    assert "Mumbai" in captured["query"]


def test_market_research_handles_search_failure(monkeypatch):

    monkeypatch.setattr(
        market_research,
        "get_llm",
        lambda: FakeLLM()
    )

    def failing_search(query):
        raise RuntimeError("Tavily unavailable")

    monkeypatch.setattr(
        market_research,
        "search_market_information",
        failing_search
    )

    result = run_market_research(
        business_idea="Healthy food delivery",
        location="Mumbai",
        budget=500000
    )

    assert isinstance(result, MarketResearchOutput)
    assert result.research_status == "search_unavailable"
    assert result.research_sources == []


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


def test_prepare_research_context_extracts_sources():

    context, sources = market_research._prepare_research_context(
        MOCK_SEARCH_RESPONSE
    )

    assert "Example market research snippet" in context
    assert len(sources) == 2
    assert all("https://" in source for source in sources)


def test_prepare_research_context_handles_empty_results():

    context, sources = market_research._prepare_research_context(
        {"results": []}
    )

    assert context == "No usable search results were returned."
    assert sources == []
