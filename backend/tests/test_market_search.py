
import pytest

from unittest.mock import MagicMock, patch

from backend.tools.market_search import (
    get_market_search_tool,
    search_market_information
)


def test_market_search_requires_api_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    with pytest.raises(ValueError, match="TAVILY_API_KEY"):
        get_market_search_tool()


def test_market_search_rejects_empty_query():
    with pytest.raises(ValueError, match="cannot be empty"):
        search_market_information("")


def test_market_search_rejects_whitespace_query():
    with pytest.raises(ValueError, match="cannot be empty"):
        search_market_information("   ")


@patch("backend.tools.market_search.TavilySearch")
def test_market_search_returns_results(mock_tavily, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-api-key")

    mock_tool = MagicMock()

    expected_response = {
        "query": "healthy food delivery Mumbai competitors",
        "results": [
            {
                "title": "Example Competitor",
                "url": "https://example.com",
                "content": "Example search result",
                "score": 0.95
            }
        ]
    }

    mock_tool.invoke.return_value = expected_response
    mock_tavily.return_value = mock_tool

    result = search_market_information(
        "healthy food delivery Mumbai competitors"
    )

    assert result == expected_response

    mock_tool.invoke.assert_called_once_with({
        "query": "healthy food delivery Mumbai competitors"
    })


@patch("backend.tools.market_search.TavilySearch")
def test_market_search_uses_basic_depth(mock_tavily, monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-api-key")

    get_market_search_tool()

    mock_tavily.assert_called_once_with(
        max_results=5,
        topic="general",
        search_depth="basic",
        include_answer=False,
        include_raw_content=False,
        include_usage=True
    )
