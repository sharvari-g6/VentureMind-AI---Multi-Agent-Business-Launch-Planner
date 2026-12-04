
import os

from dotenv import load_dotenv
from langchain_tavily import TavilySearch

load_dotenv()


def get_market_search_tool() -> TavilySearch:
    """
    Create and return the Tavily search tool.
    """

    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        raise ValueError(
            "TAVILY_API_KEY is missing. Add it to your .env file."
        )

    return TavilySearch(
        max_results=5,
        topic="general",
        search_depth="basic",
        include_answer=False,
        include_raw_content=False,
        include_usage=True
    )


def search_market_information(query: str) -> dict:
    """
    Search the web using Tavily and return structured results.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    search_tool = get_market_search_tool()

    try:
        response = search_tool.invoke({
            "query": query.strip()
        })

        return response

    except Exception as exc:
        raise RuntimeError(
            f"Tavily market search failed: {exc}"
        ) from exc
