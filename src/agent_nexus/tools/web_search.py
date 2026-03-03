"""Web search tool for research agent."""

from langchain_community.tools import DuckDuckGoSearchResults
from langchain_core.tools import tool

from agent_nexus.config import settings
from agent_nexus.utils.logger import setup_logger

logger = setup_logger("agent_nexus.tools.web_search")


def get_search_tool() -> DuckDuckGoSearchResults:
    """Get a web search tool. Uses DuckDuckGo (no API key needed)."""
    return DuckDuckGoSearchResults(
        name="web_search",
        description="Search the web for current information. Use this when you need up-to-date facts, news, or data.",
        max_results=5,
    )


@tool
def tavily_search(query: str) -> str:
    """Search the web using Tavily API for high-quality results.

    Args:
        query: The search query string.

    Returns:
        Search results as formatted text.
    """
    if not settings.tavily_api_key:
        return "Tavily API key not configured. Falling back to DuckDuckGo."

    try:
        from langchain_community.tools.tavily_search import TavilySearchResults

        search = TavilySearchResults(
            api_key=settings.tavily_api_key,
            max_results=5,
        )
        results = search.invoke(query)
        return str(results)
    except ImportError:
        return "tavily-python not installed. Use: pip install tavily-python"
