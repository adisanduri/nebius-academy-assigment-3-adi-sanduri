"""FastMCP server — exposes all 8 Bitext dataset tools over the MCP protocol.

Start with:
    python mcp_server.py

Configure your MCP client (Claude Desktop, Cursor, etc.) with:
    {
      "mcpServers": {
        "bitext-agent": {
          "command": "python",
          "args": ["/absolute/path/to/task3/mcp_server.py"]
        }
      }
    }
"""

from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

from fastmcp import FastMCP

from src.tools import (
    count_rows,
    get_category_distribution,
    get_examples,
    get_intent_distribution,
    list_categories,
    list_intents,
    search_examples,
    summarize_subset,
)

mcp = FastMCP("bitext-agent")


@mcp.tool()
def mcp_list_categories() -> list[str]:
    """List all distinct category labels in the Bitext Customer Service dataset."""
    return list_categories.invoke({})


@mcp.tool()
def mcp_list_intents(category: str | None = None) -> list[str]:
    """List distinct intent slugs, optionally filtered to one category."""
    return list_intents.invoke({"category": category})


@mcp.tool()
def mcp_count_rows(category: str | None = None, intent: str | None = None) -> int:
    """Count dataset rows matching the given category and/or intent filters."""
    return count_rows.invoke({"category": category, "intent": intent})


@mcp.tool()
def mcp_get_examples(
    category: str | None = None,
    intent: str | None = None,
    n: int = 5,
) -> list[dict]:
    """Return sample rows (instruction + response pairs) from the dataset."""
    return get_examples.invoke({"category": category, "intent": intent, "n": n})


@mcp.tool()
def mcp_get_category_distribution() -> dict[str, int]:
    """Return the count of rows per category across the entire dataset."""
    return get_category_distribution.invoke({})


@mcp.tool()
def mcp_get_intent_distribution(category: str | None = None) -> dict[str, int]:
    """Return the count of rows per intent, optionally within one category."""
    return get_intent_distribution.invoke({"category": category})


@mcp.tool()
def mcp_search_examples(query: str, n: int = 5) -> list[dict]:
    """Search for customer instruction examples containing a keyword or phrase."""
    return search_examples.invoke({"query": query, "n": n})


@mcp.tool()
def mcp_summarize_subset(
    category: str | None = None,
    intent: str | None = None,
    focus: str = "both",
    sample_size: int = 40,
) -> str:
    """Summarise a subset of the dataset using an LLM (4-6 bullet summary)."""
    return summarize_subset.invoke({
        "category": category,
        "intent": intent,
        "focus": focus,
        "sample_size": sample_size,
    })


if __name__ == "__main__":
    mcp.run()
