"""Tool implementations for the gemma-chat agent.

Two tools:
  web_search(query, max_results) — DuckDuckGo search, no API key needed
  fetch_url(url)                 — fetch a page and extract main text via trafilatura

Both return strings (formatted for LLM consumption). Errors are returned as
strings rather than raised, so the model can react to them.
"""

from __future__ import annotations

from ddgs import DDGS
import trafilatura

# Cap on returned page text so a single fetch can't blow out the context window.
MAX_PAGE_CHARS = 8000


def web_search(query: str, max_results: int = 5) -> str:
    """Search DuckDuckGo and return formatted top results."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
    except Exception as e:
        return f"Search failed: {e}"

    if not results:
        return "No results found."

    lines = []
    for i, r in enumerate(results, 1):
        title = r.get("title", "(no title)")
        url = r.get("href") or r.get("url") or ""
        snippet = r.get("body", "")
        lines.append(f"{i}. {title}\n   URL: {url}\n   {snippet}")
    return "\n\n".join(lines)


def fetch_url(url: str) -> str:
    """Fetch a URL and extract its main text content (boilerplate stripped)."""
    try:
        downloaded = trafilatura.fetch_url(url)
    except Exception as e:
        return f"Failed to fetch {url}: {e}"

    if not downloaded:
        return f"Failed to fetch {url} (no content)"

    text = trafilatura.extract(
        downloaded,
        include_comments=False,
        include_tables=True,
        favor_recall=True,
    )
    if not text:
        return f"No extractable content at {url}"

    if len(text) > MAX_PAGE_CHARS:
        omitted = len(text) - MAX_PAGE_CHARS
        text = text[:MAX_PAGE_CHARS] + f"\n\n[…truncated, {omitted} more chars…]"
    return text


# Maps tool name -> callable, used by the agent loop to dispatch tool_calls.
TOOL_FUNCS = {
    "web_search": web_search,
    "fetch_url": fetch_url,
}


# Ollama tool schemas (OpenAI-compatible JSON schema format).
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for current or factual information using "
                "DuckDuckGo. Returns the top results with title, URL, and a "
                "short snippet. Use this when you need facts you don't already "
                "know, current events, or to find authoritative sources to "
                "read with fetch_url."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query. Be specific and concise.",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "How many results to return (default 5).",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fetch_url",
            "description": (
                "Fetch a web page and return its main text content with "
                "boilerplate (nav, ads, footer) stripped. Use this after "
                "web_search to read the full content of a promising result, "
                "or whenever you need the actual contents of a known URL."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The full URL to fetch (include https://).",
                    },
                },
                "required": ["url"],
            },
        },
    },
]
