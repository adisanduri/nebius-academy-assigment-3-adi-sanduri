"""Build Nebius-backed ChatOpenAI clients for the router and reasoner roles."""

from __future__ import annotations

import os

from langchain_openai import ChatOpenAI

from .config import NEBIUS_BASE_URL, REASONER_MODEL, ROUTER_MODEL


def get_router_llm() -> ChatOpenAI:
    """Return a small, fast LLM used only for 3-class intent classification."""
    return ChatOpenAI(
        model=ROUTER_MODEL,
        base_url=NEBIUS_BASE_URL,
        api_key=os.environ["NEBIUS_API_KEY"],
        temperature=0,
    )


def get_reasoner_llm() -> ChatOpenAI:
    """Return a large, capable LLM for tool-calling and summarisation tasks."""
    return ChatOpenAI(
        model=REASONER_MODEL,
        base_url=NEBIUS_BASE_URL,
        api_key=os.environ["NEBIUS_API_KEY"],
        temperature=0,
    )
