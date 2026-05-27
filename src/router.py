"""Router node: classifies user queries as structured, unstructured, or out_of_scope."""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .llm import get_router_llm

_ROUTER_SYSTEM = """You are a query classifier for a Bitext Customer Service dataset analyst.

The dataset contains synthetic customer support conversations tagged with:
- category: high-level topic (e.g. REFUND, ACCOUNT, SHIPPING, ORDER, FEEDBACK)
- intent: specific action slug (e.g. get_refund, cancel_order, track_refund)

Classify the incoming query into exactly one class:

structured   – asks for specific, data-driven facts: counts, lists, examples, distributions.
               e.g. "How many refund requests?", "What categories exist?", "Show 5 SHIPPING examples"

unstructured – asks for open-ended synthesis or summarisation over the data.
               e.g. "Summarize the FEEDBACK category", "How do reps respond to cancellations?"

out_of_scope – unrelated to the Bitext dataset (general knowledge, opinion, creative tasks).
               e.g. "Who won the Champions League?", "Write me a poem", "What's the best CRM?"

Return ONLY the classification and one sentence of reasoning. Be conservative: if the query
is ambiguous but could relate to the dataset, prefer structured or unstructured over out_of_scope.
"""


class RouterDecision(BaseModel):
    """Structured output schema for the router LLM call."""

    classification: Literal["structured", "unstructured", "out_of_scope"] = Field(
        ..., description="Query classification"
    )
    reasoning: str = Field(..., description="One sentence explaining the classification")


def classify_query(query: str) -> RouterDecision:
    """Classify a user query using the small router LLM with structured output.

    Args:
        query: The raw user message to classify.

    Returns:
        A RouterDecision containing the classification and reasoning.
    """
    llm = get_router_llm().with_structured_output(RouterDecision)
    messages = [
        SystemMessage(content=_ROUTER_SYSTEM),
        HumanMessage(content=query),
    ]
    return llm.invoke(messages)
