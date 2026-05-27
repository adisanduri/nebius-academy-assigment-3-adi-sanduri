"""Tools for the Bitext Customer Service data analyst agent.

Each tool description is written for the LLM — it explains WHEN to use the tool,
not just what it does. Clear descriptions are as important as correct logic.
"""

from __future__ import annotations

from typing import Literal

from langchain_core.tools import tool

from .data import get_df
from .llm import get_reasoner_llm


@tool
def list_categories() -> list[str]:
    """List all distinct category labels in the dataset.

    Use this when the user asks what categories exist, or when you need to discover
    valid category names before filtering. No parameters required.

    Returns a sorted list of uppercase category name strings, e.g. ['ACCOUNT', 'REFUND', ...].
    """
    df = get_df()
    return sorted(df["category"].unique().tolist())


@tool
def list_intents(category: str | None = None) -> list[str]:
    """List distinct intent slugs, optionally filtered to one category.

    Use this when you need to discover the exact intent slug (snake_case) before
    counting rows or fetching examples — e.g. call list_intents(category='REFUND')
    to find 'get_refund' before calling count_rows(intent='get_refund').
    Pass category=None to list every intent across all categories.

    Returns a sorted list of intent slug strings, e.g. ['cancel_order', 'get_refund', ...].
    """
    df = get_df()
    if category:
        df = df[df["category"].str.upper() == category.upper()]
    return sorted(df["intent"].unique().tolist())


@tool
def count_rows(category: str | None = None, intent: str | None = None) -> int:
    """Count dataset rows matching the given filters.

    Use this when the user asks 'how many X' questions.
    Typical multi-step chain: list_intents(category='REFUND') → count_rows(intent='get_refund').
    You can filter by category, intent, both, or neither (returns total row count).

    Returns the integer count of matching rows.
    """
    df = get_df()
    if category:
        df = df[df["category"].str.upper() == category.upper()]
    if intent:
        df = df[df["intent"].str.lower() == intent.lower()]
    return int(len(df))


@tool
def get_examples(
    category: str | None = None,
    intent: str | None = None,
    n: int = 5,
) -> list[dict]:
    """Return sample rows from the dataset (instruction + response pairs).

    Use this when the user asks to 'show', 'give', or 'display' examples.
    Filter by category and/or intent. Returns up to n rows from the top of the dataset.

    Returns a list of dicts with keys: instruction, response, category, intent.
    """
    df = get_df()
    if category:
        df = df[df["category"].str.upper() == category.upper()]
    if intent:
        df = df[df["intent"].str.lower() == intent.lower()]
    sample = df[["instruction", "response", "category", "intent"]].head(n)
    return sample.to_dict(orient="records")


@tool
def get_category_distribution() -> dict[str, int]:
    """Return the count of rows per category across the entire dataset.

    Use this when the user asks for a breakdown or overview by category —
    e.g. 'how is the data distributed?' or 'which category has the most rows?'.
    No parameters required.

    Returns a dict mapping category name → row count, sorted by count descending.
    """
    df = get_df()
    return df["category"].value_counts().to_dict()


@tool
def get_intent_distribution(category: str | None = None) -> dict[str, int]:
    """Return the count of rows per intent, optionally within one category.

    Use this when the user asks for the distribution of intents, e.g.
    'What is the distribution of intents in the ACCOUNT category?'
    Pass category=None to get intent counts across all categories.

    Returns a dict mapping intent slug → row count, sorted by count descending.
    """
    df = get_df()
    if category:
        df = df[df["category"].str.upper() == category.upper()]
    return df["intent"].value_counts().to_dict()


@tool
def search_examples(query: str, n: int = 5) -> list[dict]:
    """Search for customer instruction examples containing a keyword or phrase.

    Use this when the user describes what they want in natural language WITHOUT
    knowing the exact category or intent — e.g. 'show me examples of people wanting
    their money back' or 'find examples about lost packages'.

    Performs case-insensitive substring search over the instruction column.
    Returns up to n matching rows with keys: instruction, response, category, intent.
    """
    df = get_df()
    mask = df["instruction"].str.contains(query, case=False, na=False)
    sample = df[mask][["instruction", "response", "category", "intent"]].head(n)
    return sample.to_dict(orient="records")


@tool
def summarize_subset(
    category: str | None = None,
    intent: str | None = None,
    focus: Literal["instruction", "response", "both"] = "both",
    sample_size: int = 40,
) -> str:
    """Summarise a subset of the dataset using an LLM — use for open-ended questions.

    Use this for synthesis or analysis questions that can't be answered by simple counts
    or examples, e.g.:
      - 'Summarize the FEEDBACK category'
      - 'How do customer service reps typically respond to cancellation requests?'
      - 'Summarize how agents respond to complaint intents'

    focus='instruction' summarises customer queries; focus='response' summarises agent replies;
    focus='both' covers the full exchanges. Samples up to sample_size rows for the LLM.

    Returns a multi-bullet string summary (4-6 bullets).
    """
    df = get_df()
    if category:
        df = df[df["category"].str.upper() == category.upper()]
    if intent:
        df = df[df["intent"].str.lower() == intent.lower()]

    if df.empty:
        return "No data found for the given filters."

    sample = df.sample(min(sample_size, len(df)), random_state=42)

    if focus == "instruction":
        texts = "\n".join(f"- {r['instruction']}" for _, r in sample.iterrows())
        prompt = f"Summarise these customer service queries in 4-6 concise bullets:\n{texts}"
    elif focus == "response":
        texts = "\n".join(f"- {r['response']}" for _, r in sample.iterrows())
        prompt = f"Summarise how customer service agents respond in 4-6 concise bullets:\n{texts}"
    else:
        texts = "\n".join(
            f"Customer: {r['instruction']}\nAgent: {r['response']}"
            for _, r in sample.iterrows()
        )
        prompt = f"Summarise these customer service exchanges in 4-6 concise bullets:\n{texts}"

    llm = get_reasoner_llm()
    result = llm.invoke(prompt)
    return result.content


ALL_TOOLS = [
    list_categories,
    list_intents,
    count_rows,
    get_examples,
    get_category_distribution,
    get_intent_distribution,
    search_examples,
    summarize_subset,
]
