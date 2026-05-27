"""LangGraph ReAct agent for Bitext Customer Service dataset analysis.

Graph layout:
    START → router → agent ↔ tools (loop, max-iteration guarded)
                   → decline (out_of_scope)
                   → fallback (iteration limit reached)

Persistent memory: SqliteSaver checkpointer keyed by session/thread ID.
"""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from .config import MAX_ITERATIONS
from .llm import get_reasoner_llm
from .router import RouterDecision, classify_query
from .tools import ALL_TOOLS

# ── Prompts ──────────────────────────────────────────────────────────────────

_AGENT_SYSTEM = """\
You are a data analyst agent for the Bitext Customer Service dataset.

The dataset contains synthetic customer support conversations tagged with:
  - category: high-level topic (e.g. REFUND, ACCOUNT, SHIPPING, ORDER, FEEDBACK)
  - intent: specific action slug (e.g. get_refund, cancel_order, track_refund)

This query was classified as: {classification}
Router reasoning: {reasoning}

Guidelines:
- For structured queries: use tools to fetch exact data; do not guess.
- For unstructured queries: use summarize_subset for synthesis.
- Always cite the tool results you used.
- If the user references an earlier turn, use the message history to understand context.
- Multi-step: first discover valid slugs (list_intents / list_categories), then filter.

{profile_text}
"""

_DECLINE_MSG = (
    "I'm a Bitext Customer Service dataset analyst and can only answer questions "
    "about that dataset. Your question appears to be outside my scope — I won't answer "
    "from general knowledge.\n\n"
    "Feel free to ask about categories, intents, examples, counts, or distributions "
    "from the dataset!"
)

_FALLBACK_MSG = (
    "I wasn't able to produce a confident answer within the iteration limit. "
    "Could you try rephrasing or narrowing the question?"
)


# ── State ────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    classification: str   # set by router; read by agent
    reasoning: str        # router's one-sentence rationale
    iterations: int       # incremented after each tool-node execution
    profile_text: str     # formatted user profile; injected into system prompt


# ── Nodes ────────────────────────────────────────────────────────────────────

def router_node(state: AgentState) -> dict:
    """Classify the latest user message; resets the iteration counter."""
    last_human = next(
        (m for m in reversed(state["messages"]) if isinstance(m, HumanMessage)),
        None,
    )
    query: str = last_human.content if last_human else ""
    decision: RouterDecision = classify_query(query)
    return {
        "classification": decision.classification,
        "reasoning": decision.reasoning,
        "iterations": 0,
    }


def agent_node(state: AgentState) -> dict:
    """Run the reasoner LLM with tools bound; returns the new AI message."""
    system_prompt = _AGENT_SYSTEM.format(
        classification=state.get("classification", "structured"),
        reasoning=state.get("reasoning", ""),
        profile_text=state.get("profile_text", ""),
    )
    llm = get_reasoner_llm().bind_tools(ALL_TOOLS)
    messages = [SystemMessage(content=system_prompt)] + list(state["messages"])
    response = llm.invoke(messages)
    return {"messages": [response]}


def decline_node(state: AgentState) -> dict:
    """Return a polite refusal for out-of-scope queries."""
    return {"messages": [AIMessage(content=_DECLINE_MSG)]}


def fallback_node(state: AgentState) -> dict:
    """Return a graceful message when the max iteration limit is reached."""
    return {"messages": [AIMessage(content=_FALLBACK_MSG)]}


def increment_node(state: AgentState) -> dict:
    """Increment the tool-call iteration counter."""
    return {"iterations": state["iterations"] + 1}


# ── Edges ────────────────────────────────────────────────────────────────────

def _route_after_router(state: AgentState) -> Literal["agent", "decline"]:
    return "decline" if state["classification"] == "out_of_scope" else "agent"


def _route_after_agent(state: AgentState) -> Literal["tools", "__end__"]:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "__end__"


def _route_after_increment(state: AgentState) -> Literal["agent", "fallback"]:
    return "fallback" if state["iterations"] >= MAX_ITERATIONS else "agent"


# ── Graph factory ─────────────────────────────────────────────────────────────

def build_graph(checkpointer: SqliteSaver):
    """Construct and compile the LangGraph ReAct agent graph.

    Args:
        checkpointer: A SqliteSaver instance for persistent conversation memory.

    Returns:
        A compiled LangGraph graph ready for streaming.
    """
    g = StateGraph(AgentState)

    g.add_node("router", router_node)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(ALL_TOOLS))
    g.add_node("decline", decline_node)
    g.add_node("fallback", fallback_node)
    g.add_node("increment", increment_node)

    g.add_edge(START, "router")
    g.add_conditional_edges(
        "router",
        _route_after_router,
        {"agent": "agent", "decline": "decline"},
    )
    g.add_conditional_edges(
        "agent",
        _route_after_agent,
        {"tools": "tools", "__end__": END},
    )
    g.add_edge("tools", "increment")
    g.add_conditional_edges(
        "increment",
        _route_after_increment,
        {"agent": "agent", "fallback": "fallback"},
    )
    g.add_edge("decline", END)
    g.add_edge("fallback", END)

    return g.compile(checkpointer=checkpointer)
