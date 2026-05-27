"""Per-session user profile: distilled facts persisted as JSON (Task 2b).

The profile is separate from the conversation history — it captures *what we know
about the user*, not a replay of messages. It is loaded each turn and injected
into the agent's system prompt so the agent can personalise responses.
"""

from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage

from .config import PROFILES_DIR
from .llm import get_reasoner_llm

_PROFILE_SYSTEM = """You maintain a concise user profile based on a conversation with a data analyst agent.

Extract distilled facts only — NOT a replay of messages. Update the profile with any new information
found in the conversation. The profile should capture:
- name: the user's name if mentioned (null if unknown)
- frequent_topics: topics or themes the user keeps returning to
- interests: specific dataset categories or intents they ask about
- preferences: stated preferences (e.g. "prefers examples over counts")
- notes: any other useful facts about the user

Return ONLY a valid JSON object with these exact keys. No markdown fences, no extra text.
Example: {"name": "Alice", "frequent_topics": ["refunds"], "interests": ["REFUND", "ORDER"], "preferences": [], "notes": ""}
"""

_EMPTY_PROFILE: dict = {
    "name": None,
    "frequent_topics": [],
    "interests": [],
    "preferences": [],
    "notes": "",
}


def _profile_path(session_id: str) -> Path:
    PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    return PROFILES_DIR / f"{session_id}.json"


def load_profile(session_id: str) -> dict:
    """Load the persisted user profile for a session, or return an empty profile."""
    path = _profile_path(session_id)
    if path.exists():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            pass
    return dict(_EMPTY_PROFILE)


def save_profile(session_id: str, profile: dict) -> None:
    """Persist the user profile for a session to disk."""
    _profile_path(session_id).write_text(json.dumps(profile, indent=2))


def update_profile(session_id: str, messages: list[BaseMessage]) -> dict:
    """Update the user profile by extracting distilled facts from recent messages.

    Calls the reasoner LLM to merge new information into the existing profile.
    The profile is saved and returned; falls back to the current profile on parse error.

    Args:
        session_id: Identifies the user / conversation thread.
        messages: Full message list from the graph state (uses last 20 messages).

    Returns:
        The updated (or unchanged on error) profile dict.
    """
    current = load_profile(session_id)

    # Summarise only human + final AI messages to keep the prompt compact
    relevant = [
        m for m in messages[-20:]
        if isinstance(m, (HumanMessage, AIMessage))
        and isinstance(m.content, str)
        and m.content.strip()
        and not getattr(m, "tool_calls", None)  # skip intermediate tool-call messages
    ]
    if not relevant:
        return current

    convo = "\n".join(
        f"{'User' if isinstance(m, HumanMessage) else 'Agent'}: {m.content}"
        for m in relevant
    )

    prompt = (
        f"Current profile:\n{json.dumps(current, indent=2)}\n\n"
        f"Recent conversation:\n{convo}\n\n"
        "Return the updated profile JSON."
    )

    llm = get_reasoner_llm()
    result = llm.invoke([
        SystemMessage(content=_PROFILE_SYSTEM),
        HumanMessage(content=prompt),
    ])

    try:
        raw = result.content.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
        updated = json.loads(raw)
        save_profile(session_id, updated)
        return updated
    except (json.JSONDecodeError, IndexError, KeyError):
        return current


def profile_to_text(profile: dict) -> str:
    """Format a profile dict as a human-readable block for the system prompt.

    Returns an empty string if the profile has no meaningful content.
    """
    if not any(
        profile.get(k) for k in ("name", "frequent_topics", "interests", "preferences", "notes")
    ):
        return ""

    lines = ["--- User profile ---"]
    if profile.get("name"):
        lines.append(f"Name: {profile['name']}")
    if profile.get("frequent_topics"):
        lines.append(f"Frequent topics: {', '.join(profile['frequent_topics'])}")
    if profile.get("interests"):
        lines.append(f"Dataset interests: {', '.join(profile['interests'])}")
    if profile.get("preferences"):
        lines.append(f"Preferences: {', '.join(profile['preferences'])}")
    if profile.get("notes"):
        lines.append(f"Notes: {profile['notes']}")
    lines.append("--------------------")
    return "\n".join(lines)
