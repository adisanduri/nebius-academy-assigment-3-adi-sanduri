"""Interactive CLI for the Bitext Customer Service data analyst agent.

Usage:
    python main.py                      # default session
    python main.py --session alice      # named session (restores history on restart)

Slash commands:
    /new    — start a fresh session with a generated ID
    /exit   — quit
"""

from __future__ import annotations

import argparse
import os
import sys
import uuid

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from rich.console import Console
from rich.panel import Panel

load_dotenv()

console = Console()


def _check_env() -> None:
    if not os.environ.get("NEBIUS_API_KEY"):
        console.print(
            "[bold red]Error:[/] NEBIUS_API_KEY is not set.\n"
            "Copy .env.example → .env and fill in your key.",
            highlight=False,
        )
        sys.exit(1)


def _print_welcome(session_id: str) -> None:
    console.print(Panel(
        f"[bold cyan]Bitext Customer Service Data Analyst[/]\n"
        f"Session: [yellow]{session_id}[/]\n\n"
        "[dim]Commands: /new (new session)  /exit (quit)[/]",
        border_style="cyan",
        padding=(0, 1),
    ))


def _handle_stream_event(event: dict) -> None:
    """Pretty-print a single stream update event."""
    for node_name, node_output in event.items():
        if node_name == "router":
            cls = node_output.get("classification", "")
            reason = node_output.get("reasoning", "")
            colour = {"structured": "blue", "unstructured": "magenta", "out_of_scope": "red"}.get(cls, "white")
            console.print(f"[dim]Router → [{colour}]{cls}[/] | {reason}[/]")

        elif node_name in ("agent", "decline", "fallback"):
            for msg in node_output.get("messages", []):
                if isinstance(msg, AIMessage):
                    if msg.tool_calls:
                        for tc in msg.tool_calls:
                            args_preview = str(tc["args"])
                            if len(args_preview) > 120:
                                args_preview = args_preview[:120] + "…"
                            console.print(f"  [blue]→ tool call:[/] [bold]{tc['name']}[/]({args_preview})")
                    elif msg.content:
                        console.print(Panel(
                            msg.content,
                            title="[bold green]Answer[/]",
                            border_style="green",
                            padding=(0, 1),
                        ))

        elif node_name == "tools":
            for msg in node_output.get("messages", []):
                if isinstance(msg, ToolMessage):
                    content = str(msg.content)
                    preview = content[:400] + "…" if len(content) > 400 else content
                    console.print(f"  [magenta]← observation:[/] {preview}")


def run_cli(session_id: str) -> None:
    from langgraph.checkpoint.sqlite import SqliteSaver

    from src.agent import build_graph
    from src.config import DB_PATH, MEMORY_DIR
    from src.profile import load_profile, profile_to_text, update_profile

    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    _print_welcome(session_id)

    console.print("[dim]Loading dataset on first query (cached after that)…[/]\n")

    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        graph = build_graph(checkpointer)
        config: dict = {"configurable": {"thread_id": session_id}}
        profile = load_profile(session_id)

        while True:
            try:
                user_input = console.input("[bold yellow]You:[/] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print("\n[dim]Goodbye![/]")
                break

            if not user_input:
                continue

            if user_input.lower() == "/exit":
                console.print("[dim]Goodbye![/]")
                break

            if user_input.lower() == "/new":
                session_id = str(uuid.uuid4())[:8]
                config = {"configurable": {"thread_id": session_id}}
                profile = load_profile(session_id)
                console.print(f"[cyan]New session:[/] [yellow]{session_id}[/]\n")
                continue

            profile_text = profile_to_text(profile)
            inputs = {
                "messages": [HumanMessage(content=user_input)],
                "profile_text": profile_text,
                "classification": "",
                "reasoning": "",
                "iterations": 0,
            }

            try:
                console.print()
                for event in graph.stream(inputs, config=config, stream_mode="updates"):
                    _handle_stream_event(event)
                console.print()

                # Update user profile with distilled facts from this turn
                state = graph.get_state(config)
                if state and state.values.get("messages"):
                    profile = update_profile(session_id, state.values["messages"])

            except Exception as exc:
                console.print(f"[bold red]Error:[/] {exc}")
                console.print_exception(show_locals=False)


def main() -> None:
    _check_env()

    parser = argparse.ArgumentParser(
        description="Bitext Customer Service Data Analyst Agent"
    )
    parser.add_argument(
        "--session",
        default=None,
        help="Session ID for persistent memory (default: cli-default)",
    )
    args = parser.parse_args()

    from src.config import DEFAULT_SESSION
    session_id = args.session or DEFAULT_SESSION
    run_cli(session_id)


if __name__ == "__main__":
    main()
