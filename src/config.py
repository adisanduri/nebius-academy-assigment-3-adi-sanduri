"""Central configuration — model names, paths, and tuning knobs."""

from pathlib import Path

# ── LLM ─────────────────────────────────────────────────────────────────────
MAX_ITERATIONS: int = 12

# Both roles use the same model; swap ROUTER_MODEL for a smaller one if available.
ROUTER_MODEL: str = "meta-llama/Llama-3.3-70B-Instruct"
REASONER_MODEL: str = "meta-llama/Llama-3.3-70B-Instruct"

NEBIUS_BASE_URL: str = "https://api.studio.nebius.ai/v1"

# ── Persistence ──────────────────────────────────────────────────────────────
MEMORY_DIR: Path = Path(".memory")
DB_PATH: Path = MEMORY_DIR / "agent.db"
PROFILES_DIR: Path = MEMORY_DIR / "profiles"

DEFAULT_SESSION: str = "cli-default"
