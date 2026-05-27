# Bitext Customer Service Data Analyst Agent - Adi Sanduri

A LangGraph ReAct agent that answers questions about the [Bitext Customer Service dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset). Supports structured queries (counts, examples, distributions), open-ended synthesis, and gracefully declines out-of-scope questions. Tools are also exposed via a FastMCP server.

---

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure your API key
# Open .env and set NEBIUS_API_KEY=<your key>
```

The dataset (~50 MB) downloads automatically on first run and is cached locally by HuggingFace datasets.

---

## Running the CLI

```bash
python main.py                         # default session
python main.py --session alice         # named session (restores history on restart)
```

**In-session commands:**

- `/new` — start a fresh session (generates a random ID)
- `/exit` — quit

The CLI prints the router classification, every tool call + observation, and the final answer.

### Example queries

```
What categories exist in the dataset?
How many refund requests did we get?
Show me 5 examples of the SHIPPING category.
Summarize how agents respond to complaint intents.
Show me examples of people wanting their money back.
What is the distribution of intents in the ACCOUNT category?
What's the best CRM software for handling complaints?   ← politely declined (out-of-scope)
Who is the president of France?                          ← politely declined (out-of-scope)
```

**Follow-up / memory example (same session):**

```
You: Show me 3 examples from the REFUND category.
Agent: [shows 3 examples]
You: Show me 3 more.
Agent: [shows 3 different examples, using conversation history]
```

---

## MCP Server (Task 3)

Start the server (stdio transport):

```bash
python mcp_server.py
```

### Connecting a client

Add the following to your MCP client config (Claude Desktop, Cursor, etc.):

```json
{
  "mcpServers": {
    "bitext-agent": {
      "command": "python",
      "args": ["/absolute/path/to/task3/mcp_server.py"]
    }
  }
}
```

Replace `/absolute/path/to/task3` with the actual path on your machine.

### Calling a tool directly (example)

Once connected, you can ask the MCP client to call `mcp_count_rows` with `{"intent": "get_refund"}` and receive the row count.

**Available MCP tools:**


| Tool                            | Description                                      |
| ------------------------------- | ------------------------------------------------ |
| `mcp_list_categories`           | All distinct category labels                     |
| `mcp_list_intents`              | Distinct intent slugs (optional category filter) |
| `mcp_count_rows`                | Row count with optional category/intent filters  |
| `mcp_get_examples`              | Sample rows (instruction + response)             |
| `mcp_get_category_distribution` | Row count per category                           |
| `mcp_get_intent_distribution`   | Row count per intent                             |
| `mcp_search_examples`           | Keyword search over instruction text             |
| `mcp_summarize_subset`          | LLM-powered 4-6 bullet summary                   |


---

## Architecture

```
User query
    │
    ▼
Router node  ─── meta-llama/Meta-Llama-3.1-8B-Instruct (structured output)
    │
    ├── out_of_scope ──► Decline node ──► polite refusal
    │
    └── structured / unstructured
            │
            ▼
        Agent node  ─── meta-llama/Llama-3.3-70B-Instruct + 8 tools
            │
            ├── tool_calls ──► Tool node ──► Increment iterations
            │                                   │
            │                      iter < 12 ───┘ (back to Agent)
            │                      iter ≥ 12 ──► Fallback node
            │
            └── final answer ──► User
```

**Persistent memory:**

- **Conversation history (Task 2a):** SQLite via LangGraph `SqliteSaver` stored at `.memory/agent.db`. The `--session` flag maps to the LangGraph `thread_id`, so the same session ID restores the full conversation after a restart.
- **User profile (Task 2b):** Per-session JSON stored at `.memory/profiles/<session_id>.json`. After each turn, the reasoner LLM extracts distilled facts (name, frequent topics, dataset interests, preferences) and merges them into the profile. The profile is injected into the agent's system prompt on every turn so the agent can personalise responses and answer "What do you remember about me?".

---

## Model Choices


| Role                 | Model                                   | Justification                                                                                                                                                                                                                              |
| -------------------- | --------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Router**           | `meta-llama/Llama-3.3-70B-Instruct` | Handles 3-class intent classification with structured output. A smaller model would be preferable for latency/cost, but Llama-3.3-70B is used for both roles since it is the available Nebius model. |
| **Reasoner / Agent** | `meta-llama/Llama-3.3-70B-Instruct` | Strong tool-calling capability, reliable multi-step reasoning for chained tool calls, and good summarisation quality for unstructured queries. |


Both models are accessed via the Nebius Token Factory at `https://api.studio.nebius.ai/v1`.

---

## Tool Catalogue


| Tool                        | When to use                                         |
| --------------------------- | --------------------------------------------------- |
| `list_categories`           | Discover all category labels (REFUND, ACCOUNT, …)   |
| `list_intents`              | Discover intent slugs, optionally within a category |
| `count_rows`                | Answer "how many X?" questions                      |
| `get_examples`              | Show sample instruction+response pairs              |
| `get_category_distribution` | Overview of row counts per category                 |
| `get_intent_distribution`   | Breakdown of intents within a category              |
| `search_examples`           | Natural-language keyword search over instructions   |
| `summarize_subset`          | LLM-powered open-ended synthesis of a data subset   |


Multi-step example: "How many refund requests?" →

1. `list_intents(category="REFUND")` → discovers `get_refund`
2. `count_rows(intent="get_refund")` → returns exact count

---

## Known Limitations

- Conversation history grows unboundedly; very long sessions may hit LLM context limits.
- `search_examples` uses substring matching — fuzzy search is not supported.
- Profile updates require an LLM call after each turn (adds ~1–2 s latency).
- Dataset is loaded into memory; large filtered samples may be slow on first load.

