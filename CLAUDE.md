# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Live trading

This is a local assistant wired to a **live** Questrade account; there is no paper-trading or simulation mode. Do not run `agent.py`, the MCP server's tools, or `process_command(..., confirmed=True)` to "try out" a change without the user's go-ahead. Even read-only calls rotate the OAuth refresh token and rewrite `.env`. Verify changes with the mocked tests instead.

## Commands

Python 3.11+; run everything from the repository root (imports rely on it), using `.venv`.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v          # all tests (unittest; pytest is not installed)
python -m unittest tests.test_portfolio.PortfolioCalculationTests.test_keeps_currency_totals_separate   # single test
python agent.py                                  # interactive CLI; needs Ollama running and .env credentials
python -m tools.questrade_mcp_server             # standalone MCP server over stdio
python draw_graph.py                             # after changing graph nodes or edges: redraws graph_layout.png (needs pygraphviz)
```

There is no build step or lint configuration; the code is kept clean under `ruff check .` defaults (`ruff` is not in `requirements.txt`).

Tests fake Questrade and the model and use a temporary order database, so they are always safe to run. Anything that uses the real Ollama model competes with a running `agent.py` for the GPU.

## Architecture

```
agent.py (chat loop, yes/no prompt, process_command for Python callers)
  -> agents/single_agent.py (LangGraph graph, one Ollama model; prompts.py, schemas.py)
       -> agents/toolset.py, record_table.py, markdown_table.py (which tools the model gets, how results are shown)
            -> tools/questrade_mcp_client.py (sync adapter, in-process MCP client)
                 -> tools/questrade_mcp_server.py (thin MCP tool definitions)
                      -> tools/questrade_api.py (validated REST lookups) -> tools/questrade_auth.py (HTTP + OAuth)
                      -> tools/order_approvals.py, tools/questrade_order.py
domain/ (pure rules without I/O: accounts, order limits, portfolio metrics)
config.py (settings from .config), console.py (terminal output and debug)
tools/voice_to_text.py, text_to_speech.py (optional; audio packages are imported only when enabled)
```

The LLM (a small local model by default) only picks tools and words answers. Everything safety- or accuracy-critical is deterministic code. The agent layer reaches Questrade only through MCP.

### Settings and debug output

Every setting is in `.config` (TOML) and validated by `config.py`; read it through `config.settings`, not environment variables. To add one, add it to both files with the same default. Unknown names and bad values stop startup on purpose. `.env` holds only Questrade credentials, because token refresh rewrites it.

Report steps with `console.debug`, never `print`: the standalone MCP server uses stdout for its protocol. Never log tokens. `requests` exceptions from the token endpoint contain the refresh token in their URL.

### Avoid hard-coding agent behaviour

- The model gets every MCP tool annotated read-only, plus `preview_order`. To add a capability, add a `@read_tool` function to the server; nothing in `agents/` needs to change.
- Tool signatures and docstrings are the model's documentation. Put tool-specific guidance there and keep `agents/prompts.py` general. Do not match phrases in user text.
- Any tool with an `account_number` parameter is shown to the model with an optional free-text `account` instead. `domain/accounts.py` matches that against the live account list, or raises `AccountChoiceNeeded`, which ends the turn with a question and a numbered table.
- The turn's final answer goes through `_reply`, which also resets per-turn state (`tables`, `accounts`).
- Required arguments are checked before a call. Making dates and candle intervals required is what makes the agent ask instead of guess.

### Conversation state

State lives in an `InMemorySaver` checkpoint, so follow-ups must reuse the same graph and `thread_id`. `model_context` sends the current turn in full. Of earlier turns it keeps the last `history_turns`, including their tool calls, but replaces each tool result with `EXPIRED_RESULT`. Do not drop the calls: without them the model learns to answer from memory and invents balances. After `max_tool_calls` tool calls, the model is invoked without tools so it must answer.

`process_command` streams with `on_text`. `warm_up()` runs in a background thread at startup and must not contact Questrade.

`context_tokens` defaults to 8192 on purpose, although it is slow on small GPUs. Ollama silently drops input that exceeds the window, so tool results share a per-turn character budget. Every request, including `warm_up()`, must use the same context size, or Ollama reloads the model.

### Tables

`present_result` replaces lists of records with a `RecordTable`, which is generic and must not lose information. The number of rows decides who shows them:

- **More than `max_rows_written_by_model`:** the application prints the full table, and the model is told not to repeat it. Full tables travel in `ToolMessage.artifact`, which is never sent to the model, and end up in the `tables` field of the result. Results of `@lookup_tool` tools are shown only if no other kind of tool was called in the turn.
- **That many or fewer:** the model writes a Markdown table. The rule is in `prompts.py`, and `present_result` repeats it after the result because the small model otherwise ignores it. Recheck with the real model after rewording either.

`TableWriter` in `agents/markdown_table.py` aligns Markdown tables while the answer streams in `run_chat`; `response` and `on_text` keep the raw Markdown. Text the application writes itself (order confirmation, account choice) uses `markdown_table`. `spoken_text` must keep reading these tables, so voice users hear the order they confirm.

### Order flow

1. The model calls `preview_order`. The server checks the limits in `domain/orders.py` (values from `[orders]` in `.config`), account status, tradability, market session and, for buys, buying power. It does not check holdings for sells. It then issues a short-lived confirmation token and idempotency key.
2. The graph keeps these in `pending_order` and never shows them to the model.
3. Only an explicit yes in the chat loop invokes the graph with `confirmed=True`, which calls `execute_order`. Any new message cancels the pending preview first; `process_command` does this, not the graph, so do not invoke the graph directly.

Approvals, rate limits and duplicate blocks are in memory; idempotency status is in `.questrade_order_state.sqlite3`. A submission is recorded as `executing` before it is sent, and as `unknown` if it fails, because Questrade may have accepted it. Keep these properties: no automatic retry, and no path from the model to `execute_order`. The standalone server does expose `execute_order` to its MCP client, so never connect it to an agent as a way to test.

### Errors

MCP hides the text of any exception except `ToolError`. The `questrade_tool` decorator converts the expected types (`RequestException`, `LookupError`, `RuntimeError`, `ValueError`), so helpers should raise one of those with a message the user can act on.

### Auth

`questrade_api_request` is the single entry point for REST calls. It refreshes tokens on first use in each process and before expiry, and retries once on a 401. It also spaces requests from all threads to stay below Questrade's rate limit, and waits and retries on a 429, 502 to 504, or network failure for GET only, so an order is never resent. Refresh tokens work once and expire after about three days; the new values are written back to `.env` and `os.environ`.

HTTP 403 with error `1016` on an order means the grant lacks Questrade's partner-only trading permission; refreshing will not fix it.

## Testing conventions

- Use limits from `settings` or the module constants instead of fixed numbers, so editing `.config` does not break tests.
- `tests/fakes.py` has a scripted chat model and `FakeQuestrade`, which answers REST paths from a dictionary; `install(test)` patches it into `tools.questrade_api` and `tools.questrade_order`.
- Agent tests patch the MCP functions where they are imported: `agents.toolset`, `agents.single_agent`, and `agent`.
- MCP tests must replace `server.approvals` with one on a temporary database, and auth tests must patch `_ENV_FILE`, so real order records and credentials are never touched.
