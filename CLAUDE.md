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
python -m questrade.mcp_server             # standalone MCP server over stdio
python -m docs.draw_graph                        # after changing graph nodes or edges: redraws docs/agent_graph.png (needs pygraphviz)
```

There is no build step or lint configuration; the code is kept clean under `ruff check .` defaults (`ruff` is not in `requirements.txt`).

Tests fake Questrade and the model and use a temporary order database, so they are always safe to run. Anything that uses the real Ollama model competes with a running `agent.py` for the GPU.

## Architecture

```
agent.py (chat loop, yes/no prompt, process_command for Python callers)
  -> assistant/graph.py (LangGraph graph, one Ollama model; prompts.py, state.py)
       -> assistant/tools.py (which tools the model gets, how results are shown)
            -> questrade/mcp_client.py (sync adapter, in-process MCP client)
                 -> questrade/mcp_server.py (thin MCP tool definitions)
                      -> questrade/api.py (validated REST lookups) -> questrade/auth.py (HTTP + OAuth)
                      -> questrade/order_approvals.py, place_order.py
  or, with [mcp] server = "questrade":
  -> opencode/launcher.py (settings, checks, sign-in, OpenCode's screen)
  -> opencode/chat.py (chat with voice on OpenCode's HTTP server)
domain/ (pure rules without I/O: accounts, order limits, portfolio metrics)
config.py (settings from .config)
display/ (console.py: terminal output and debug; record_table.py, markdown_table.py)
voice/ (speech_to_text.py, text_to_speech.py; optional, audio packages are imported only when enabled)
```

The LLM (a small local model by default) only picks tools and words answers. Everything safety- or accuracy-critical is deterministic code. The agent layer reaches Questrade only through MCP.

### Settings and debug output

Every setting is in `.config` (TOML) and validated by `config.py`; read it through `config.settings`, not environment variables. To add one, add it to both files with the same default. Unknown names and bad values stop startup on purpose. `.env` holds only Questrade credentials, because token refresh rewrites it.

Report steps with `console.debug`, never `print`: the standalone MCP server uses stdout for its protocol. Never log tokens. `requests` exceptions from the token endpoint contain the refresh token in their URL.

### Choice of MCP server

`[mcp] server` selects this project's agent and server (`local`) or Questrade's hosted server through OpenCode (`questrade`). Questrade's login rejects this application but accepts OpenCode, so do not add an own sign-in again. Everything below applies to `local` only, and `build_graph()` and `process_command()` always use it. For `questrade`, `agent.py` runs `prepare()`, then either OpenCode's own screen or, if voice input or output is on, `opencode_chat.run_chat` over OpenCode's HTTP server.

- `opencode.json` and the Ollama model `questrade-assistant` are generated from `.config` at every start. Change `opencode_config()`, not the file.
- OpenCode silently ignores an invalid settings file, which drops every restriction. Keep the checks in `prepare()` that the settings are active and only `ollama/` models are offered.
- Permissions deny by default, and the last matching rule wins. Never widen them to a tool that can change something, never request the `mcp:write` scope, and keep `ORDER_TOOL` on "ask". The policy `experimental.tool.auto` overrides an "allow": a tool that it denies always asks, so only `READ_TOOLS` are exempt from it. Its tool can also modify and cancel orders.
- Keep `READ_TOOLS` short and without wildcards: every description is sent with each request. If they do not fit, Ollama silently cuts the prompt and OpenCode summarises the chat before every step. After adding one, check the size with `opencode api GET /api/experimental/session/<id>/context/usage` and look for "truncating input prompt" in Ollama's log.
- The app's chat shows the real tool arguments for approval, never the model's wording. Only a clear yes sends "once". Never send a prompt or approval again after an error.
- OpenCode runs outside this repository, or it would load `CLAUDE.md` into the small context window, and without the `QUESTRADE_*` variables.
- The HTTP interface is experimental; `TESTED_VERSION` is what it was checked against.
- It reaches the live account too: do not start it with Questrade's server to try out a change.

### Avoid hard-coding agent behaviour

- The model gets every MCP tool annotated read-only, plus `preview_order`. To add a capability, add a `@read_tool` function to the server; nothing in `assistant/` needs to change.
- Tool signatures and docstrings are the model's documentation. Put tool-specific guidance there and keep `assistant/prompts.py` general. Do not match phrases in user text.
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

`TableWriter` in `display/markdown_table.py` aligns Markdown tables while the answer streams in `run_chat`; `response` and `on_text` keep the raw Markdown. Text the application writes itself (order confirmation, account choice) uses `markdown_table`. `spoken_text` must keep reading these tables, so voice users hear the order they confirm.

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
- `tests/fakes.py` has a scripted chat model and `FakeQuestrade`, which answers REST paths from a dictionary; `install(test)` patches it into `questrade.api` and `questrade.place_order`.
- OpenCode tests replace `subprocess`, the Ollama request, and the HTTP session; they never start OpenCode.
- Agent tests patch the MCP functions where they are imported: `assistant.tools`, `assistant.graph`, and `agent`.
- MCP tests must replace `server.approvals` with one on a temporary database, and auth tests must patch `_ENV_FILE`, so real order records and credentials are never touched.
