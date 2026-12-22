# Questrade Assistant

A local Python assistant for Questrade account and market information,
data-grounded analysis, confirmed equity orders, and ordinary conversation. A
single local Ollama agent chooses when to answer directly and when to call the
custom Questrade MCP server.

> [!CAUTION]
> This application is connected to live trading, not paper trading. A confirmed
> order may execute immediately and lose money. By default, the MCP server
> caps orders at 500 shares and an estimated value of CAD/USD 5,000. It also checks
> buying power for buys, limits preview rates, and prevents duplicate submissions. Market prices can
> move after preview, so actual market-order fills can exceed the value cap.
> These controls are not a substitute for reviewing the side, ticker, account,
> order type, and price. There is no simulation mode.
>
> Questrade restricts order placement through its API to partner developers.
> A regular personal API authorization can allow account and market-data
> requests without granting order-placement permission. Do not assume that a
> valid access token can place trades.
>
> If a request times out or errors after submission, do not blindly submit it a
> second time. Check your Questrade account for the order first; the API may
> have accepted an order even if the client did not receive its response.

## What the application does

1. Reads a question or command from the keyboard (the default) or, optionally,
   the microphone.
2. Resolves an account only when a Questrade account request needs one. It
   selects a sole active account automatically, or shows a numbered table to
   choose from when several match.
3. Uses one conversational agent for ordinary chat and Questrade requests. It
   calls only the MCP tools needed for the user's request and analyzes
   retrieved information when explicitly asked. For activities, executions,
   and candles, it asks for missing required date or interval parameters.
4. Previews equity orders through MCP and submits them only after the user
   reviews the proposal and explicitly answers `yes`.
5. Uses Questrade's symbol search to resolve tickers and company names.
6. Displays the returned order ID after a successful live submission.

An order ID means Questrade accepted the order request; it does **not** mean
that the order has filled.

## Requirements

| Requirement | Purpose |
| --- | --- |
| Python 3.11 or newer | Required by the MCP SDK used by the custom server |
| Ollama | Runs the language model locally |
| Questrade account and API authorization | Authorizes account and symbol requests; live orders additionally require Questrade partner-developer access |
| Microphone and speakers/headphones | Optional voice input and spoken responses |

The default Ollama model is
`qwen3:4b-instruct-2507-q4_K_M`. Downloading a model requires disk space and
network access. Faster Whisper may also download its selected speech model the
first time speech input is initialized.

## How it works

One agent handles general conversation directly and uses MCP tools for Questrade
operations. The language model chooses tools and words the answers. Account
lookup, tool permissions, order limits, and order confirmation are ordinary code.

- **Tools:** the model may call every MCP tool that the server marks as read-only,
  plus `preview_order`. `execute_order` is never available to it.
- **Accounts:** name an account by its type ("my TFSA", "tax-free savings account")
  or number. This is matched against the accounts Questrade returns, so any account
  type works. If several match, the assistant shows a numbered table and continues
  your request after you choose. The account you used last stays selected until you
  name another one or close the app.
- **Dates:** the model is told today's date, so requests such as "the last 7 days"
  work. Dates without a UTC offset are local time, and an end date includes that
  whole day. Activities, executions, and candles need a date range, and candles also
  need an interval; the assistant asks when they are missing.
- **Scope:** retrieving data does not trigger unsolicited analysis. P&L, allocation,
  concentration, and net profit are calculated by MCP tools, not by the model.
- **Memory:** the assistant remembers recent questions and answers (six turns by
  default) until it is closed. It does not keep earlier Questrade results, so it
  fetches them again when needed.
- **Tool-call limit:** at eight tool calls per request by default, the assistant
  answers with what it has found so far.

### Tables

The model reads lists of records as compact tables, which use much less of its
context window than the original JSON. Lists of more than three rows (by default)
are printed by the application as a complete table below the answer. For a specific
question about such a list, the model adds a small table of the matching items. If
the complete table is wider than the terminal, values that are the same in every row
are written once above it, and the remaining columns continue in further blocks.

The model is instructed to write shorter lists, and several facts about one item, as
tables too, with the columns that answer the question. The chat aligns these tables
for the terminal and wraps long text inside its column. Order confirmations and the
choice of accounts are tables built by the application. Questions, conversation, and
some single facts stay as text. Voice output reads these short tables row by row,
but not the complete tables of long lists.

If a table does not fit in the context window, the model sees only the first rows
and is told so. The printed table is still complete, so rely on it rather than on
the model's comments about the whole list.

### Speed

Answers appear while they are being written, and the model is loaded in the
background as soon as the assistant starts. If responses are slow:

- Check `ollama ps`. A high CPU share means the model does not fit in GPU memory;
  closing other GPU programs or lowering `context_tokens` in `.config` helps.
- Avoid using Ollama from other programs at the same time. A different model or
  context size makes Ollama reload the model.
- Keep `keep_alive` long enough to avoid reloading between requests.

### MCP server

`questrade/mcp_server.py` is the custom Questrade MCP server. Its tools
represent Questrade concepts rather than arbitrary HTTP paths:

| MCP tools | Information or action |
| --- | --- |
| `list_accounts` | Accounts authorized for the current credentials |
| `get_portfolio` | Positions with unrealized P&L, allocation, and concentration |
| `get_open_positions_profit` | Net profit on the positions held now, per position and currency |
| `get_lifetime_profit` | Net profit since the account was opened, per currency |
| `get_account_balances`, `get_account_positions` | Balances, buying power, and current holdings |
| `get_account_orders`, `get_account_order`, `get_account_activities`, `get_account_executions` | Orders and account history; order filters accept `All`, `Open`, or `Closed` |
| `search_symbols`, `get_symbol_details`, `get_symbol_options` | Ticker, symbol, and listed-option information |
| `get_market_quote`, `get_market_option_quotes`, `get_market_strategy_quotes`, `get_market_candles`, `get_markets`, `get_server_time` | Equity/option quotes, historical candles, and market metadata |
| `preview_order`, `execute_order`, `cancel_prepared_equity_order` | Guarded order preview, explicitly confirmed submission, or cancellation |

`get_portfolio` calculates unrealized P&L, per-position allocation, largest position
exposure, and HHI concentration. It keeps currencies separate, looks up a position's
currency from its symbol when Questrade omits it, and reports an error if other
required values are missing. Concentration is not a volatility, drawdown, or complete
investment-risk measure.

`get_open_positions_profit` is market value minus Questrade's total cost. Commissions
are not subtracted separately, and sold positions and dividends are left out.

`get_lifetime_profit` is current equity minus net deposits, transfers, and currency
conversions, so it includes sold positions, dividends, interest, and fees. Some limits:

- It reads the whole activity history in 30-day steps, up to four at a time, and stops after about two years without any activity.
- It gives no figure for a currency when shares were transferred in or out, or when an
  activity type is unknown, because their value cannot be determined.
- It warns when the history does not add up to the current cash.
- Currencies are not combined, so gains from exchange rates are not shown.

The assistant runs this server in its own process, so `python agent.py` needs nothing
else. The same server can also be launched over stdio for another MCP-compatible host:

```bash
python -m questrade.mcp_server
```

For a compatible VS Code MCP configuration, use the Python executable from
this project's virtual environment:

```json
{
  "servers": {
    "questrade": {
      "type": "stdio",
      "command": "${workspaceFolder}/.venv/bin/python",
      "args": ["-m", "questrade.mcp_server"],
      "cwd": "${workspaceFolder}"
    }
  }
}
```

On Windows, set `command` to
`${workspaceFolder}\\.venv\\Scripts\\python.exe`. The standalone server uses the
same `.env` and `.config` as the assistant.

> [!WARNING]
> This server can place live trades, so only connect it to MCP clients and users you
> trust. Another client could call `execute_order` itself; an approval token is not a
> substitute for explicit user review.

### Using Questrade's own MCP server

Questrade also hosts an [MCP server](https://www.questrade.com/learning/using-questrade/connect-your-questrade-account-to-ai).
It accepts sign-ins only from AI agents that Questrade supports. This application is not
one of them, but [OpenCode](https://opencode.ai) is, and OpenCode can run your local
Ollama model. With `server = "questrade"`, `agent.py` therefore starts OpenCode instead of
this project's agent.

1. Install OpenCode, which needs Node.js:

   ```bash
   npm install --prefix ~/questrade-opencode @opencode/cli@2.6.7
   ```

2. To place orders, turn on Push Approval in the Questrade app (version 2.0.0 or later).
3. Set `server = "questrade"` in the `[mcp]` section of `.config`.
4. Run `python agent.py`. The first time, it opens Questrade's login page in your browser.

Set it back to `"local"` to return to this project's server.

If voice input and spoken responses are both off, you get OpenCode's own screen. If either
is on, you get this application's prompt with the same voice settings as in `local` mode,
and OpenCode runs in the background.

| | `local` | `questrade` |
| --- | --- | --- |
| Order confirmation | In the chat | In the chat, then in the Questrade app |
| `[orders]` limits and duplicate blocking | Yes | No |
| Profit and concentration calculations | Yes | Only what Questrade's tools return |
| Order and activity history | As far back as the API returns | Orders: last 30 days; activity: as far as Questrade allows |
| Choosing the account | Matched by code | Chosen by the model, so check the account it names |
| Credentials | `.env` | Kept by OpenCode; `.env` is not used |
| `process_command()` from Python | Yes | Always uses the `local` server |

- Before you say yes to an order, check the details shown. They are the values sent to
  Questrade, not the model's description of them.
- `opencode.json` in the OpenCode folder is written from `.config` at every start, so
  changes made there are lost. The app stops if OpenCode ignores these settings or offers
  a model that is not local.
- OpenCode calls the interface used for voice experimental, so an update may break it.
  Version 2.6.7 is the tested one.
- The model gets only the tools for accounts, positions, balances, orders from the last 30
  days, account activity, quotes, symbol search, and placing an order. It cannot see
  option chains, watchlists, price history, or Questrade's other tools: the descriptions
  of all of them do not fit in the default context window. The list is `READ_TOOLS` in
  `opencode/launcher.py`.
- If OpenCode keeps showing "Compaction" summaries, the chat is too long for the context
  window. Start a new chat, or raise `context_tokens`, which is slower on a small GPU.
- You can revoke access on Questrade's website, under Settings > API Access > Permissions.

## Installation

Run these commands from the repository root.

### 1. Create and activate a Python environment

Linux and macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the application dependencies:

```bash
python -m pip install -r requirements.txt
```

Microphone and audio playback packages depend on the host operating system.
If `sounddevice`, `pyttsx3`, or audio playback reports a missing system
library, install the relevant audio/voice runtime for your operating system
before enabling voice features. Text mode does not load any audio packages.

On Debian or Ubuntu, the following system packages commonly provide the
PortAudio, eSpeak, and libsndfile components used by the optional audio
features:

```bash
sudo apt update
sudo apt install portaudio19-dev espeak-ng libsndfile1
```

### 2. Install and start Ollama

Install Ollama using the instructions for your operating system at
[ollama.com](https://ollama.com/). Pull the model used by the application:

```bash
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

Ensure the Ollama service is running and reachable at
`http://localhost:11434`. On systems where Ollama does not start its service
automatically, run this in a separate terminal:

```bash
ollama serve
```

If you use a different model or Ollama server, set `name` and `base_url` in the
`[model]` section of `.config`, as described in
[Configuration](#configuration).

### 3. Configure Questrade credentials

Create or authorize a Questrade API application and complete Questrade's OAuth
authorization flow to obtain an initial refresh token. Follow Questrade's
[API getting-started guide](https://www.questrade.com/api/documentation/getting-started)
for their application and authorization requirements. The initial refresh
token must be valid; the application cannot create the initial OAuth
authorization for you.

Questrade's getting-started documentation says personal API applications can
access account and market data, while placing trades is available to Questrade
partner developers. If you need live order access, contact
[Questrade API support](mailto:apisupport@questrade.com) to ask about partner
approval and the required trading authorization. Refreshing an existing token
does not add permissions that were not granted when it was authorized.

The application reads credentials from a `.env` file in the repository root.
It is already excluded from Git; keep it private and never commit or share its
contents. It holds only these credentials:

| Setting | Required | Description |
| --- | --- | --- |
| `QUESTRADE_REFRESH_TOKEN` | Yes | Refresh token, replaced on every refresh |
| `QUESTRADE_ACCESS_TOKEN` | No | Filled in by the first refresh |
| `QUESTRADE_API_SERVER` | No | Filled in by the first refresh |

Do not paste credentials into source code, terminal commands, or support requests.
Account numbers do not belong in `.env`; the assistant gets them from Questrade.

#### How token refresh works

Questrade access tokens last about 30 minutes. Refresh tokens expire after about
three days and work only once: each refresh returns a new one.

The assistant refreshes on its first Questrade request after every start, again
shortly before the access token expires, and once if Questrade rejects a request as
unauthorized. It saves the new values to `.env` each time, so you do not need to
refresh tokens yourself.

### 4. Start the agent

Run the text interface:

```bash
python agent.py
```

Ask an account or market-data question, request analysis, or enter an order.
Examples:

```text
What are my current positions?
Show my executions for last week.
Summarize my account activity for the last week.
Analyze the concentration of my current holdings.
Buy 2 shares of AAPL at $190.50
```

Information and analysis requests are answered from data returned by Questrade.
For an order, the assistant shows the account, ticker, side, quantity, order type,
limit price, and estimated value. Answer `yes` only after checking every detail; answer `no` to
cancel it. Any other answer, such as "make it 3 shares", cancels that proposal
and is handled as a new request. Enter `quit` or `exit` to close the application.

## Configuration

All settings are in [`.config`](.config), a TOML file in the repository root.
Every setting is listed there, with comments where the meaning is not obvious. Edit
the file and restart `agent.py`; no code changes are needed.

| Section | What it controls |
| --- | --- |
| `debug` | Step-by-step debug messages |
| `[model]` | Ollama model, server URL, context size, output length, temperature |
| `[agent]` | Tool calls per request, remembered turns, when lists become tables |
| `[orders]` | Order quantity and value limits, approval time, preview rate, duplicate blocking |
| `[mcp]` | Which MCP server to use |
| `[opencode]` | Where OpenCode is installed |
| `[questrade]` | Request timeout |
| `[speech_to_text]` | Voice input |
| `[text_to_speech]` | Spoken responses, with a section for each engine |

Settings left out of the file use their defaults. The application refuses to
start if a name is misspelled or a value is invalid, and says which one.

> [!CAUTION]
> The `[orders]` limits protect a live account. Raising them allows larger real
> orders. Explicit confirmation and duplicate protection cannot be turned off.

Settings are read only from `.config`, not from `.env` or environment variables. The
only values in `.env` are the [Questrade credentials](#3-configure-questrade-credentials).

### Debug messages

With `debug = true`, the assistant reports each step: model calls with their time
and token counts, the tools and accounts chosen, Questrade requests, and order
confirmations. The messages go to standard error, so they can be hidden with
`python agent.py 2>/dev/null` or saved with `2>debug.log`. They include account
numbers and order details but never access or approval tokens. Set
`debug = false` before sharing your screen.

### Voice input

Set `enabled = true` in `[speech_to_text]` to use Faster Whisper microphone input,
then run `python agent.py`. The listener records until it detects silence and
transcribes the audio locally. If speech recognition cannot initialize or
produces no recognized speech, the application falls back to keyboard input.
The first run may need to download the Whisper model. Use a larger `model_size`
for potentially better transcription at the cost of more memory and processing.

### Spoken responses

Set `enabled = true` in `[text_to_speech]`. The default engine is `pyttsx3`. The
optional Kokoro engine needs model files downloaded from the
[kokoro-onnx releases](https://github.com/thewh1teagle/kokoro-onnx/releases).
Place `kokoro-v1.0.onnx` and `voices-v1.0.bin` in `voice/tts_soundpacks/` and set
`engine = "kokoro"`.

## Order behavior and limits

- Only `buy` and `sell` equity orders are supported, as `Day` orders with automatic
  routing. Options, stop orders, and fractional shares are not.
- Quantities must be positive whole numbers. The model is told to ask rather than
  round, and the server rejects fractions.
- If a price is supplied, the order is a limit order; without one it is a market order.
- The `[orders]` section of `.config` sets the limits. The defaults are 500 shares and
  an estimated CAD 5,000 or USD 5,000 per order. Other currencies are rejected unless
  you add a limit for them.
- Buys need enough buying power. Sells are not checked against your holdings, so
  selling more than you own can open a short position.
- Market orders are rejected while the market is closed. Limit orders can still be
  placed, and the confirmation says the market is closed.
- Fees and market impact are not estimated, and a market order can fill above its
  estimated value.
- An approval expires after five minutes by default and can be used once. An identical
  order cannot be prepared again while one is waiting, or for 60 seconds after a
  submission by default.
- Only one order can be confirmed at a time.
- Submission records are kept in `.questrade_order_state.sqlite3`. An order whose
  outcome is uncertain is never retried automatically.
- The assistant does not follow an order after placing it, but you can ask, for
  example "show my open orders".

See the Questrade documentation for
[symbol search](https://www.questrade.com/api/documentation/rest-operations/market-calls/symbols-search),
[account discovery](https://www.questrade.com/api/documentation/rest-operations/account-calls/accounts),
and
[placing orders](https://www.questrade.com/api/documentation/rest-operations/order-calls/accounts-id-orders).

## Using the agent from Python

`build_graph()` creates the agent, and `process_command()` sends it a message or
confirms an order. To set a default account, pass its number to `build_graph()`;
otherwise it is chosen when a request first needs one.

Conversation history, account choices, and pending orders are kept in memory for each
`thread_id`, so use the same graph and `config` for follow-up replies and order
confirmation:

```python
from agent import build_graph, process_command

graph = build_graph()  # Account selection is deferred until needed.
config = {"configurable": {"thread_id": "my-session"}}
draft = process_command(
    graph,
    "Buy 2 shares of AAPL at $190.50",
    config=config,
)
print(draft["response"])  # Review the proposed order. Other answers may use Markdown.
print(*draft["tables"])  # Long lists in full; empty here.

# Only after personally verifying and confirming the proposal:
# result = process_command(graph, confirmed=True, config=config)
# print(result["response"])
```

If several accounts match, the response is a numbered table. Reply in the same thread:

```python
result = process_command(graph, "Show my margin positions.", config=config)
print(result["response"])  # Lists matching accounts if there are several.

result = process_command(graph, "1", config=config)
print(result["response"])  # Continues the original request for that account.
```

- `result["pending_confirmation"]` is `True` while an order waits for confirmation.
- Sending another command cancels a waiting order. To cancel it without a new command,
  call `discard_pending_order(graph, config)`.
- `on_text=` accepts a function that receives the answer while it is being written.

Uncommenting the confirmation call can submit a **real Questrade order**.
`process_command` does not replace the CLI confirmation interface with a
simulation.

## Project layout

| Path | Role |
| --- | --- |
| `agent.py` | Start here: command-line chat and Python entry points |
| `.config`, `config.py` | Settings, and the code that checks and loads them |
| **`assistant/`** | **The conversational agent (`local` mode)** |
| `assistant/graph.py` | Agent graph and order-confirmation gate |
| `assistant/state.py` | Typed conversation state |
| `assistant/prompts.py` | Instructions given to the model |
| `assistant/tools.py` | Tools offered to the model and presentation of their results |
| **`questrade/`** | **Access to Questrade** |
| `questrade/mcp_server.py`, `mcp_client.py` | MCP tools and stdio server, and the in-process client |
| `questrade/api.py` | Validated REST lookups |
| `questrade/auth.py` | OAuth refresh, `.env` updates, and authenticated HTTP requests |
| `questrade/order_approvals.py` | One-time order approvals and duplicate-submission protection |
| `questrade/place_order.py` | Live equity order submission |
| **`opencode/`** | **OpenCode with Questrade's own MCP server (`questrade` mode)** |
| `opencode/launcher.py` | Settings, checks, and sign-in for OpenCode |
| `opencode/chat.py` | This application's chat, with voice, on top of OpenCode |
| **`domain/`** | **Calculations and rules without I/O:** accounts, order limits, portfolio metrics, profit |
| **`display/`** | **Terminal output:** messages, record tables, and Markdown tables |
| **`voice/`** | **Optional voice input and spoken responses** |
| **`docs/`** | **Diagram of the agent graph, and the script that draws it** |
| **`tests/`** | **Automated tests and shared fakes** |

## Run the automated checks

From the activated virtual environment:

```bash
python -m unittest discover -s tests -v
python -m unittest tests.test_portfolio    # one test file
```

The code also passes `ruff check .`, if you have [Ruff](https://docs.astral.sh/ruff/)
installed.

The tests fake Questrade and the language model and use a temporary order database, so
they never contact Questrade or submit orders.

## Troubleshooting

| Symptom | Checks |
| --- | --- |
| Ollama connection or model error | Ensure Ollama is running, the model has been pulled, and `base_url` in `.config` points to the server |
| The app stops with "Invalid settings" | Correct the setting it names in `.config` |
| Slow responses | See [Speed](#speed) |
| Questrade error HTTP 502, 503, or 504 | Questrade's servers are overloaded or unavailable. Lookups are already retried three times, so try again later. For an order, check Questrade first |
| Questrade error HTTP 429 | The rate limit was reached. The app spaces out its requests and retries lookups, so this usually means another program uses the same credentials; wait and try again |
| Questrade authentication failure | Check that the refresh token in `.env` is current; authorize again if it was revoked |
| Questrade error `1016` / HTTP 403 | The current OAuth grant does not permit order placement. Questrade restricts API trading to partner developers; contact API support about partner access and the required authorization. Repeatedly refreshing the same grant will not add this permission. |
| No active accounts are listed | Check that the OAuth authorization has access to the intended Questrade account and that its status is active |
| Symbol not found | Check the ticker spelling and verify that it is an equity symbol available through Questrade |
| Order rejected | Review the Questrade error, account permissions, order details, market rules, and available account funds |
| Microphone unavailable | Check microphone permissions and audio-device setup, or leave `[speech_to_text]` disabled and use the keyboard |
| No spoken output | Check `[text_to_speech]` in `.config`, system audio/voice support, and (for Kokoro) both model files. The `pyttsx3` engine also depends on the configured voice being installed. |

Do not repeat an order after an ambiguous network error until you have checked
Questrade for the order. The application intentionally surfaces API failures;
it cannot determine whether a timed-out order was accepted unless Questrade
returned the order response.
