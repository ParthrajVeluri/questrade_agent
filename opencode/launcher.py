"""Prepare OpenCode for Questrade's own MCP server, with the local Ollama model.

Questrade accepts only the AI agents it lists, and OpenCode is one of them. All of its
settings come from `.config`, so `opencode.json` is written again at every start.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import requests

from config import Settings, settings
from display.console import debug

SERVER = "questrade"
SERVER_URL = "https://mcp.questrade.com/v1/brokerage/mcp"
AGENT = "questrade"
MODEL = "questrade-assistant"
MODEL_ID = f"ollama/{MODEL}:latest"
TESTED_VERSION = "2.6.7"
# The only tool that can draft an order. Its use always needs the user's approval.
ORDER_TOOL = f"{SERVER}_create_order_instruction"
# Named one by one, because every tool's description takes up context in each request.
# All of Questrade's read tools together do not fit in 8192 tokens.
READ_TOOLS = (
    f"{SERVER}_list_accounts",
    f"{SERVER}_get_positions",
    f"{SERVER}_get_balances",
    f"{SERVER}_get_order_history",
    f"{SERVER}_get_account_activities",
    f"{SERVER}_get_quotes",
    f"{SERVER}_search_symbols",
)

# mcp:write is left out on purpose: it is broader than drafting stock orders.
SCOPES = (
    "openid",
    "offline_access",
    "mcp:read",
    "mcp:brokerage.accounts.read",
    "mcp:brokerage.balances.read",
    "mcp:brokerage.positions.read",
    "mcp:brokerage.orders.read",
    "mcp:brokerage.account-transactions.read",
    "mcp:brokerage.securities.read",
    "mcp:brokerage.quotes.read",
    "mcp:brokerage.charts.read",
    "mcp:brokerage.orders.all",
)


def _rule(action: str, effect: str) -> dict[str, str]:
    return {"action": action, "resource": "*", "effect": effect}


# The last matching rule applies, so everything not named here is denied.
PERMISSIONS = [
    _rule("*", "deny"),
    *(_rule(tool, "allow") for tool in READ_TOOLS),
    _rule(ORDER_TOOL, "ask"),
]
# Unlike permissions, policies cannot be changed from a chat.
POLICIES = [
    _rule("provider.use", "deny"),
    {"action": "provider.use", "resource": "ollama", "effect": "allow"},
    _rule("websearch.use", "deny"),
    _rule("experimental.permission.save", "deny"),
    # Denied for a tool, OpenCode always asks, whatever its permission says. Only the read
    # tools are exempt, so an order can never be approved automatically.
    _rule("experimental.tool.auto", "deny"),
    *(
        {"action": "experimental.tool.auto", "resource": f"{tool}:*", "effect": "allow"}
        for tool in READ_TOOLS
    ),
]
# Keep OpenCode from fetching its online model list and offering cloud models.
OFFLINE = {"OPENCODE_DISABLE_MODELS_FETCH": "1", "OPENCODE_DISABLE_FREE_MODELS": "1"}

INSTRUCTIONS = """You answer questions about the user's Questrade accounts and the \
market, and draft stock orders. Use the questrade tools for every account, price, or \
order fact, and never invent data. First call the account list and copy account \
identifiers from it exactly. If the user has several accounts and did not say which \
one, ask. Name the account you used. Order history covers only the last 30 days. Write \
several facts or items as a Markdown table. Use only the tools you were given; other \
tools that Questrade mentions are not available.

Orders are LIVE. Draft one only when the user asks to buy or sell and has stated the \
side, the exact ticker, the whole number of shares, and the account. If any is missing, \
ask; never choose or round a quantity. A price given by the user means a limit order at \
exactly that price; without a price, ask whether they want a market order or a limit. \
Draft one order at a time and never repeat a request that failed or timed out; tell the \
user to check the Questrade app instead. A drafted order is not placed: the user must \
approve it in the Questrade app on their phone. Never say that an order was placed or \
filled unless a tool result says so. Use only the "create" operation: you cannot change \
or cancel orders, or trade options."""


def opencode_config(options: Settings = settings) -> dict[str, object]:
    """Return OpenCode's settings: Ollama only, and nothing allowed unless listed."""
    model = options.model
    return {
        "$schema": "https://opencode.ai/config.json",
        "model": MODEL_ID,
        "default_agent": AGENT,
        "share": "disabled",
        "update": "disable",
        "websearch": False,
        "policies": POLICIES,
        "permissions": PERMISSIONS,
        "providers": {
            "ollama": {
                "package": "@opencode/ai/providers/openai-compatible",
                "settings": {"baseURL": f"{model.base_url.rstrip('/')}/v1"},
                "models": {
                    f"{MODEL}:latest": {
                        "name": f"{model.name} (local)",
                        "limit": {
                            "context": model.context_tokens,
                            "output": model.max_output_tokens,
                        },
                        "capabilities": {
                            "tools": True,
                            "input": ["text"],
                            "output": ["text"],
                        },
                    }
                },
            }
        },
        "mcp": {
            "servers": {
                SERVER: {
                    "type": "remote",
                    "url": SERVER_URL,
                    "codemode": False,
                    "oauth": {"scope": " ".join(SCOPES)},
                }
            }
        },
        "agents": {
            AGENT: {
                "mode": "primary",
                "description": "Questrade accounts, markets, and stock orders",
                "model": MODEL_ID,
                "system": f"{INSTRUCTIONS}\n\nToday is {datetime.now():%A, %Y-%m-%d}.",
            }
        },
    }


def environment() -> dict[str, str]:
    """Return the environment for OpenCode, without this project's API tokens."""
    own = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("QUESTRADE_")
    }
    return {**own, **OFFLINE}


def directory() -> Path:
    # Outside the repository: inside it, OpenCode would also load CLAUDE.md.
    return Path(settings.opencode.directory).expanduser()


def executable() -> str:
    """Return the path of the OpenCode program."""
    installed = directory() / "node_modules" / ".bin" / "opencode"
    if installed.is_file():
        return str(installed)
    if found := shutil.which("opencode"):
        return found
    raise RuntimeError(
        "OpenCode is not installed. Install it with:\n"
        f"  npm install --prefix {directory()} @opencode/cli@{TESTED_VERSION}"
    )


def _run(*arguments: str, interactive: bool = False) -> str:
    """Run an OpenCode command and return what it printed, if not interactive."""
    try:
        result = subprocess.run(
            [executable(), *arguments],
            cwd=directory(),
            env=environment(),
            capture_output=not interactive,
            text=True,
            timeout=None if interactive else 30,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"OpenCode did not respond: {error}") from error
    output = f"{result.stdout or ''}{result.stderr or ''}".strip()
    if result.returncode and not interactive:
        raise RuntimeError(f"'opencode {' '.join(arguments)}' failed: {output[-500:]}")
    return output


def prepare() -> None:
    """Get everything ready for a chat, or raise RuntimeError with what to do."""
    executable()
    directory().mkdir(parents=True, exist_ok=True)
    _create_model()
    (directory() / "opencode.json").write_text(
        json.dumps(opencode_config(), indent=2) + "\n", encoding="utf-8"
    )
    _reload()
    status = _server_status()
    _require_local_models()
    if "needs authentication" in status:
        print("Sign in to Questrade in the browser. If none opens, use the link below.")
        _run("mcp", "auth", SERVER, interactive=True)
        status = _server_status()
    if "needs authentication" in status or "fail" in status or "error" in status:
        raise RuntimeError(f"OpenCode cannot use Questrade's MCP server: {status}")
    debug(f"[opencode] {status}")


def open_screen() -> None:
    """Open OpenCode's own chat in this terminal until the user leaves it."""
    _run(interactive=True)


def _create_model() -> None:
    """Create the Ollama model with the context size that OpenCode cannot set.

    Without it, Ollama uses a small default and silently drops what does not fit.
    """
    model = settings.model
    try:
        response = requests.post(
            f"{model.base_url.rstrip('/')}/api/create",
            json={
                "model": MODEL,
                "from": model.name,
                "parameters": {
                    "num_ctx": model.context_tokens,
                    "temperature": model.temperature,
                },
                "stream": False,
            },
            timeout=60,
        )
        response.raise_for_status()
    except requests.RequestException as error:
        raise RuntimeError(
            f"Cannot prepare the Ollama model {model.name}: {error}"
        ) from error


def _reload() -> None:
    """Make OpenCode's background service use the settings just written."""
    try:
        current = json.loads(_run("service", "get")).get("env", {})
    except ValueError:
        current = {}
    if all(current.get(name) == value for name, value in OFFLINE.items()):
        _run("reload")
        return
    for name, value in OFFLINE.items():
        _run("service", "set", "env", name, value)
    _run("service", "restart")


def _server_status(seconds: float = 20) -> str:
    """Return OpenCode's status line for Questrade's server once it is known.

    OpenCode ignores an invalid settings file without an error, which would drop every
    restriction in it. The server is then missing from the list.
    """
    deadline = time.monotonic() + seconds
    while True:
        lines = _run("mcp", "list").splitlines()
        status = next((line.strip() for line in lines if SERVER in line), "")
        if status and "connecting" not in status and "pending" not in status:
            return status
        if time.monotonic() >= deadline:
            raise RuntimeError(
                "OpenCode did not accept its settings, so it was not started."
                if not status
                else f"OpenCode could not connect to Questrade: {status}"
            )
        time.sleep(1)


def _require_local_models() -> None:
    models = _run("models").split()
    if MODEL_ID not in models or not all(name.startswith("ollama/") for name in models):
        raise RuntimeError(
            "OpenCode is not limited to the local Ollama model, so it was not started."
        )
