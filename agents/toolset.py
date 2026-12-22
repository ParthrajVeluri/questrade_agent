"""Expose Questrade MCP tools to the language model safely.

Which tools the model may call, and which need an account, is read from the MCP
server's own metadata, so a new read-only tool works without changes here.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from typing import Any

from langchain_core.utils.function_calling import convert_to_openai_tool

from agents.record_table import extract_tables
from config import settings
from domain.accounts import Account
from tools.questrade_mcp_client import (
    call_questrade_mcp_tool,
    list_questrade_mcp_tools,
)

# The only tool offered to the model that is not read-only. It submits nothing.
PREVIEW_TOOL = "preview_order"

# Longer lists are printed by the application instead.
MAX_ROWS_WRITTEN_BY_MODEL = settings.agent.max_rows_written_by_model
MIN_TABLE_CHARACTERS = 300

_ACCOUNT_NUMBER = "account_number"
_ACCOUNT_PARAMETER = {
    "type": "string",
    "description": (
        "The account the user named, by type or number. If they picked one from a "
        "list, its account number. Pass it whenever they named one, even if several "
        "accounts could match. Leave out if they did not."
    ),
}


@dataclass(frozen=True)
class AgentTool:
    """An MCP tool as presented to the model."""

    name: str
    definition: dict[str, Any]
    needs_account: bool
    is_lookup: bool = False
    required: list[str] = field(default_factory=list)

    def missing_arguments(self, arguments: dict[str, Any]) -> list[str]:
        return [name for name in self.required if arguments.get(name) in (None, "")]


def load_agent_tools() -> dict[str, AgentTool]:
    """Return the tools the model may call, by name."""
    return {
        item["name"]: _agent_tool(item)
        for item in list_questrade_mcp_tools()
        if item["read_only"] or item["name"] == PREVIEW_TOOL
    }


def _agent_tool(item: dict[str, Any]) -> AgentTool:
    """Replace the account number with an optional description of the account."""
    schema = item["input_schema"]
    properties = dict(schema.get("properties", {}))
    needs_account = properties.pop(_ACCOUNT_NUMBER, None) is not None
    if needs_account:
        properties["account"] = _ACCOUNT_PARAMETER
    required = [name for name in schema.get("required", []) if name != _ACCOUNT_NUMBER]
    definition = convert_to_openai_tool(
        {
            "name": item["name"],
            "description": item["description"],
            "parameters": {**schema, "properties": properties, "required": required},
        }
    )
    return AgentTool(
        item["name"], definition, needs_account, item["is_lookup"], required
    )


def list_accounts() -> list[Account]:
    """Return the user's Questrade accounts."""
    records = call_questrade_mcp_tool("list_accounts")["accounts"]
    return [Account.model_validate(record) for record in records]


def call_tool(
    tool: AgentTool,
    arguments: dict[str, Any],
    account: Account | None,
) -> dict[str, Any]:
    """Call the MCP tool with the resolved account number filled in."""
    arguments = {
        name: value
        for name, value in arguments.items()
        if name not in ("account", _ACCOUNT_NUMBER)
    }
    if account is not None:
        arguments[_ACCOUNT_NUMBER] = account.number
    return call_questrade_mcp_tool(tool.name, arguments)


def present_result(
    result: dict[str, Any],
    account: Account | None,
    max_characters: int,
) -> tuple[str, list[str]]:
    """Return a tool result as text for the model and long tables for the user.

    Records become compact tables. Long ones are shown to the user in full by the
    application, so the model does not have to copy them out row by row.
    """
    remaining, tables = extract_tables(result)
    if account:
        remaining = {"account": account.label, **remaining}
    text = json.dumps(remaining, ensure_ascii=False, default=str)
    if len(text) > max_characters:
        text = f"{text[:max_characters]} ... [cut off: the result was too long]"

    displayed = []
    for position, table in enumerate(tables):
        budget = (max_characters - len(text)) // (len(tables) - position)
        text += f"\n\n{table.compact(max(budget, MIN_TABLE_CHARACTERS))}"
        if table.row_count > MAX_ROWS_WRITTEN_BY_MODEL:
            text += (
                "\n[The application shows the user this complete table below your "
                "answer. Do not repeat its rows.]"
            )
            heading = f"{account.label}\n" if account else ""
            width = shutil.get_terminal_size(fallback=(120, 24)).columns
            displayed.append(heading + table.display(width))
    return text, displayed
