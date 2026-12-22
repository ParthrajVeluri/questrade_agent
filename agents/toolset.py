"""Expose Questrade MCP tools to the language model safely.

Which tools the model may call, and which need an account, is read from the MCP
server's own metadata, so a new read-only tool works without changes here.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from langchain_core.utils.function_calling import convert_to_openai_tool

from agents.markdown_table import terminal_width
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

# Small models follow format rules best when these come right after the data.
_WRITE_TABLE = (
    "\n[If this does not answer the question yet, call the next tool now. If you give "
    "more than one value from this result, write them only as a Markdown table. "
    "Several items: one row per item, one column per field. A single item: columns "
    "Field and Value.]"
)
# Picking items in a sentence made the model name wrong ones; a table did not.
_TABLE_IS_SHOWN = (
    "\n[The application already shows the user the complete table of {title}, so never "
    "write it again. If the user asked to see the list, reply only: Here is the list. "
    "If they asked a specific question, answer with a small Markdown table of only the "
    "matching items and the values that prove it.]"
)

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
            text += _TABLE_IS_SHOWN.format(title=table.title)
            heading = f"{account.label}\n" if account else ""
            displayed.append(heading + table.display(terminal_width()))
    return text if displayed else text + _WRITE_TABLE, displayed
