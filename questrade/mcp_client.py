"""Synchronous LangGraph adapter for the Questrade MCP server."""

from __future__ import annotations

from time import perf_counter
from typing import Any

import anyio
from mcp import Client

from display.console import debug
from questrade.mcp_server import mcp

_SECRET_ARGUMENTS = {"confirmation_token", "idempotency_key"}


async def _call_tool(tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    async with Client(mcp) as client:
        result = await client.call_tool(tool_name, arguments)

    if result.is_error:
        details = [
            text
            for item in result.content
            if isinstance((text := getattr(item, "text", None)), str)
        ]
        message = "; ".join(details) or "The MCP tool returned an error."
        raise RuntimeError(f"Questrade MCP tool '{tool_name}' failed: {message}")

    if not isinstance(result.structured_content, dict):
        raise RuntimeError(
            f"Questrade MCP tool '{tool_name}' returned no structured result."
        )
    return result.structured_content


def call_questrade_mcp_tool(
    tool_name: str,
    arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Call a custom Questrade MCP tool from the synchronous agent graph."""
    arguments = arguments or {}
    shown = {
        name: "<hidden>" if name in _SECRET_ARGUMENTS else value
        for name, value in arguments.items()
    }
    started = perf_counter()
    try:
        result = anyio.run(_call_tool, tool_name, arguments)
    except BaseException as error:
        outcome = f"failed: {error}"
        raise
    else:
        outcome = f"{len(str(result))} characters"
        return result
    finally:
        debug(
            f"[mcp] {tool_name}({shown}) -> {outcome} "
            f"in {perf_counter() - started:.2f}s"
        )


async def _list_tools() -> list[dict[str, Any]]:
    async with Client(mcp) as client:
        result = await client.list_tools()
    return [
        {
            "name": tool.name,
            "description": tool.description or "",
            "input_schema": tool.input_schema,
            # Tools that do not declare themselves read-only are treated as unsafe.
            "is_lookup": bool((tool.meta or {}).get("lookup")),
            "read_only": bool(tool.annotations and tool.annotations.read_only_hint),
        }
        for tool in result.tools
    ]


def list_questrade_mcp_tools() -> list[dict[str, Any]]:
    """Return the tool descriptions published by the custom MCP server."""
    return anyio.run(_list_tools)
