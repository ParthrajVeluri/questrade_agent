"""Typed state shared by the nodes of the agent graph."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from domain.accounts import Account


class PendingOrder(TypedDict):
    """A previewed order and the secrets needed to execute it."""

    confirmation_token: str
    idempotency_key: str
    order: dict[str, object]


class AgentState(TypedDict, total=False):
    """Conversation, current account, and order awaiting confirmation."""

    messages: Annotated[list[AnyMessage], add_messages]
    response: str
    # Complete long lists to show the user below the response.
    tables: list[str]
    # The user's accounts, fetched at most once per turn.
    accounts: list[Account] | None
    # Account number last used, and the numbers last offered as a numbered list.
    account_id: str
    offered_accounts: list[str]
    # The question to show when a tool call needs the user to choose an account.
    clarification: str | None
    pending_order: PendingOrder | None
    pending_confirmation: bool
    confirmed: bool
