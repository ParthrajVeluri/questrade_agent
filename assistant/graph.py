"""The conversational agent graph.

    START -> agent <-> tools -> END
                         |-> ask_account          (which account did you mean?)
                         |-> propose_order        (please confirm)
    START -> execute_order                        (the user confirmed)
    START -> remind_pending                       (an order still needs an answer)

The model chooses tools and words answers. Account lookup, order confirmation, and
execution are ordinary code that the model cannot bypass.
"""

from __future__ import annotations

from time import perf_counter

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from assistant.prompts import system_prompt
from assistant.state import AgentState, PendingOrder
from assistant.tools import (
    PREVIEW_TOOL,
    AgentTool,
    call_tool,
    list_accounts,
    load_agent_tools,
    present_result,
)
from config import settings
from display.console import debug
from display.markdown_table import markdown_table
from domain.accounts import Account, AccountChoiceNeeded, resolve_account
from questrade.mcp_client import call_questrade_mcp_tool

MAX_TOOL_CALLS = settings.agent.max_tool_calls
HISTORY_TURNS = settings.agent.history_turns
EXPIRED_RESULT = "[Expired. Call the tool again if this information is needed.]"
# Tool results share this budget in each turn. Tables of numbers take about one
# token per two characters, which leaves room for instructions, history, and answer.
RESULT_CHARACTERS_PER_TURN = settings.model.context_tokens * 3 // 4
MIN_RESULT_CHARACTERS = 1000

_TOOL_FAILURES = (LookupError, RuntimeError, TypeError, ValueError)


def _build_model(max_output_tokens: int | None = None) -> ChatOllama:
    model = settings.model
    return ChatOllama(
        model=model.name,
        base_url=model.base_url,
        temperature=model.temperature,
        num_ctx=model.context_tokens,
        num_predict=max_output_tokens or model.max_output_tokens,
        keep_alive=model.keep_alive,
    )


def _log_model_call(label: str, response: AIMessage, started: float) -> None:
    """Report how long a model call took and what it decided."""
    usage = response.usage_metadata or {}
    load_seconds = response.response_metadata.get("load_duration", 0) / 1e9
    calls = ", ".join(f"{call['name']}({call['args']})" for call in response.tool_calls)
    debug(
        f"[{label}] {perf_counter() - started:.1f}s (model load {load_seconds:.1f}s): "
        f"{usage.get('input_tokens', '?')} tokens in, "
        f"{usage.get('output_tokens', '?')} out -> {calls or 'answer'}"
    )


def warm_up() -> None:
    """Load the model and let it read the instructions before the first question.

    Uses the same settings as real requests, because Ollama reloads the model when
    the context size differs. Does not contact Questrade.
    """
    definitions = [tool.definition for tool in load_agent_tools().values()]
    started = perf_counter()
    response = (
        _build_model(max_output_tokens=1)
        .bind_tools(definitions)
        .invoke([SystemMessage(content=system_prompt()), HumanMessage(content="Hi")])
    )
    _log_model_call("warm-up", response, started)


def _split_current_turn(
    messages: list[AnyMessage],
) -> tuple[list[AnyMessage], list[AnyMessage]]:
    """Split messages just before the user's latest message."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[:index], messages[index:]
    return [], messages


def model_context(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Return recent turns, with the results of earlier tool calls removed.

    Old results are bulky and out of date. The calls themselves stay: a history of
    answers without tool calls teaches the model to answer from thin air.
    """
    earlier, current = _split_current_turn(messages)
    turn_starts = [
        index
        for index, message in enumerate(earlier)
        if isinstance(message, HumanMessage)
    ]
    first = turn_starts[-HISTORY_TURNS] if len(turn_starts) > HISTORY_TURNS else 0
    recent = [
        message.model_copy(update={"content": EXPIRED_RESULT})
        if isinstance(message, ToolMessage)
        else message
        for message in earlier[first:]
    ]
    return [*recent, *current]


def _tool_results(messages: list[AnyMessage]) -> list[ToolMessage]:
    """Return the tool results of the current turn."""
    _, current = _split_current_turn(messages)
    return [message for message in current if isinstance(message, ToolMessage)]


def _tables_to_show(messages: list[AnyMessage], tools: dict[str, AgentTool]) -> list[str]:
    """Return the current turn's long tables.

    Lookups are left out when they only led to another tool call.
    """
    results = _tool_results(messages)

    def is_lookup(message: ToolMessage) -> bool:
        return message.name in tools and tools[message.name].is_lookup

    only_lookups = all(is_lookup(message) for message in results)
    return [
        table
        for message in results
        if only_lookups or not is_lookup(message)
        for table in message.artifact or []
    ]


def _reply(message: str | AIMessage, **updates: object) -> AgentState:
    """End the turn with a message to the user."""
    if isinstance(message, str):
        message = AIMessage(content=message)
    return {
        "messages": [message],
        "response": message.text.strip(),
        "tables": [],
        "accounts": None,
        **updates,
    }


def _ask_which_account(question: AccountChoiceNeeded) -> str:
    """Write the question with the choices numbered, so a number can answer it."""
    choices = [
        (position, account.number, account.type)
        for position, account in enumerate(question.choices, start=1)
    ]
    return f"{question}\n\n{markdown_table(('#', 'Account', 'Type'), choices)}"


def _describe_order(order: dict[str, object]) -> str:
    """Write the confirmation prompt from the server's validated preview."""
    is_market = order["order_type"] == "market"
    currency = order["currency"]
    details = [
        ("Side", order["side"]),
        ("Symbol", order["symbol"]),
        ("Quantity", order["quantity"]),
        ("Order type", order["order_type"]),
        ("Estimated notional", f"{currency} {order['estimated_notional']}"),
        ("Account", order["account_label"]),
    ]
    if not is_market:
        details.insert(4, ("Limit price", f"{currency} {order['limit_price']}"))
    warnings = []
    if order["market_session"] == "closed":
        warnings.append("The market is closed; this order may wait until it opens.")
    if is_market:
        warnings.append("The fill can exceed this estimate if the price moves.")
    warnings.append(
        "Fees and market impact are not included. This approval expires in "
        f"{settings.orders.approval_seconds} seconds."
    )
    return (
        "Please confirm this order:\n\n"
        f"{markdown_table(('Field', 'Value'), details)}\n\n{' '.join(warnings)}"
    )


def build_graph(account_id: str | None = None, *, chat_model=None):
    """Build the agent, optionally with a default account number.

    Conversation state is kept in memory per `thread_id`.
    """
    default_account = (account_id or "").strip()
    chat_model = chat_model or _build_model()
    tools = load_agent_tools()
    model_with_tools = chat_model.bind_tools(
        [tool.definition for tool in tools.values()]
    )

    def agent(state: AgentState) -> AgentState:
        messages = state["messages"]
        # Without tools, the model has to answer with what it has gathered.
        can_call_tools = len(_tool_results(messages)) < MAX_TOOL_CALLS
        model = model_with_tools if can_call_tools else chat_model
        started = perf_counter()
        response = model.invoke(
            [SystemMessage(content=system_prompt()), *model_context(messages)]
        )
        _log_model_call("model", response, started)
        if response.tool_calls and can_call_tools:
            return {"messages": [response]}
        if response.tool_calls or not response.text.strip():
            response = "I couldn't work that out. Could you rephrase it?"
        return _reply(response, tables=_tables_to_show(messages, tools))

    def run_tools(state: AgentState) -> AgentState:
        messages = state["messages"]
        remaining_calls = MAX_TOOL_CALLS - len(_tool_results(messages))
        updates: AgentState = {"messages": []}

        def choose_account(description: str | None) -> Account:
            accounts = updates.get("accounts") or state.get("accounts")
            if accounts is None:
                accounts = updates["accounts"] = list_accounts()
            account = resolve_account(
                description,
                accounts,
                current=updates.get("account_id")
                or state.get("account_id")
                or default_account,
                offered=state.get("offered_accounts") or [],
            )
            updates["account_id"] = account.number
            debug(f"[account] {description or 'not named'!r} -> {account.label}")
            return account

        def run(name: str, arguments: dict) -> tuple[str, list[str]]:
            """Run one tool call; return text for the model and tables for the user."""
            tool = tools.get(name)
            if tool is None:
                return f"Error: there is no tool named {name}.", []
            if missing := tool.missing_arguments(arguments):
                return (
                    f"Not called: missing {', '.join(missing)}. Ask the user for "
                    "this information; do not invent values."
                ), []
            if name == PREVIEW_TOOL and updates.get("pending_order"):
                return "Not called: only one order can be confirmed at a time.", []

            account = (
                choose_account(arguments.get("account")) if tool.needs_account else None
            )
            result = call_tool(tool, arguments, account)
            if name == PREVIEW_TOOL:
                order = {**result["order"], "account_label": account.label}
                updates["pending_order"] = PendingOrder(
                    confirmation_token=result["confirmation_token"],
                    idempotency_key=result["idempotency_key"],
                    order=order,
                )
                # The model never sees the approval secrets.
                result = {"order": order, "submitted": False}
            used = sum(
                len(message.text)
                for message in [*_tool_results(messages), *updates["messages"]]
            )
            budget = max(RESULT_CHARACTERS_PER_TURN - used, MIN_RESULT_CHARACTERS)
            return present_result(result, account, budget)

        for position, call in enumerate(messages[-1].tool_calls):
            tables: list[str] = []
            if updates.get("clarification"):
                output = "Not called: waiting for the user to choose an account."
            elif position >= remaining_calls:
                output = "Not called: the tool-call limit for this request is reached."
            else:
                try:
                    output, tables = run(call["name"], call["args"])
                except AccountChoiceNeeded as question:
                    updates["clarification"] = _ask_which_account(question)
                    updates["offered_accounts"] = [
                        account.number for account in question.choices
                    ]
                    debug(f"[account] asking the user: {len(question.choices)} choices")
                    output = "Waiting for the user to choose an account."
                except _TOOL_FAILURES as error:
                    output = f"Error: {error}"
            # Problems the model has to deal with; successes are logged elsewhere.
            if output.startswith(("Error", "Not called")):
                debug(f"[tools] {call['name']}: {output}")
            updates["messages"].append(
                ToolMessage(
                    content=output,
                    tool_call_id=call["id"],
                    name=call["name"],
                    # Kept with the message but never sent to the model.
                    artifact=tables,
                )
            )
        return updates

    def ask_account(state: AgentState) -> AgentState:
        return _reply(state["clarification"], clarification=None)

    def propose_order(state: AgentState) -> AgentState:
        return _reply(
            _describe_order(state["pending_order"]["order"]),
            clarification=None,
            pending_confirmation=True,
        )

    def remind_pending(state: AgentState) -> AgentState:
        return _reply(
            "A prepared order is awaiting your explicit yes/no confirmation.",
            pending_confirmation=True,
        )

    def execute_order(state: AgentState) -> AgentState:
        settled = {
            "pending_order": None,
            "pending_confirmation": False,
            "confirmed": False,
        }
        pending = state.get("pending_order")
        if not pending:
            return _reply(
                "There is no prepared order awaiting confirmation.", **settled
            )

        order = pending["order"]
        debug("[order] confirmed by the user; submitting")
        try:
            result = call_questrade_mcp_tool(
                "execute_order",
                {
                    "confirmation_token": pending["confirmation_token"],
                    "idempotency_key": pending["idempotency_key"],
                    "user_confirmed": True,
                },
            )
            text = (
                f"Questrade order placed (ID {result['order']['orderId']}): "
                f"{order['side']} {order['quantity']} shares of {order['symbol']} "
                f"in account {order['account_label']}."
            )
        except _TOOL_FAILURES as error:
            text = (
                "The order could not be confirmed as placed. Check Questrade "
                f"before retrying. Details: {error}"
            )
        reply = _reply(text, **settled)
        reply["messages"].insert(
            0, HumanMessage(content="Yes, I confirm the prepared order.")
        )
        return reply

    def route_start(state: AgentState) -> str:
        # Only the boolean True confirms; the string "yes" must not.
        if state.get("confirmed") is True:
            return "execute_order"
        return "remind_pending" if state.get("pending_order") else "agent"

    def route_agent(state: AgentState) -> str:
        return "tools" if state["messages"][-1].tool_calls else END

    def route_tools(state: AgentState) -> str:
        if state.get("pending_order"):
            return "propose_order"
        return "ask_account" if state.get("clarification") else "agent"

    graph = StateGraph(AgentState)
    for node in (agent, ask_account, propose_order, remind_pending, execute_order):
        graph.add_node(node.__name__, node)
    graph.add_node("tools", run_tools)

    graph.add_conditional_edges(
        START, route_start, ["agent", "execute_order", "remind_pending"]
    )
    graph.add_conditional_edges("agent", route_agent, ["tools", END])
    graph.add_conditional_edges(
        "tools", route_tools, ["agent", "ask_account", "propose_order"]
    )
    for node in ("ask_account", "propose_order", "remind_pending", "execute_order"):
        graph.add_edge(node, END)
    return graph.compile(checkpointer=InMemorySaver())
