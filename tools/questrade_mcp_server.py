"""Questrade MCP tools: read-only data plus guarded, confirmed equity orders.

Each function below is one MCP tool. Its signature and docstring are what a
language model sees, so describe arguments there rather than in agent prompts.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Literal

import requests
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from domain.orders import (
    EquityOrderRequest,
    OrderPreviewMetrics,
    calculate_order_preview,
)
from domain.portfolio import PositionInput, calculate_portfolio_metrics
from domain.profit import (
    ActivityInput,
    CurrencyBalance,
    calculate_lifetime_profit,
    calculate_positions_profit,
)
from tools import questrade_api as api
from tools.order_approvals import APPROVAL_TTL_SECONDS, OrderApprovals
from tools.questrade_order import place_equity_order

CandleInterval = Literal[
    "OneMinute",
    "TwoMinutes",
    "ThreeMinutes",
    "FourMinutes",
    "FiveMinutes",
    "TenMinutes",
    "FifteenMinutes",
    "TwentyMinutes",
    "HalfHour",
    "OneHour",
    "TwoHours",
    "FourHours",
    "OneDay",
    "OneWeek",
    "OneMonth",
    "OneYear",
]

approvals = OrderApprovals(
    Path(__file__).resolve().parent.parent / ".questrade_order_state.sqlite3"
)

mcp = MCPServer(
    name="questrade",
    title="Questrade account and market data",
    log_level="WARNING",
    instructions=(
        "Use these domain-specific tools to retrieve Questrade account and "
        "market data. Order placement is live: prepare an order, show its "
        "details to the user, and submit it only after explicit confirmation."
    ),
)


def questrade_tool(
    *, lookup: bool = False, **annotations: bool
) -> Callable[[Callable], Callable]:
    """Register an MCP tool whose expected failures are explained to the caller.

    MCP hides the text of any exception other than ToolError. A `lookup` tool
    mainly finds arguments for other tools, so its results are rarely the answer.
    """

    def register(function: Callable) -> Callable:
        @functools.wraps(function)
        def run(*args, **kwargs):
            try:
                return function(*args, **kwargs)
            except (
                requests.RequestException,
                LookupError,
                RuntimeError,
                ValueError,
            ) as error:
                raise ToolError(str(error)) from error

        return mcp.tool(
            annotations=ToolAnnotations(**annotations),
            meta={"lookup": lookup},
        )(run)

    return register


read_tool = questrade_tool(readOnlyHint=True)
lookup_tool = questrade_tool(readOnlyHint=True, lookup=True)


# Account data


@lookup_tool
def list_accounts() -> dict[str, object]:
    """List the user's Questrade accounts with their numbers, types, and status."""
    return {"accounts": api.get_accounts()}


@read_tool
def get_account_balances(account_number: str) -> dict[str, object]:
    """Retrieve cash, market value, total equity, and buying power of an account."""
    return api.get_object(api.account_path(account_number, "balances"))


@read_tool
def get_account_positions(account_number: str) -> dict[str, object]:
    """Retrieve the holdings (positions) of an account: its stocks and funds."""
    return api.get_object(api.account_path(account_number, "positions"))


@read_tool
def get_portfolio(account_number: str) -> dict[str, object]:
    """Retrieve holdings with calculated P&L, allocation, and concentration."""
    positions = api.get_records(
        api.account_path(account_number, "positions"), "positions"
    )
    balances = api.get_object(api.account_path(account_number, "balances"))
    currency_balances = balances.get("perCurrencyBalances")
    if not isinstance(currency_balances, list):
        raise ValueError("Questrade omitted per-currency balances.")

    try:
        metrics = calculate_portfolio_metrics(
            _position_inputs(positions),
            {
                balance["currency"]: api.to_decimal(
                    balance["totalEquity"], "account equity"
                )
                for balance in currency_balances
            },
        )
    except KeyError as error:
        raise ValueError(
            f"Cannot calculate portfolio metrics: Questrade omitted {error}."
        ) from error
    return {
        "positions": positions,
        "balances": balances,
        "metrics": metrics.model_dump(mode="json"),
    }


def _position_inputs(positions: list[dict[str, object]]) -> list[PositionInput]:
    # Questrade positions do not always state the currency they are held in.
    currencies = api.get_symbol_currencies(
        position["symbolId"] for position in positions if not position.get("currency")
    )
    return [
        PositionInput(
            symbol=position["symbol"],
            currency=position.get("currency") or currencies[position["symbolId"]],
            market_value=position["currentMarketValue"],
            cost_basis=position["totalCost"],
        )
        for position in positions
    ]


@read_tool
def get_open_positions_profit(account_number: str) -> dict[str, object]:
    """Calculate the net profit or loss on the positions an account holds now.

    Market value minus total cost, per position and in total for each currency.
    Leaves out sold positions and dividends; get_lifetime_profit includes them.
    """
    positions = api.get_records(
        api.account_path(account_number, "positions"), "positions"
    )
    try:
        # Positions closed today are still listed, with a quantity of zero.
        held = [position for position in positions if position["openQuantity"] != 0]
        profit = calculate_positions_profit(_position_inputs(held))
    except KeyError as error:
        raise ValueError(
            f"Cannot calculate profit: Questrade omitted {error}."
        ) from error
    return profit.model_dump(mode="json")


@read_tool
def get_lifetime_profit(account_number: str) -> dict[str, object]:
    """Calculate an account's total net profit or loss since it was opened.

    Current equity minus the money put in, so it covers open and sold positions,
    dividends, interest, and fees. Currencies are separate. Always tell the user the
    warnings. If net_profit is null it is unknown; never estimate it.
    """
    activities = api.get_all_activities(account_number)
    balances = api.get_records(
        api.account_path(account_number, "balances"), "perCurrencyBalances"
    )
    try:
        profit = calculate_lifetime_profit(
            [
                ActivityInput(
                    type=activity["type"],
                    currency=activity["currency"],
                    net_amount=api.to_decimal(activity["netAmount"], "net amount"),
                    quantity=api.to_decimal(activity["quantity"], "quantity"),
                    symbol=activity.get("symbol") or "",
                )
                for activity in activities
            ],
            [
                CurrencyBalance(
                    currency=balance["currency"],
                    cash=api.to_decimal(balance["cash"], "cash"),
                    total_equity=api.to_decimal(
                        balance["totalEquity"], "account equity"
                    ),
                )
                for balance in balances
            ],
        )
    except KeyError as error:
        raise ValueError(
            f"Cannot calculate profit: Questrade omitted {error}."
        ) from error
    return profit.model_dump(mode="json")


@read_tool
def get_account_orders(
    account_number: str,
    state_filter: str | None = None,
) -> dict[str, object]:
    """Retrieve an account's orders; state_filter accepts All, Open, or Closed."""
    state = (state_filter or "").strip().title()
    if state not in {"", "All", "Open", "Closed"}:
        raise ValueError("Order state filter must be All, Open, or Closed.")
    return api.get_object(
        api.account_path(account_number, "orders"),
        {"stateFilter": state} if state else None,
    )


@read_tool
def get_account_order(account_number: str, order_id: int) -> dict[str, object]:
    """Retrieve one order by its Questrade order ID."""
    if order_id <= 0:
        raise ValueError("A positive Questrade order ID is required.")
    return api.get_object(api.account_path(account_number, f"orders/{order_id}"))


@read_tool
def get_account_activities(
    account_number: str,
    start_time: str,
    end_time: str,
) -> dict[str, object]:
    """Retrieve cash activity such as deposits, dividends, and fees in a time range.

    Times are ISO 8601 dates, or days before today such as -7d. The end is usually
    today (-0d). A phrase such as "the past month" is a range: convert it. Ask only
    if the user gave no range at all.
    """
    return api.get_object(
        api.account_path(account_number, "activities"),
        api.time_range_params(start_time, end_time),
    )


@read_tool
def get_account_executions(
    account_number: str,
    start_time: str,
    end_time: str,
) -> dict[str, object]:
    """Retrieve the trades that were executed (filled) in a time range.

    Times are ISO 8601 dates, or days before today such as -7d. The end is usually
    today (-0d). A phrase such as "the past month" is a range: convert it. Ask only
    if the user gave no range at all.
    """
    return api.get_object(
        api.account_path(account_number, "executions"),
        api.time_range_params(start_time, end_time),
    )


# Symbols and market data


@lookup_tool
def search_symbols(prefix: str) -> dict[str, object]:
    """Find ticker symbols from the start of a ticker or a word in a company name."""
    prefix = prefix.strip()
    if not prefix:
        raise ValueError("A symbol search prefix is required.")
    return api.get_object("v1/symbols/search", {"prefix": prefix})


@read_tool
def get_symbol_details(ticker: str) -> dict[str, object]:
    """Retrieve the details of an exact ticker, such as dividend, P/E, and sector."""
    return api.get_object(f"v1/symbols/{api.get_symbol_id(ticker)}")


@read_tool
def get_symbol_options(
    ticker: str,
    expiry_date: str | None = None,
) -> dict[str, object]:
    """Retrieve listed options for a ticker, optionally for one expiry date."""
    return api.get_object(
        f"v1/symbols/{api.get_symbol_id(ticker)}/options",
        {"expiryDate": expiry_date} if expiry_date else None,
    )


@read_tool
def get_market_quote(ticker: str) -> dict[str, object]:
    """Retrieve the current price quote of an exact ticker."""
    return api.get_object(f"v1/markets/quotes/{api.get_symbol_id(ticker)}")


@read_tool
def get_market_option_quotes(option_ids: list[int]) -> dict[str, object]:
    """Retrieve quotes for one or more Questrade option symbol IDs."""
    return api.get_object(
        "v1/markets/quotes/options",
        {"optionIds": _joined_ids(option_ids)},
    )


@read_tool
def get_market_strategy_quotes(strategy_ids: list[int]) -> dict[str, object]:
    """Retrieve quotes for one or more Questrade strategy IDs."""
    return api.get_object(
        "v1/markets/quotes/strategies",
        {"strategyIds": _joined_ids(strategy_ids)},
    )


def _joined_ids(ids: list[int]) -> str:
    if not ids or any(item <= 0 for item in ids):
        raise ValueError("Provide one or more positive IDs.")
    return ",".join(map(str, ids))


@read_tool
def get_market_candles(
    ticker: str,
    interval: CandleInterval,
    start_time: str,
    end_time: str,
) -> dict[str, object]:
    """Retrieve historical price candles for a ticker, interval, and time range.

    Times are ISO 8601 dates, or days before today such as -30d. The end is usually
    today (-0d).
    """
    return api.get_object(
        f"v1/markets/candles/{api.get_symbol_id(ticker)}",
        {**api.time_range_params(start_time, end_time), "interval": interval},
    )


@read_tool
def get_markets() -> dict[str, object]:
    """Retrieve the exchanges and their trading hours."""
    return api.get_object("v1/markets")


@read_tool
def get_server_time() -> dict[str, object]:
    """Retrieve the current Questrade server time."""
    return api.get_object("v1/time")


# Orders


@questrade_tool(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
def preview_order(
    account_number: str,
    side: Literal["buy", "sell"],
    symbol: str,
    quantity: int,
    limit_price: Decimal | None = None,
    order_type: Literal["market", "limit"] | None = None,
) -> dict[str, object]:
    """Show the user a buy or sell order to confirm. Nothing is submitted.

    symbol is the exact ticker. quantity is the whole number of shares the user
    asked for. limit_price is the price the user gave, if any. order_type is only
    needed if the user named one: a price means limit, and no price means market.
    """
    order = EquityOrderRequest(
        account_number=account_number,
        side=side,
        symbol=symbol,
        quantity=quantity,
        order_type=order_type or ("market" if limit_price is None else "limit"),
        limit_price=limit_price,
    )
    with approvals.reserve(order):
        metrics = _check_order(order)
        approval = approvals.issue(order)
    return {
        "confirmation_token": approval.token,
        "idempotency_key": approval.idempotency_key,
        "expires_in_seconds": APPROVAL_TTL_SECONDS,
        "order": {**order.model_dump(mode="json"), **metrics.model_dump(mode="json")},
        "submitted": False,
    }


def _check_order(order: EquityOrderRequest) -> OrderPreviewMetrics:
    """Check an order against the live account, symbol, and market state."""
    if not any(
        account["number"] == order.account_number
        and account["status"].casefold() == "active"
        for account in api.get_accounts()
    ):
        raise ValueError("The selected Questrade account is not active.")

    symbol_id = api.get_symbol_id(order.symbol)
    symbol = api.get_symbol(symbol_id)
    if symbol.get("isTradable") is not True:
        raise ValueError(f"Questrade does not allow trading {order.symbol}.")
    currency, exchange = symbol.get("currency"), symbol.get("listingExchange")
    if not isinstance(currency, str) or not isinstance(exchange, str):
        raise ValueError("Questrade omitted the symbol currency or exchange.")

    market_open = api.is_market_open(exchange)
    reference_price = order.limit_price
    if reference_price is None:
        if not market_open:
            raise ValueError(
                "Market orders are not allowed while the market is closed."
            )
        reference_price = api.get_quote_price(
            symbol_id, "askPrice" if order.side == "buy" else "bidPrice"
        )

    return calculate_order_preview(
        order,
        currency=currency,
        reference_price=reference_price,
        buying_power=(
            api.get_buying_power(order.account_number, currency)
            if order.side == "buy"
            else None
        ),
        market_open=market_open,
    )


@questrade_tool(readOnlyHint=False, destructiveHint=True, openWorldHint=True)
def execute_order(
    confirmation_token: str,
    idempotency_key: str,
    user_confirmed: bool,
) -> dict[str, object]:
    """Submit one confirmed preview as a LIVE order; repeats are never resent."""
    if user_confirmed is not True:
        raise ValueError("Explicit user confirmation is required to execute an order.")

    order, saved_result = approvals.claim(confirmation_token, idempotency_key)
    if order is None:
        return {
            "order": saved_result,
            "idempotency_key": idempotency_key,
            "replayed": True,
        }
    try:
        result = place_equity_order(order)
    except Exception as error:
        approvals.mark_unknown(idempotency_key)
        raise RuntimeError(
            "Order submission failed or its outcome is unknown. It will not be "
            "retried automatically; check Questrade before placing another order. "
            f"Details: {error}"
        ) from error
    approvals.mark_completed(idempotency_key, result)
    return {"order": result, "idempotency_key": idempotency_key, "replayed": False}


@questrade_tool(
    readOnlyHint=False,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)
def cancel_prepared_equity_order(confirmation_token: str) -> dict[str, bool]:
    """Discard a prepared order without submitting it."""
    approvals.cancel(confirmation_token)
    return {"cancelled": True}


if __name__ == "__main__":
    mcp.run(transport="stdio")
