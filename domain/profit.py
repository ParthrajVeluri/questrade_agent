"""Net profit of an account, computed from Questrade values without I/O.

Currencies are never combined, because that would need historical exchange rates.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from decimal import Decimal

from pydantic import BaseModel

from domain.portfolio import PositionInput

_CENT = Decimal("0.01")

# Activity types, in lower case, that move the owner's money in or out of a currency.
# A currency conversion is a withdrawal from one and a deposit into the other.
FLOW_TYPES = {
    "deposits": "net_deposits",
    "withdrawals": "net_deposits",
    "transfers": "net_transfers",
    "brokerage journal entries": "net_transfers",
    "fx conversion": "net_conversions",
}
# Types whose effect is part of the profit, and so already in the account's equity.
PROFIT_TYPES = {
    "trades",
    "dividends",
    "dividend reinvestment",
    "interest",
    "fees and rebates",
    "corporate actions",
}


class ActivityInput(BaseModel):
    type: str
    currency: str
    net_amount: Decimal
    quantity: Decimal = Decimal(0)
    symbol: str = ""


class CurrencyBalance(BaseModel):
    currency: str
    cash: Decimal
    total_equity: Decimal


class CurrencyLifetimeProfit(BaseModel):
    """`net_profit` is None when the activity history cannot determine it."""

    currency: str
    net_profit: Decimal | None
    total_equity: Decimal
    net_deposits: Decimal
    net_transfers: Decimal
    net_conversions: Decimal
    unexplained_cash: Decimal


class LifetimeProfit(BaseModel):
    currencies: list[CurrencyLifetimeProfit]
    warnings: list[str]


class PositionProfit(BaseModel):
    symbol: str
    currency: str
    cost_basis: Decimal
    market_value: Decimal
    net_profit: Decimal


class CurrencyPositionsProfit(BaseModel):
    currency: str
    cost_basis: Decimal
    market_value: Decimal
    net_profit: Decimal


class PositionsProfit(BaseModel):
    totals: list[CurrencyPositionsProfit]
    positions: list[PositionProfit]


def calculate_lifetime_profit(
    activities: Iterable[ActivityInput],
    balances: Iterable[CurrencyBalance],
) -> LifetimeProfit:
    """Subtract the money put into each currency from its current equity.

    `activities` must be the whole history. If it is, their amounts add up to the
    current cash; a difference is reported as `unexplained_cash`.
    """
    grouped: dict[str, list[ActivityInput]] = defaultdict(list)
    for activity in activities:
        grouped[activity.currency].append(activity)

    currencies, warnings = [], []
    for balance in sorted(balances, key=lambda item: item.currency):
        currency = balance.currency
        history = grouped.pop(currency, [])
        if not history and not balance.total_equity and not balance.cash:
            continue
        flows = dict.fromkeys(FLOW_TYPES.values(), Decimal(0))
        unclear = set()
        for activity in history:
            kind = activity.type.strip().casefold()
            if kind in FLOW_TYPES:
                flows[FLOW_TYPES[kind]] += activity.net_amount
                # Questrade does not give the value of shares moved in or out.
                if activity.quantity:
                    unclear.add(f"{activity.type} of {activity.symbol or 'shares'}")
            elif kind not in PROFIT_TYPES and (activity.net_amount or activity.quantity):
                unclear.add(f"activity type '{activity.type}'")

        unexplained = balance.cash - sum(
            (activity.net_amount for activity in history), Decimal(0)
        )
        unexplained = unexplained.quantize(_CENT)
        if unclear:
            warnings.append(
                f"{currency} net profit cannot be determined because the value of "
                f"these is unknown: {', '.join(sorted(unclear))}."
            )
        if unexplained:
            warnings.append(
                f"{currency} net profit may be wrong: {unexplained} of the current cash "
                "is not explained by the activity history. Very recent activity may "
                "not be listed yet, or older history may be missing."
            )
        currencies.append(
            CurrencyLifetimeProfit(
                currency=currency,
                net_profit=(
                    None
                    if unclear
                    else balance.total_equity - sum(flows.values(), Decimal(0))
                ),
                total_equity=balance.total_equity,
                unexplained_cash=unexplained,
                **flows,
            )
        )
    if grouped:
        raise ValueError(f"Questrade omitted the {', '.join(sorted(grouped))} balance.")
    return LifetimeProfit(currencies=currencies, warnings=warnings)


def calculate_positions_profit(positions: Iterable[PositionInput]) -> PositionsProfit:
    """Subtract cost from market value, per position and per currency."""
    items = [
        PositionProfit(
            symbol=position.symbol,
            currency=position.currency,
            cost_basis=position.cost_basis,
            market_value=position.market_value,
            net_profit=position.market_value - position.cost_basis,
        )
        for position in positions
    ]

    def total(currency: str, field: str) -> Decimal:
        return sum(
            (getattr(item, field) for item in items if item.currency == currency),
            Decimal(0),
        )

    return PositionsProfit(
        totals=[
            CurrencyPositionsProfit(
                currency=currency,
                **{
                    field: total(currency, field)
                    for field in ("cost_basis", "market_value", "net_profit")
                },
            )
            for currency in sorted({item.currency for item in items})
        ],
        positions=items,
    )
