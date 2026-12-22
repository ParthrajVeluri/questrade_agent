"""Typed, deterministic portfolio metrics computed from Questrade values."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from decimal import Decimal

from pydantic import BaseModel, Field, field_validator


class PositionInput(BaseModel):
    """Minimum Questrade position fields needed for portfolio metrics."""

    symbol: str = Field(min_length=1)
    currency: str = Field(min_length=3, max_length=3)
    market_value: Decimal
    cost_basis: Decimal

    @field_validator("currency", mode="before")
    @classmethod
    def normalize_currency(cls, value: object) -> object:
        return value.upper().strip() if isinstance(value, str) else value

    @field_validator("market_value", "cost_basis")
    @classmethod
    def require_finite_amount(cls, value: Decimal) -> Decimal:
        if not value.is_finite():
            raise ValueError("Portfolio amounts must be finite.")
        return value


class HoldingMetrics(BaseModel):
    symbol: str
    currency: str
    market_value: Decimal
    cost_basis: Decimal
    unrealized_pnl: Decimal
    allocation_percent: Decimal


class CurrencyPortfolioMetrics(BaseModel):
    currency: str
    total_equity: Decimal
    market_value: Decimal
    cost_basis: Decimal
    unrealized_pnl: Decimal
    holdings: list[HoldingMetrics]
    largest_position_exposure_percent: Decimal
    concentration_hhi: Decimal


class PortfolioMetrics(BaseModel):
    """Per-currency totals; currencies are never combined without conversion."""

    portfolios: list[CurrencyPortfolioMetrics]


def calculate_portfolio_metrics(
    positions: Iterable[PositionInput],
    equity_by_currency: dict[str, Decimal],
) -> PortfolioMetrics:
    """Calculate P&L, allocation, and concentration without currency mixing."""
    grouped: dict[str, list[PositionInput]] = defaultdict(list)
    for position in positions:
        grouped[position.currency].append(position)

    equity_by_currency = {
        currency.upper().strip(): equity
        for currency, equity in equity_by_currency.items()
    }
    return PortfolioMetrics(
        portfolios=[
            _currency_metrics(currency, grouped[currency], equity_by_currency)
            for currency in sorted(grouped)
        ]
    )


def _currency_metrics(
    currency: str,
    positions: list[PositionInput],
    equity_by_currency: dict[str, Decimal],
) -> CurrencyPortfolioMetrics:
    equity = equity_by_currency.get(currency)
    if equity is None or not equity.is_finite() or equity <= 0:
        raise ValueError(
            f"Questrade returned no positive account equity for {currency}."
        )

    holdings = [
        HoldingMetrics(
            symbol=position.symbol,
            currency=currency,
            market_value=position.market_value,
            cost_basis=position.cost_basis,
            unrealized_pnl=position.market_value - position.cost_basis,
            allocation_percent=position.market_value / equity * 100,
        )
        for position in positions
    ]

    # Exposure uses absolute values so short positions count toward concentration.
    exposures = [abs(position.market_value) for position in positions]
    total_exposure = sum(exposures, Decimal(0))
    weights = [value / total_exposure for value in exposures] if total_exposure else []

    market_value = sum((item.market_value for item in positions), Decimal(0))
    cost_basis = sum((item.cost_basis for item in positions), Decimal(0))
    return CurrencyPortfolioMetrics(
        currency=currency,
        total_equity=equity,
        market_value=market_value,
        cost_basis=cost_basis,
        unrealized_pnl=market_value - cost_basis,
        holdings=holdings,
        largest_position_exposure_percent=max(weights, default=Decimal(0)) * 100,
        concentration_hhi=sum((weight**2 for weight in weights), Decimal(0)) * 10000,
    )
