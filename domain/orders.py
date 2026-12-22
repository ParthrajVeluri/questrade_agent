"""Deterministic equity-order validation and preview calculations."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from config import settings


MAX_ORDER_QUANTITY = settings.orders.max_quantity
MAX_ORDER_VALUE = settings.orders.max_value


class EquityOrderRequest(BaseModel):
    """Validated order request used by server-side preview guardrails."""

    account_number: str = Field(min_length=1)
    side: Literal["buy", "sell"]
    symbol: str = Field(min_length=1)
    quantity: int = Field(gt=0, le=MAX_ORDER_QUANTITY, strict=True)
    order_type: Literal["market", "limit"]
    limit_price: Decimal | None = Field(default=None, gt=0)

    @field_validator("account_number", "symbol", mode="before")
    @classmethod
    def normalize_identifiers(cls, value: object) -> object:
        return value.strip() if isinstance(value, str) else value

    @field_validator("symbol")
    @classmethod
    def normalize_symbol(cls, value: str) -> str:
        return value.upper()

    @field_validator("limit_price")
    @classmethod
    def require_finite_price(cls, value: Decimal | None) -> Decimal | None:
        if value is not None and not value.is_finite():
            raise ValueError("Limit price must be finite.")
        return value

    @model_validator(mode="after")
    def match_price_to_order_type(self) -> EquityOrderRequest:
        if self.order_type == "limit" and self.limit_price is None:
            raise ValueError("Limit orders require a positive limit price.")
        if self.order_type == "market" and self.limit_price is not None:
            raise ValueError("Market orders must not include a limit price.")
        return self


class OrderPreviewMetrics(BaseModel):
    """Deterministic reference amounts; fees and market impact are not guessed."""

    currency: str
    reference_price: Decimal
    estimated_notional: Decimal
    market_session: Literal["open", "closed"]
    fee_estimate: None = None
    market_impact_estimate: None = None
    estimate_note: str = (
        "Fees and market impact are unavailable and are excluded. "
        "Actual execution price may differ."
    )


def calculate_order_preview(
    order: EquityOrderRequest,
    *,
    currency: str,
    reference_price: Decimal,
    buying_power: Decimal | None,
    market_open: bool,
) -> OrderPreviewMetrics:
    """Enforce notional, buying-power, and market-session constraints.

    Buying power is required for buys and not used for sells.
    """
    currency = currency.upper().strip()
    if currency not in MAX_ORDER_VALUE:
        raise ValueError(f"Orders in {currency} are not supported by risk limits.")
    if not reference_price.is_finite() or reference_price <= 0:
        raise ValueError("A finite positive reference price is required.")
    if order.order_type == "market" and not market_open:
        raise ValueError("Market orders are not allowed while the market is closed.")

    notional = reference_price * order.quantity
    if notional > MAX_ORDER_VALUE[currency]:
        raise ValueError(
            f"Estimated order value exceeds the {currency} "
            f"{MAX_ORDER_VALUE[currency]:,} limit."
        )
    if order.side == "buy":
        if buying_power is None or not buying_power.is_finite() or buying_power < 0:
            raise ValueError("Questrade returned invalid buying power.")
        if notional > buying_power:
            raise ValueError(
                f"Estimated order value exceeds available {currency} buying power."
            )
    return OrderPreviewMetrics(
        currency=currency,
        reference_price=reference_price,
        estimated_notional=notional,
        market_session="open" if market_open else "closed",
    )
