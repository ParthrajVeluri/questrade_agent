"""Submit validated equity orders through the Questrade REST API."""

from __future__ import annotations

from domain.orders import EquityOrderRequest
from tools.questrade_api import account_path, get_symbol_id
from tools.questrade_auth import questrade_api_request


def place_equity_order(order: EquityOrderRequest) -> dict[str, object]:
    """Place a LIVE equity order and return Questrade's response."""
    body: dict[str, object] = {
        "accountNumber": order.account_number,
        "symbolId": get_symbol_id(order.symbol),
        "quantity": order.quantity,
        "icebergQuantity": 0,
        "isAllOrNone": False,
        "isAnonymous": False,
        "orderType": order.order_type.title(),
        "timeInForce": "Day",
        "action": order.side.title(),
        "primaryRoute": "AUTO",
        "secondaryRoute": "AUTO",
    }
    if order.limit_price is not None:
        body["limitPrice"] = float(order.limit_price)

    result = questrade_api_request(
        "POST", account_path(order.account_number, "orders"), json=body
    ).json()
    if not isinstance(result, dict) or type(result.get("orderId")) is not int:
        raise ValueError("Questrade returned an invalid order response.")
    return result
