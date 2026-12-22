import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import requests

from config import Settings
from display import console
from domain.orders import MAX_ORDER_QUANTITY, MAX_ORDER_VALUE, EquityOrderRequest
from questrade import mcp_server as server
from questrade.mcp_client import (
    call_questrade_mcp_tool,
    list_questrade_mcp_tools,
)
from questrade.order_approvals import MAX_PREVIEWS_PER_WINDOW, OrderApprovals
from tests.fakes import FakeQuestrade

ORDERS_PATH = "v1/accounts/11111111/orders"


def limit_order(**changes):
    return {
        "account_number": "11111111",
        "side": "buy",
        "symbol": "AAPL",
        "quantity": 2,
        "order_type": "limit",
        "limit_price": 100,
        **changes,
    }


def market_order(**changes):
    order = limit_order(order_type="market", **changes)
    del order["limit_price"]
    return order


class McpTestCase(unittest.TestCase):
    def setUp(self):
        # Never touch the real order history in the repository.
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.database = Path(directory.name) / "orders.sqlite3"
        self.use_approvals(OrderApprovals(self.database))

    def use_approvals(self, approvals):
        patcher = patch.object(server, "approvals", approvals)
        patcher.start()
        self.addCleanup(patcher.stop)

    def questrade(self, **payloads):
        return FakeQuestrade(**payloads).install(self)


class ReadToolTests(McpTestCase):
    def test_only_order_tools_are_not_read_only(self):
        unsafe = {
            tool["name"] for tool in list_questrade_mcp_tools() if not tool["read_only"]
        }
        self.assertEqual(
            unsafe, {"preview_order", "execute_order", "cancel_prepared_equity_order"}
        )

    def test_history_tools_require_an_explicit_time_range(self):
        tools = {tool["name"]: tool for tool in list_questrade_mcp_tools()}
        for name in (
            "get_account_activities",
            "get_account_executions",
            "get_market_candles",
        ):
            required = tools[name]["input_schema"]["required"]
            self.assertLessEqual({"start_time", "end_time"}, set(required))
        self.assertIn("interval", tools["get_market_candles"]["input_schema"]["required"])

    def test_positions_tool_calls_the_expected_endpoint(self):
        payload = {"positions": [{"symbol": "AAPL"}]}
        questrade = self.questrade(**{"v1/accounts/11111111/positions": payload})
        result = call_questrade_mcp_tool(
            "get_account_positions", {"account_number": "11111111"}
        )
        self.assertEqual(result, payload)
        self.assertEqual(
            questrade.requests, [("GET", "v1/accounts/11111111/positions", None)]
        )

    def test_portfolio_looks_up_currencies_missing_from_positions(self):
        position = {
            "symbol": "AAPL",
            "symbolId": 42,
            "currentMarketValue": 600,
            "totalCost": 500,
        }
        self.questrade(
            **{
                "v1/accounts/11111111/positions": {"positions": [position]},
                "v1/symbols": {"symbols": [{"symbolId": 42, "currency": "USD"}]},
            }
        )
        result = call_questrade_mcp_tool("get_portfolio", {"account_number": "11111111"})
        portfolio = result["metrics"]["portfolios"][0]
        self.assertEqual(portfolio["currency"], "USD")
        self.assertEqual(portfolio["unrealized_pnl"], "100")
        self.assertEqual(portfolio["holdings"][0]["allocation_percent"], "60.0")

    def test_portfolio_fails_when_position_fields_are_missing(self):
        position = {"symbol": "AAPL", "currency": "USD", "currentMarketValue": 600}
        self.questrade(
            **{"v1/accounts/11111111/positions": {"positions": [position]}}
        )
        with self.assertRaisesRegex(RuntimeError, "totalCost"):
            call_questrade_mcp_tool("get_portfolio", {"account_number": "11111111"})

    def test_order_state_filter_is_normalized_or_rejected(self):
        questrade = self.questrade(**{ORDERS_PATH: {"orders": []}})
        arguments = {"account_number": "11111111", "state_filter": "all"}
        call_questrade_mcp_tool("get_account_orders", arguments)
        self.assertEqual(
            questrade.requests, [("GET", ORDERS_PATH, {"stateFilter": "All"})]
        )
        with self.assertRaisesRegex(RuntimeError, "must be All, Open, or Closed"):
            call_questrade_mcp_tool(
                "get_account_orders", {**arguments, "state_filter": "pending"}
            )

    def test_quote_tool_resolves_the_ticker(self):
        self.questrade()
        result = call_questrade_mcp_tool("get_market_quote", {"ticker": "aapl"})
        self.assertEqual(result["quotes"][0]["askPrice"], 101)

    def test_api_errors_are_returned_as_mcp_errors(self):
        self.questrade(**{"v1/markets": requests.HTTPError("Questrade unavailable")})
        with self.assertRaisesRegex(RuntimeError, "Questrade unavailable"):
            call_questrade_mcp_tool("get_markets")


class PreviewTests(McpTestCase):
    def test_limit_preview_returns_the_estimate(self):
        self.questrade()
        preview = call_questrade_mcp_tool("preview_order", limit_order())
        self.assertFalse(preview["submitted"])
        self.assertEqual(preview["order"]["estimated_notional"], "200")
        self.assertEqual(preview["order"]["market_session"], "open")
        self.assertIsNone(preview["order"]["fee_estimate"])

    def test_order_type_follows_from_the_price_when_omitted(self):
        self.questrade()
        for order, expected in ((limit_order(), "limit"), (market_order(), "market")):
            del order["order_type"]
            preview = call_questrade_mcp_tool("preview_order", order)
            self.assertEqual(preview["order"]["order_type"], expected)

    def test_market_preview_uses_the_ask_to_buy_and_the_bid_to_sell(self):
        self.questrade()
        for side, notional in (("buy", "202"), ("sell", "198")):
            preview = call_questrade_mcp_tool("preview_order", market_order(side=side))
            self.assertEqual(preview["order"]["estimated_notional"], notional)

    def test_preview_enforces_limits(self):
        self.questrade()
        cases = (
            (
                limit_order(quantity=MAX_ORDER_QUANTITY + 1, limit_price=1),
                str(MAX_ORDER_QUANTITY),
            ),
            (
                limit_order(quantity=1, limit_price=int(MAX_ORDER_VALUE["USD"]) + 1),
                f"{MAX_ORDER_VALUE['USD']:,} limit",
            ),
            (limit_order(quantity=11), "buying power"),
            (limit_order(account_number="99999999"), "not active"),
            (limit_order(limit_price=None), "positive limit price"),
            (limit_order(order_type="market"), "must not include"),
        )
        for order, message in cases:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(RuntimeError, message),
            ):
                call_questrade_mcp_tool("preview_order", order)

    def test_market_orders_are_rejected_while_the_market_is_closed(self):
        self.questrade(**{"v1/time": {"time": "2026-12-21T17:00:00-05:00"}})
        with self.assertRaisesRegex(RuntimeError, "market is closed"):
            call_questrade_mcp_tool("preview_order", market_order())
        preview = call_questrade_mcp_tool("preview_order", limit_order())
        self.assertEqual(preview["order"]["market_session"], "closed")

    def test_duplicate_previews_are_blocked_but_failed_ones_are_not(self):
        questrade = self.questrade()
        available = questrade.payloads.pop("v1/markets")
        questrade.payloads["v1/markets"] = requests.ConnectionError("offline")
        with self.assertRaisesRegex(RuntimeError, "offline"):
            call_questrade_mcp_tool("preview_order", limit_order())
        questrade.payloads["v1/markets"] = available
        call_questrade_mcp_tool("preview_order", limit_order())
        with self.assertRaisesRegex(RuntimeError, "previewed or submitted recently"):
            call_questrade_mcp_tool("preview_order", limit_order())

    def test_preview_rate_is_limited(self):
        self.questrade()
        for price in range(1, MAX_PREVIEWS_PER_WINDOW + 1):
            call_questrade_mcp_tool("preview_order", limit_order(limit_price=price))
        with self.assertRaisesRegex(RuntimeError, "rate limit"):
            call_questrade_mcp_tool("preview_order", limit_order(limit_price=50))


class ExecuteTests(McpTestCase):
    def prepare(self, response):
        questrade = self.questrade()
        preview = call_questrade_mcp_tool("preview_order", limit_order())
        questrade.payloads[ORDERS_PATH] = response
        arguments = {
            "confirmation_token": preview["confirmation_token"],
            "idempotency_key": preview["idempotency_key"],
            "user_confirmed": True,
        }
        return questrade, arguments

    def submissions(self, questrade):
        return [body for method, _, body in questrade.requests if method == "POST"]

    def test_requires_confirmation(self):
        questrade, arguments = self.prepare({"orderId": 9001})
        with self.assertRaisesRegex(RuntimeError, "Explicit user confirmation"):
            call_questrade_mcp_tool(
                "execute_order", {**arguments, "user_confirmed": False}
            )
        self.assertEqual(self.submissions(questrade), [])

    def test_submits_once_and_replays_the_saved_result_after_a_restart(self):
        questrade, arguments = self.prepare({"orderId": 9001})
        result = call_questrade_mcp_tool("execute_order", arguments)
        self.assertEqual(result["order"], {"orderId": 9001})
        self.assertFalse(result["replayed"])

        self.use_approvals(OrderApprovals(self.database))
        replay = call_questrade_mcp_tool("execute_order", arguments)
        self.assertEqual(replay["order"], {"orderId": 9001})
        self.assertTrue(replay["replayed"])

        (order,) = self.submissions(questrade)
        self.assertEqual(order["accountNumber"], "11111111")
        self.assertEqual(order["symbolId"], 42)
        self.assertEqual(order["action"], "Buy")
        self.assertEqual(order["orderType"], "Limit")
        self.assertEqual(order["limitPrice"], 100)

    def test_uncertain_submission_is_never_retried(self):
        for failure in (requests.Timeout("timed out"), {"unexpected": True}):
            with self.subTest(failure=failure):
                self.use_approvals(OrderApprovals(self.database))
                questrade, arguments = self.prepare(failure)
                with self.assertRaisesRegex(RuntimeError, "outcome is unknown"):
                    call_questrade_mcp_tool("execute_order", arguments)
                with self.assertRaisesRegex(RuntimeError, "cannot be retried safely"):
                    call_questrade_mcp_tool("execute_order", arguments)
                self.assertEqual(len(self.submissions(questrade)), 1)

    def test_order_interrupted_by_a_crash_is_never_retried(self):
        questrade, arguments = self.prepare({"orderId": 9001})
        server.approvals.claim(
            arguments["confirmation_token"], arguments["idempotency_key"]
        )
        self.use_approvals(OrderApprovals(self.database))
        with self.assertRaisesRegex(RuntimeError, "cannot be retried safely"):
            call_questrade_mcp_tool("execute_order", arguments)
        self.assertEqual(self.submissions(questrade), [])

    def test_debug_output_hides_approval_secrets(self):
        with (
            patch.object(console, "settings", Settings(debug=True)),
            redirect_stderr(StringIO()) as errors,
            redirect_stdout(StringIO()) as output,
        ):
            _, arguments = self.prepare({"orderId": 9001})
            call_questrade_mcp_tool("execute_order", arguments)
        self.assertIn("[mcp] execute_order", errors.getvalue())
        self.assertNotIn(arguments["confirmation_token"], errors.getvalue())
        self.assertNotIn(arguments["idempotency_key"], errors.getvalue())
        self.assertEqual(output.getvalue(), "")

    def test_mismatched_token_is_rejected(self):
        _, arguments = self.prepare({"orderId": 9001})
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            call_questrade_mcp_tool(
                "execute_order", {**arguments, "confirmation_token": "other"}
            )

    def test_expired_approval_is_rejected(self):
        with patch("questrade.order_approvals.APPROVAL_TTL_SECONDS", -1):
            questrade, arguments = self.prepare({"orderId": 9001})
        with self.assertRaisesRegex(RuntimeError, "expired"):
            call_questrade_mcp_tool("execute_order", arguments)
        self.assertEqual(self.submissions(questrade), [])

    def test_cancelled_order_cannot_be_submitted_but_can_be_previewed_again(self):
        questrade, arguments = self.prepare({"orderId": 9001})
        call_questrade_mcp_tool(
            "cancel_prepared_equity_order",
            {"confirmation_token": arguments["confirmation_token"]},
        )
        with self.assertRaisesRegex(RuntimeError, "cannot be retried safely"):
            call_questrade_mcp_tool("execute_order", arguments)
        self.assertEqual(self.submissions(questrade), [])
        call_questrade_mcp_tool("preview_order", limit_order())

    def test_order_request_keeps_exact_prices(self):
        order = EquityOrderRequest(**limit_order(limit_price="190.50"))
        self.assertEqual(order.limit_price, Decimal("190.50"))


if __name__ == "__main__":
    unittest.main()
