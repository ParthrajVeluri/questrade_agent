import unittest
from datetime import date, timedelta
from decimal import Decimal
from unittest.mock import patch

from domain.profit import ActivityInput, CurrencyBalance, calculate_lifetime_profit
from tests.fakes import FakeQuestrade, FakeResponse
from tools import questrade_api
from tools.questrade_mcp_client import call_questrade_mcp_tool

ACCOUNT = {"account_number": "11111111"}
PATH = "v1/accounts/11111111"


def activity(type, amount, currency="CAD", **fields):
    return ActivityInput(type=type, currency=currency, net_amount=amount, **fields)


def balance(cash, equity, currency="CAD"):
    return CurrencyBalance(currency=currency, cash=cash, total_equity=equity)


class LifetimeProfitTests(unittest.TestCase):
    def test_subtracts_money_put_in_and_keeps_currencies_separate(self):
        result = calculate_lifetime_profit(
            [
                activity("Deposits", 1000),
                activity("Withdrawals", -100),
                activity("FX conversion", -400),
                activity("FX conversion", 300, "USD"),
                activity("Trades", -200, "USD", quantity=2),
                activity("Dividends", 5, "USD"),
            ],
            [balance(500, 500), balance(105, 355, "USD")],
        )
        self.assertEqual(result.warnings, [])
        self.assertEqual(
            [(item.currency, item.net_profit) for item in result.currencies],
            [("CAD", Decimal(0)), ("USD", Decimal(55))],
        )

    def test_withholds_profit_when_the_value_of_an_activity_is_unknown(self):
        for unclear in (
            activity("Transfers", 0, quantity=10, symbol="SHOP"),
            activity("Something new", 50),
        ):
            with self.subTest(type=unclear.type):
                result = calculate_lifetime_profit(
                    [unclear], [balance(unclear.net_amount, 900)]
                )
                self.assertIsNone(result.currencies[0].net_profit)
                self.assertIn("cannot be determined", result.warnings[0])

    def test_warns_when_history_does_not_explain_the_cash(self):
        result = calculate_lifetime_profit(
            [activity("Deposits", 100)], [balance(150, 150)]
        )
        self.assertEqual(result.currencies[0].unexplained_cash, Decimal(50))
        self.assertIn("may be wrong", result.warnings[0])

    def test_rejects_a_currency_without_a_balance(self):
        with self.assertRaisesRegex(ValueError, "omitted the USD balance"):
            calculate_lifetime_profit([activity("Deposits", 1, "USD")], [])


class DatedActivities(FakeQuestrade):
    """Return the activities whose date lies in the requested time range."""

    def __init__(self, activities, **payloads):
        super().__init__(**payloads)
        self.activities = activities

    def __call__(self, method, path, *, params=None, json=None):
        if path != f"{PATH}/activities":
            return super().__call__(method, path, params=params, json=json)
        self.requests.append((method, path, params))
        # Whole UTC days, so that neighbouring windows can overlap.
        start, end = params["startTime"][:10], params["endTime"][:10]
        return FakeResponse(
            {
                "activities": [
                    item for item in self.activities if start <= item["tradeDate"] <= end
                ]
            }
        )


def record(days_ago, amount, type="Deposits"):
    return {
        "tradeDate": (date.today() - timedelta(days=days_ago)).isoformat(),
        "type": type,
        "currency": "CAD",
        "netAmount": amount,
        "quantity": 0,
        "symbol": "",
    }


class ProfitToolTests(unittest.TestCase):
    def test_lifetime_profit_reads_the_whole_history_once(self):
        window = questrade_api.ACTIVITY_WINDOW_DAYS
        # Two equal deposits on one day are real, also at the edge of a window.
        history = [record(window, 100), record(window, 100), record(400, 50)]
        history += [record(window - 1, 10, "Dividends")]
        DatedActivities(
            history,
            **{
                f"{PATH}/balances": {
                    "perCurrencyBalances": [
                        {"currency": "CAD", "cash": 260, "totalEquity": 260}
                    ]
                }
            },
        ).install(self)
        result = call_questrade_mcp_tool("get_lifetime_profit", ACCOUNT)
        self.assertEqual(result["warnings"], [])
        self.assertEqual(Decimal(result["currencies"][0]["net_deposits"]), 250)
        self.assertEqual(Decimal(result["currencies"][0]["net_profit"]), 10)

    def test_overlapping_windows_do_not_count_an_activity_twice(self):
        history = [record(day, 1) for day in range(100)]
        DatedActivities(history).install(self)

        def overlapping(start, end):
            return {
                "startTime": (date.fromisoformat(start) - timedelta(1)).isoformat(),
                "endTime": end,
            }

        with patch.object(questrade_api, "time_range_params", overlapping):
            self.assertEqual(len(questrade_api.get_all_activities("11111111")), 100)

    def test_endless_history_is_an_error(self):
        FakeQuestrade(
            **{f"{PATH}/activities": {"activities": [record(0, 1)]}}
        ).install(self)
        with self.assertRaisesRegex(RuntimeError, "too long"):
            questrade_api.get_all_activities("11111111")

    def test_open_positions_profit_ignores_closed_positions(self):
        def position(symbol, currency, quantity, value, cost):
            return {
                "symbol": symbol,
                "currency": currency,
                "openQuantity": quantity,
                "currentMarketValue": value,
                "totalCost": cost,
            }

        positions = [
            position("AAPL", "USD", 2, 600, 500),
            position("MSFT", "USD", 1, 200, 250),
            position("SHOP", "CAD", 1, 100, 80),
            position("SOLD", "CAD", 0, None, None),
        ]
        FakeQuestrade(**{f"{PATH}/positions": {"positions": positions}}).install(self)
        result = call_questrade_mcp_tool("get_open_positions_profit", ACCOUNT)
        self.assertEqual(
            [(item["currency"], item["net_profit"]) for item in result["totals"]],
            [("CAD", "20"), ("USD", "50")],
        )
        self.assertEqual(
            [item["net_profit"] for item in result["positions"]], ["100", "-50", "20"]
        )


if __name__ == "__main__":
    unittest.main()
