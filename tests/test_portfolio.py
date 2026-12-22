import unittest
from decimal import Decimal

from domain.portfolio import PositionInput, calculate_portfolio_metrics


class PortfolioCalculationTests(unittest.TestCase):
    def test_calculates_unrealized_pnl_allocations_and_concentration(self):
        metrics = calculate_portfolio_metrics(
            [
                PositionInput(
                    symbol="AAPL",
                    currency="usd",
                    market_value="600",
                    cost_basis="500",
                ),
                PositionInput(
                    symbol="MSFT",
                    currency="USD",
                    market_value="200",
                    cost_basis="250",
                ),
            ],
            {"USD": Decimal("1000")},
        )

        portfolio = metrics.portfolios[0]
        self.assertEqual(portfolio.unrealized_pnl, Decimal("50"))
        self.assertEqual(
            [holding.allocation_percent for holding in portfolio.holdings],
            [Decimal("60.0"), Decimal("20.0")],
        )
        self.assertEqual(
            portfolio.largest_position_exposure_percent,
            Decimal("75.00"),
        )
        self.assertEqual(portfolio.concentration_hhi, Decimal("6250.0000"))

    def test_keeps_currency_totals_separate(self):
        metrics = calculate_portfolio_metrics(
            [
                PositionInput(
                    symbol="SHOP",
                    currency="CAD",
                    market_value="100",
                    cost_basis="80",
                ),
                PositionInput(
                    symbol="AAPL",
                    currency="USD",
                    market_value="200",
                    cost_basis="150",
                ),
            ],
            {"CAD": Decimal("500"), "USD": Decimal("1000")},
        )

        self.assertEqual(
            [portfolio.currency for portfolio in metrics.portfolios],
            ["CAD", "USD"],
        )
        self.assertEqual(
            [portfolio.unrealized_pnl for portfolio in metrics.portfolios],
            [Decimal("20"), Decimal("50")],
        )

    def test_requires_equity_for_each_position_currency(self):
        with self.assertRaisesRegex(ValueError, "no positive account equity for USD"):
            calculate_portfolio_metrics(
                [
                    PositionInput(
                        symbol="AAPL",
                        currency="USD",
                        market_value="100",
                        cost_basis="80",
                    )
                ],
                {"CAD": Decimal("500")},
            )

    def test_rejects_non_positive_equity_only_where_positions_are_held(self):
        position = PositionInput(
            symbol="AAPL", currency="USD", market_value="100", cost_basis="80"
        )
        with self.assertRaisesRegex(ValueError, "no positive account equity for USD"):
            calculate_portfolio_metrics([position], {"USD": Decimal("0")})
        metrics = calculate_portfolio_metrics(
            [position], {"USD": Decimal("200"), "CAD": Decimal("0")}
        )
        self.assertEqual(len(metrics.portfolios), 1)


if __name__ == "__main__":
    unittest.main()
