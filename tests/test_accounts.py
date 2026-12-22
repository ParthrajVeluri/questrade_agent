import unittest

from domain.accounts import Account, AccountChoiceNeeded, resolve_account
from tests.fakes import CLOSED_RRSP, MARGIN, MARGIN_2, TFSA

ACCOUNTS = [Account(**item) for item in (TFSA, MARGIN, MARGIN_2, CLOSED_RRSP)]


class ResolveAccountTests(unittest.TestCase):
    def resolve(self, description, accounts=ACCOUNTS, **options):
        return resolve_account(description, accounts, **options).number

    def test_matches_type_number_and_spelled_out_type(self):
        for description in (
            "TFSA",
            "my tfsa account",
            "11111111",
            "TFSA 11111111",
            "tax-free savings account",
            "Tax Free Savings Account",
        ):
            with self.subTest(description=description):
                self.assertEqual(self.resolve(description), "11111111")

    def test_account_types_are_not_limited_to_a_known_list(self):
        accounts = [*ACCOUNTS, Account(number="5", type="LIRA", status="Active")]
        self.assertEqual(self.resolve("my LIRA", accounts), "5")

    def test_uses_the_only_active_account_when_none_is_named(self):
        self.assertEqual(self.resolve(None, [ACCOUNTS[0], ACCOUNTS[3]]), "11111111")

    def test_asks_when_no_account_is_named(self):
        with self.assertRaises(AccountChoiceNeeded) as caught:
            self.resolve(None)
        self.assertEqual(len(caught.exception.choices), 3)
        self.assertIn("1. 11111111 (TFSA)", str(caught.exception))

    def test_ambiguous_type_offers_only_the_matches(self):
        with self.assertRaises(AccountChoiceNeeded) as caught:
            self.resolve("margin")
        self.assertEqual(
            [account.number for account in caught.exception.choices],
            ["22222222", "33333333"],
        )

    def test_current_account_settles_an_ambiguous_or_missing_name(self):
        self.assertEqual(self.resolve("margin", current="33333333"), "33333333")
        self.assertEqual(self.resolve(None, current="33333333"), "33333333")

    def test_named_account_wins_over_the_current_account(self):
        self.assertEqual(self.resolve("TFSA", current="33333333"), "11111111")

    def test_list_number_refers_to_the_accounts_last_offered(self):
        offered = ["22222222", "33333333"]
        self.assertEqual(self.resolve("2", offered=offered), "33333333")
        with self.assertRaises(AccountChoiceNeeded):
            self.resolve("3", offered=offered)

    def test_unknown_or_closed_account_is_never_replaced_silently(self):
        for description in ("RRSP", "RESP", "99999999"):
            with (
                self.subTest(description=description),
                self.assertRaisesRegex(AccountChoiceNeeded, description),
            ):
                self.resolve(description, current="11111111")

    def test_requires_an_active_account(self):
        with self.assertRaisesRegex(LookupError, "No active"):
            self.resolve(None, [ACCOUNTS[3]])


if __name__ == "__main__":
    unittest.main()
