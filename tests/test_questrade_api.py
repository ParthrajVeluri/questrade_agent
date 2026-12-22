import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import requests
from dotenv import dotenv_values

from tests.fakes import FakeQuestrade, FakeResponse
from tools import questrade_api, questrade_auth


class QuestradeApiTests(unittest.TestCase):
    def test_symbol_lookup_is_exact_and_case_insensitive(self):
        questrade = FakeQuestrade().install(self)
        self.assertEqual(questrade_api.get_symbol_id(" aapl "), 42)
        self.assertEqual(
            questrade.requests, [("GET", "v1/symbols/search", {"prefix": "aapl"})]
        )
        with self.assertRaisesRegex(LookupError, "No exact"):
            questrade_api.get_symbol_id("AAP")

    def test_dates_without_a_time_cover_the_whole_end_day(self):
        params = questrade_api.time_range_params("2026-12-21", "2026-12-21")
        start = questrade_api.parse_time(params["startTime"])
        end = questrade_api.parse_time(params["endTime"])
        self.assertEqual((end - start).total_seconds(), 24 * 60 * 60 - 1)

    def test_days_before_today_are_supported(self):
        params = questrade_api.time_range_params("-7d", "-0d")
        start = questrade_api.parse_time(params["startTime"]).astimezone()
        end = questrade_api.parse_time(params["endTime"]).astimezone()
        self.assertEqual((end.date() - start.date()).days, 7)
        self.assertEqual(end.date(), date.today())

    def test_times_with_an_offset_are_converted_to_utc(self):
        self.assertEqual(
            questrade_api.time_range_params(
                "2026-12-21T00:00:00-05:00", "2026-12-22T00:00:00Z"
            ),
            {"startTime": "2026-12-21T05:00:00Z", "endTime": "2026-12-22T00:00:00Z"},
        )

    def test_rejects_reversed_and_malformed_times(self):
        with self.assertRaisesRegex(ValueError, "earlier"):
            questrade_api.time_range_params("2026-12-22", "2026-12-20")
        with self.assertRaisesRegex(ValueError, "ISO 8601"):
            questrade_api.time_range_params("last week", "2026-12-20")


class QuestradeAuthTests(unittest.TestCase):
    def test_refreshes_rotated_tokens_and_retries_unauthorized(self):
        token = FakeResponse(
            {
                "access_token": "new-access",
                "refresh_token": "new-refresh",
                "api_server": "https://api.example/",
                "expires_in": 3600,
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            env_file = Path(directory) / ".env"
            env_file.write_text("QUESTRADE_REFRESH_TOKEN=old-refresh\n")
            with (
                patch.object(questrade_auth, "_ENV_FILE", env_file),
                patch.object(questrade_auth, "_token_expires_at", 0),
                patch.dict(os.environ, {"QUESTRADE_REFRESH_TOKEN": "old-refresh"}),
                patch.object(
                    questrade_auth.requests, "get", return_value=token
                ) as token_request,
                patch.object(
                    questrade_auth.requests,
                    "request",
                    side_effect=[FakeResponse(status_code=401), FakeResponse()],
                ) as api_request,
            ):
                questrade_auth.questrade_api_request("GET", "v1/symbols")
            saved = dotenv_values(env_file)

        self.assertEqual(token_request.call_count, 2)
        self.assertEqual(api_request.call_count, 2)
        self.assertEqual(saved["QUESTRADE_ACCESS_TOKEN"], "new-access")
        self.assertEqual(saved["QUESTRADE_REFRESH_TOKEN"], "new-refresh")
        self.assertEqual(saved["QUESTRADE_API_SERVER"], "https://api.example/")

    def test_failed_refresh_does_not_reveal_the_token(self):
        url = "https://login.example/token?refresh_token=top-secret"
        for error in (
            requests.HTTPError(f"400 for {url}", response=FakeResponse({}, 400)),
            requests.ConnectionError(f"Failed: {url}"),
        ):
            with (
                self.subTest(error=type(error).__name__),
                patch.dict(os.environ, {"QUESTRADE_REFRESH_TOKEN": "top-secret"}),
                patch.object(questrade_auth.requests, "get", side_effect=error),
                self.assertRaisesRegex(RuntimeError, "refresh failed") as caught,
            ):
                questrade_auth.refresh_questrade_tokens()
            self.assertNotIn("top-secret", str(caught.exception))
            self.assertIsNone(caught.exception.__cause__)

    def test_http_errors_include_questrade_response_details(self):
        response = FakeResponse({"message": "Trading access denied"}, status_code=403)
        with (
            patch.object(questrade_auth, "_ensure_fresh_token"),
            patch.dict(
                os.environ,
                {
                    "QUESTRADE_ACCESS_TOKEN": "test-access",
                    "QUESTRADE_API_SERVER": "https://api.example/",
                },
            ),
            patch.object(questrade_auth.requests, "request", return_value=response),
            self.assertRaisesRegex(requests.HTTPError, "Trading access denied"),
        ):
            questrade_auth.questrade_api_request("GET", "v1/accounts")


if __name__ == "__main__":
    unittest.main()
