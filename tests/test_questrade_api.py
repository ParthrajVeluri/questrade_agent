import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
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


class RateLimitTests(unittest.TestCase):
    def setUp(self):
        # A fake clock: sleeping only moves the time forward.
        self.now = 1000.0
        self.sent = []
        self.responses = []
        environment = {
            "QUESTRADE_ACCESS_TOKEN": "test-access",
            "QUESTRADE_API_SERVER": "https://api.example/",
        }
        for patcher in (
            patch.object(questrade_auth, "_ensure_fresh_token"),
            patch.object(questrade_auth, "_next_request_at", 0.0),
            patch.dict(os.environ, environment),
            patch.object(questrade_auth.requests, "request", self.send),
            patch.object(questrade_auth.time, "monotonic", lambda: self.now),
            patch.object(questrade_auth.time, "time", lambda: self.now),
            patch.object(questrade_auth.time, "sleep", self.sleep),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def sleep(self, seconds):
        self.now += seconds

    def send(self, *args, **kwargs):
        self.sent.append(self.now)
        response = self.responses.pop(0) if self.responses else FakeResponse()
        if isinstance(response, Exception):
            raise response
        return response

    def limited(self, seconds):
        headers = {"X-RateLimit-Reset": str(self.now + seconds)}
        return FakeResponse(status_code=429, headers=headers)

    def test_requests_are_spaced_out(self):
        for _ in range(30):
            questrade_auth.questrade_api_request("GET", "v1/time")
        shortest = 1 / questrade_auth._MAX_REQUESTS_PER_SECOND
        gaps = [later - sooner for sooner, later in zip(self.sent, self.sent[1:])]
        self.assertGreaterEqual(min(gaps), shortest - 1e-6)

    def test_lookups_wait_for_the_limit_to_reset(self):
        self.responses = [self.limited(20)]
        questrade_auth.questrade_api_request("GET", "v1/time")
        self.assertGreaterEqual(self.sent[1] - self.sent[0], 20)

    def test_gives_up_when_the_limit_persists_or_resets_too_late(self):
        retries = questrade_auth._MAX_RETRIES
        for seconds, expected in ((1, retries + 1), (3600, 1)):
            with self.subTest(seconds=seconds):
                self.sent = []
                self.responses = [self.limited(seconds) for _ in range(retries + 1)]
                with self.assertRaisesRegex(requests.HTTPError, "429"):
                    questrade_auth.questrade_api_request("GET", "v1/time")
                self.assertEqual(len(self.sent), expected)

    def test_lookups_recover_from_temporary_failures(self):
        self.responses = [
            FakeResponse(status_code=504),
            requests.ReadTimeout("slow"),
            requests.ConnectionError("reset"),
        ]
        response = questrade_auth.questrade_api_request("GET", "v1/time")
        self.assertEqual(response.status_code, 200)
        gaps = [later - sooner for sooner, later in zip(self.sent, self.sent[1:])]
        self.assertEqual(len(gaps), 3)
        self.assertEqual(gaps, sorted(set(gaps)))  # Each wait is longer.

    def test_gives_up_when_questrade_stays_unavailable(self):
        attempts = questrade_auth._MAX_RETRIES + 1
        self.responses = [FakeResponse(status_code=504) for _ in range(attempts)]
        with self.assertRaisesRegex(requests.HTTPError, "504"):
            questrade_auth.questrade_api_request("GET", "v1/time")
        self.assertEqual(len(self.sent), attempts)

    def test_orders_are_never_sent_again(self):
        for failure in (
            self.limited(1),
            FakeResponse(status_code=504),
            requests.ReadTimeout("slow"),
            requests.ConnectionError("reset"),
        ):
            with self.subTest(failure=repr(failure)):
                self.sent = []
                self.responses = [failure]
                with self.assertRaises(requests.RequestException):
                    questrade_auth.questrade_api_request("POST", "v1/orders", json={})
                self.assertEqual(len(self.sent), 1)


class ParallelRateLimitTests(unittest.TestCase):
    def test_threads_share_one_limit(self):
        with patch.object(questrade_auth, "_next_request_at", 0.0):
            started = questrade_auth.time.monotonic()
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(lambda _: questrade_auth._wait_for_turn(), range(8)))
            elapsed = questrade_auth.time.monotonic() - started
        self.assertGreaterEqual(
            elapsed, 7 / questrade_auth._MAX_REQUESTS_PER_SECOND - 0.01
        )


if __name__ == "__main__":
    unittest.main()
