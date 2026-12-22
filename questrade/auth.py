"""Authentication and HTTP helpers for the Questrade REST API."""

import math
import os
import threading
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from dotenv import load_dotenv, set_key

from config import settings
from display.console import debug


_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
_TOKEN_URL = "https://login.questrade.com/oauth2/token"
_TOKEN_REFRESH_BUFFER_SECONDS = 60
_REQUEST_TIMEOUT_SECONDS = settings.questrade.request_timeout_seconds
# Well below Questrade's limits, which are about 20 to 30 requests per second.
_MAX_REQUESTS_PER_SECOND = 10
_MAX_RETRIES = 3
# Questrade's servers were busy or too slow; a lookup may work a moment later.
_TEMPORARY_ERRORS = {502, 503, 504}
_FIRST_RETRY_DELAY_SECONDS = 2
_MAX_RATE_LIMIT_WAIT_SECONDS = 60
_rate_lock = threading.Lock()
_next_request_at = 0.0
_token_lock = threading.RLock()
_token_expires_at = 0.0

load_dotenv(_ENV_FILE)


def refresh_questrade_tokens() -> None:
    """Refresh Questrade credentials and persist the rotated values to .env."""
    global _token_expires_at

    with _token_lock:
        refresh_token = os.getenv("QUESTRADE_REFRESH_TOKEN")
        if not refresh_token:
            raise RuntimeError("QUESTRADE_REFRESH_TOKEN is not configured.")

        try:
            response = requests.get(
                _TOKEN_URL,
                params={
                    "grant_type": "refresh_token",
                    "refresh_token": refresh_token,
                },
                timeout=_REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
        except requests.RequestException as error:
            # The original message contains the URL, which includes the token.
            reason = (
                f"HTTP {error.response.status_code}"
                if error.response is not None
                else type(error).__name__
            )
            raise RuntimeError(
                f"Questrade token refresh failed ({reason}). If this continues, "
                "authorize the application again and update .env."
            ) from None
        token_data = response.json()

        if not isinstance(token_data, dict):
            raise ValueError("Questrade returned an invalid token response.")
        access_token = token_data.get("access_token")
        new_refresh_token = token_data.get("refresh_token")
        api_server = token_data.get("api_server")
        expires_in = token_data.get("expires_in")
        if (
            not all(
                isinstance(value, str) and value
                for value in (access_token, new_refresh_token, api_server)
            )
            or not isinstance(expires_in, (int, float))
            or isinstance(expires_in, bool)
            or not math.isfinite(expires_in)
            or expires_in <= 0
        ):
            raise ValueError("Questrade returned an incomplete token response.")

        for key, value in (
            ("QUESTRADE_ACCESS_TOKEN", access_token),
            ("QUESTRADE_REFRESH_TOKEN", new_refresh_token),
            ("QUESTRADE_API_SERVER", api_server),
        ):
            set_key(str(_ENV_FILE), key, str(value), quote_mode="always")
            os.environ[key] = str(value)

        _token_expires_at = time.monotonic() + max(
            0, expires_in - _TOKEN_REFRESH_BUFFER_SECONDS
        )
        debug(f"[auth] refreshed Questrade tokens; valid for {expires_in:.0f}s")


def _ensure_fresh_token() -> None:
    with _token_lock:
        if time.monotonic() >= _token_expires_at:
            refresh_questrade_tokens()


def _wait_for_turn() -> None:
    """Space out requests from all threads to stay below the rate limit."""
    global _next_request_at
    while True:
        with _rate_lock:
            now = time.monotonic()
            if now >= _next_request_at:
                _next_request_at = now + 1 / _MAX_REQUESTS_PER_SECOND
                return
            delay = _next_request_at - now
        time.sleep(delay)


def _pause_requests(response: requests.Response) -> bool:
    """Hold back all requests until the limit resets, unless that takes too long."""
    global _next_request_at
    try:
        delay = float(response.headers["X-RateLimit-Reset"]) - time.time()
    except (KeyError, ValueError):
        delay = 1.0
    if not delay <= _MAX_RATE_LIMIT_WAIT_SECONDS:
        return False
    delay = max(delay, 1.0)
    debug(f"[http] rate limit reached; pausing for {delay:.0f}s")
    with _rate_lock:
        _next_request_at = max(_next_request_at, time.monotonic() + delay)
    return True


def _back_off(path: str, reason: str, retries: int) -> None:
    """Wait before repeating a lookup, longer each time."""
    delay = _FIRST_RETRY_DELAY_SECONDS * 2**retries
    debug(f"[http] {path} failed ({reason}); trying again in {delay}s")
    time.sleep(delay)


def _raise_for_status(response: requests.Response) -> None:
    try:
        response.raise_for_status()
    except requests.HTTPError as error:
        detail = response.text.strip()
        if detail:
            raise requests.HTTPError(
                f"{error}. Questrade response: {detail[:1000]}",
                response=response,
            ) from error
        raise


def questrade_api_request(
    method: str,
    path: str,
    *,
    params: dict[str, str] | None = None,
    json: dict[str, object] | None = None,
) -> requests.Response:
    """Make an authenticated API request within Questrade's rate limit.

    Refreshes the token and retries once on 401. Waits and retries when rate limited
    or when Questrade is temporarily unavailable, but only for GET: an order is never
    sent again automatically.
    """
    _ensure_fresh_token()

    refreshed = False
    retries = 0
    while True:
        _wait_for_turn()
        access_token = os.getenv("QUESTRADE_ACCESS_TOKEN")
        api_server = os.getenv("QUESTRADE_API_SERVER")
        if not access_token or not api_server:
            raise RuntimeError(
                "QUESTRADE_ACCESS_TOKEN and QUESTRADE_API_SERVER must be configured."
            )

        url = urljoin(f"{api_server.rstrip('/')}/", path.lstrip("/"))
        started = time.monotonic()
        can_retry = method == "GET" and retries < _MAX_RETRIES
        try:
            response = requests.request(
                method,
                url,
                params=params,
                json=json,
                headers={"Authorization": f"Bearer {access_token}"},
                timeout=_REQUEST_TIMEOUT_SECONDS,
            )
        except (requests.Timeout, requests.ConnectionError) as error:
            if not can_retry:
                raise
            _back_off(path, type(error).__name__, retries)
            retries += 1
            continue
        debug(
            f"[http] {method} {path}{f' {params}' if params else ''} -> "
            f"{response.status_code} in {time.monotonic() - started:.2f}s"
        )
        if response.status_code == 401 and not refreshed:
            refreshed = True
            with _token_lock:
                if os.getenv("QUESTRADE_ACCESS_TOKEN") == access_token:
                    refresh_questrade_tokens()
            continue
        if can_retry and response.status_code in _TEMPORARY_ERRORS:
            _back_off(path, f"HTTP {response.status_code}", retries)
            retries += 1
            continue
        if can_retry and response.status_code == 429 and _pause_requests(response):
            retries += 1
            continue
        _raise_for_status(response)
        return response
