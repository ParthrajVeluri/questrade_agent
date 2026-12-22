"""Read-only Questrade REST lookups with validated responses.

Failures are raised as `requests.RequestException`, `LookupError`, `ValueError`,
or `RuntimeError`; the MCP server turns them into tool errors.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal, DecimalException
from urllib.parse import quote

from tools.questrade_auth import questrade_api_request

# Questrade limits how many days one activities request may cover.
ACTIVITY_WINDOW_DAYS = 30
# Questrade does not say when an account was opened, so its history is taken to
# start where this many windows in a row (about two years) are empty.
EMPTY_WINDOWS_BEFORE_HISTORY = 24
MAX_ACTIVITY_WINDOWS = 400
# Requests in progress at once; questrade_auth limits how many start per second.
# With 8, Questrade's servers sometimes timed out.
PARALLEL_ACTIVITY_REQUESTS = 4


def get_object(path: str, params: dict[str, str] | None = None) -> dict[str, object]:
    """GET a REST path that must return a JSON object."""
    payload = questrade_api_request("GET", path, params=params).json()
    if not isinstance(payload, dict):
        raise ValueError("Questrade returned an invalid data response.")
    return payload


def get_records(
    path: str,
    collection: str,
    params: dict[str, str] | None = None,
) -> list[dict[str, object]]:
    """GET a REST path and return the list of records stored under one key."""
    records = get_object(path, params).get(collection)
    if not isinstance(records, list) or not all(
        isinstance(record, dict) for record in records
    ):
        raise ValueError(f"Questrade returned an invalid {collection} response.")
    return records


def _get_single_record(path: str, collection: str) -> dict[str, object]:
    records = get_records(path, collection)
    if len(records) != 1:
        raise ValueError(f"Questrade returned an invalid {collection} response.")
    return records[0]


def to_decimal(value: object, description: str) -> Decimal:
    """Convert an API amount to a finite Decimal."""
    try:
        if isinstance(value, bool):
            raise TypeError
        amount = Decimal(str(value))
    except (DecimalException, TypeError) as error:
        raise ValueError(f"Questrade returned invalid {description}.") from error
    if not amount.is_finite():
        raise ValueError(f"Questrade returned invalid {description}.")
    return amount


# Accounts


def account_path(account_number: str, resource: str) -> str:
    """Build the REST path of a resource belonging to one account."""
    account_number = account_number.strip()
    if not account_number:
        raise ValueError("A Questrade account number is required.")
    return f"v1/accounts/{quote(account_number, safe='')}/{resource}"


def get_accounts() -> list[dict[str, object]]:
    """Return every account authorized for the current credentials."""
    accounts = get_records("v1/accounts", "accounts")
    for account in accounts:
        if not all(isinstance(account.get(key), str) for key in ("number", "status")):
            raise ValueError("Questrade returned an invalid account record.")
    return accounts


def get_buying_power(account_number: str, currency: str) -> Decimal:
    """Return an account's buying power in one currency."""
    balances = get_records(
        account_path(account_number, "balances"), "perCurrencyBalances"
    )
    for balance in balances:
        if str(balance.get("currency")).casefold() == currency.casefold():
            return to_decimal(balance.get("buyingPower"), f"{currency} buying power")
    raise LookupError(f"Questrade omitted {currency} buying power for this account.")


def get_all_activities(account_number: str) -> list[dict[str, object]]:
    """Return an account's whole activity history, one request per window."""
    path = account_path(account_number, "activities")
    today = date.today()

    def fetch(window: int) -> list[dict[str, object]]:
        end = today - timedelta(days=window * ACTIVITY_WINDOW_DAYS)
        start = end - timedelta(days=ACTIVITY_WINDOW_DAYS - 1)
        return get_records(
            path, "activities", time_range_params(start.isoformat(), end.isoformat())
        )

    def newest_first() -> Iterable[list[dict[str, object]]]:
        with ThreadPoolExecutor(PARALLEL_ACTIVITY_REQUESTS) as pool:
            for first in range(0, MAX_ACTIVITY_WINDOWS, PARALLEL_ACTIVITY_REQUESTS):
                yield from pool.map(
                    fetch, range(first, first + PARALLEL_ACTIVITY_REQUESTS)
                )

    found: Counter[str] = Counter()
    empty = 0
    for records in newest_first():
        # Windows may overlap by a day because of time zones. Identical records in one
        # window are separate events; the same ones in two windows are not, and the
        # union keeps the larger count.
        found |= Counter(json.dumps(record, sort_keys=True) for record in records)
        empty = 0 if records else empty + 1
        if empty == EMPTY_WINDOWS_BEFORE_HISTORY:
            return [json.loads(record) for record in found.elements()]
    raise RuntimeError("The account's activity history is too long to retrieve.")


# Symbols and prices


def get_symbol_id(ticker: str) -> int:
    """Return the symbol ID of an exact, case-insensitive ticker match."""
    ticker = ticker.strip()
    if not ticker:
        raise ValueError("Ticker must not be empty.")

    payload = get_object("v1/symbols/search", {"prefix": ticker})
    # Questrade documents the key as "symbol" but returns "symbols".
    matches = payload.get("symbols", payload.get("symbol"))
    if not isinstance(matches, list):
        raise ValueError("Questrade returned an invalid symbols response.")

    for match in matches:
        if (
            isinstance(match, dict)
            and str(match.get("symbol")).casefold() == ticker.casefold()
        ):
            symbol_id = match.get("symbolId")
            if type(symbol_id) is not int:
                raise ValueError(
                    f"Questrade returned an invalid symbol ID for {ticker}."
                )
            return symbol_id
    raise LookupError(
        f"No exact Questrade symbol match found for {ticker}. "
        "Use search_symbols to find the ticker from a company name."
    )


def get_symbol(symbol_id: int) -> dict[str, object]:
    """Return the details of one symbol."""
    return _get_single_record(f"v1/symbols/{symbol_id}", "symbols")


def get_symbol_currencies(symbol_ids: Iterable[int]) -> dict[int, str]:
    """Return the trading currency of each symbol ID."""
    ids = ",".join(str(symbol_id) for symbol_id in sorted(set(symbol_ids)))
    if not ids:
        return {}
    return {
        symbol["symbolId"]: symbol["currency"]
        for symbol in get_records("v1/symbols", "symbols", {"ids": ids})
    }


def get_quote_price(symbol_id: int, field: str) -> Decimal:
    """Return one positive price field from a symbol's current quote."""
    price = to_decimal(
        _get_single_record(f"v1/markets/quotes/{symbol_id}", "quotes").get(field),
        field,
    )
    if price <= 0:
        raise ValueError(f"Questrade returned no positive {field}.")
    return price


# Time


def parse_time(value: str, *, end_of_day: bool = False) -> datetime:
    """Parse an ISO 8601 time, or days before today such as "-7d".

    Values without an offset are local time. With `end_of_day`, a date without a
    time means the end of that date.
    """
    value = value.strip()
    if days_ago := re.fullmatch(r"-(\d{1,5})d", value):
        value = (date.today() - timedelta(days=int(days_ago[1]))).isoformat()
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise ValueError(
            "Times must be ISO 8601, for example 2025-01-31, or days before "
            "today, for example -7d."
        ) from error
    is_date_only = len(value) <= len("2025-01-31") and parsed.time() == time.min
    if end_of_day and is_date_only:
        parsed += timedelta(days=1, seconds=-1)
    return parsed.astimezone(timezone.utc)


def time_range_params(start_time: str, end_time: str) -> dict[str, str]:
    """Build Questrade's startTime/endTime query parameters."""
    start, end = parse_time(start_time), parse_time(end_time, end_of_day=True)
    if start >= end:
        raise ValueError("The start time must be earlier than the end time.")
    return {
        name: value.isoformat(timespec="seconds").replace("+00:00", "Z")
        for name, value in (("startTime", start), ("endTime", end))
    }


def is_market_open(exchange: str) -> bool:
    """Compare Questrade's server time with an exchange's session hours."""
    for market in get_records("v1/markets", "markets"):
        if str(market.get("name")).casefold() == exchange.casefold():
            break
    else:
        raise LookupError(f"Questrade did not return market hours for {exchange}.")

    timestamps = (
        get_object("v1/time").get("time"),
        market.get("startTime"),
        market.get("endTime"),
    )
    if not all(isinstance(value, str) for value in timestamps):
        raise ValueError("Questrade omitted market-session timestamps.")
    now, start, end = (parse_time(value) for value in timestamps)
    if start >= end:
        raise ValueError("Questrade returned an invalid market session.")
    return start <= now < end
