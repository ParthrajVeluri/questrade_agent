"""Fakes shared by the tests. Nothing here reaches Questrade or Ollama."""

import json
from unittest.mock import patch

import requests
from langchain_core.messages import AIMessage

TFSA = {"number": "11111111", "type": "TFSA", "status": "Active"}
MARGIN = {"number": "22222222", "type": "Margin", "status": "Active"}
MARGIN_2 = {"number": "33333333", "type": "Margin", "status": "Active"}
CLOSED_RRSP = {"number": "44444444", "type": "RRSP", "status": "Closed"}


class FakeResponse:
    def __init__(self, payload=None, status_code=200, headers=None):
        self.payload = payload if payload is not None else {}
        self.status_code = status_code
        self.headers = headers or {}
        self.text = json.dumps(self.payload)

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)


class FakeQuestrade:
    """Answer REST requests from a dictionary of path -> payload."""

    def __init__(self, **payloads):
        self.requests = []
        self.payloads = {
            "v1/accounts": {"accounts": [TFSA, MARGIN]},
            "v1/symbols/search": {"symbols": [{"symbol": "AAPL", "symbolId": 42}]},
            "v1/symbols/42": {
                "symbols": [
                    {
                        "symbolId": 42,
                        "currency": "USD",
                        "listingExchange": "NASDAQ",
                        "isTradable": True,
                    }
                ]
            },
            "v1/markets": {
                "markets": [
                    {
                        "name": "NASDAQ",
                        "startTime": "2026-12-21T09:30:00-05:00",
                        "endTime": "2026-12-21T16:00:00-05:00",
                    }
                ]
            },
            "v1/markets/quotes/42": {"quotes": [{"askPrice": 101, "bidPrice": 99}]},
            "v1/time": {"time": "2026-12-21T10:00:00-05:00"},
            "v1/accounts/11111111/balances": {
                "perCurrencyBalances": [
                    {"currency": "USD", "buyingPower": 1000, "totalEquity": 1000},
                    {"currency": "CAD", "buyingPower": 0, "totalEquity": 0},
                ]
            },
            **payloads,
        }

    def __call__(self, method, path, *, params=None, json=None):
        self.requests.append((method, path, params if method == "GET" else json))
        payload = self.payloads[path]
        if isinstance(payload, Exception):
            raise payload
        return FakeResponse(payload)

    def install(self, test):
        """Replace the REST client for the rest of a test."""
        for module in ("questrade_api", "questrade_order"):
            patcher = patch(f"tools.{module}.questrade_api_request", self)
            patcher.start()
            test.addCleanup(patcher.stop)
        return self


class ScriptedChatModel:
    """Return prepared responses and record what the model was given."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.definitions = []
        self.calls = []
        self.calls_with_tools = 0

    def bind_tools(self, definitions):
        self.definitions = definitions
        parent = self

        class Bound:
            def invoke(self, messages):
                parent.calls_with_tools += 1
                return parent.invoke(messages)

        return Bound()

    def invoke(self, messages):
        self.calls.append(messages)
        if not self.responses:
            raise AssertionError("The model was invoked more times than expected.")
        return self.responses.pop(0)


def tool_calls(*calls):
    """Build a model response that requests (name, arguments) tool calls."""
    return AIMessage(
        content="",
        tool_calls=[
            {"name": name, "args": arguments, "id": f"call-{index}"}
            for index, (name, arguments) in enumerate(calls)
        ],
    )
