"""This application's own chat, with voice, on top of an OpenCode server.

OpenCode's screen cannot use the voice code, so this talks to its HTTP interface
instead. The interface is experimental; see `TESTED_VERSION` in launcher.py.
"""

from __future__ import annotations

import json
import queue
import re
import secrets
import subprocess
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress

import requests

from display.console import EXIT_WORDS, NO_WORDS, YES_WORDS, debug, keyword
from display.markdown_table import TableWriter, markdown_table, spoken_text
from opencode.launcher import (
    AGENT,
    MODEL_ID,
    ORDER_TOOL,
    PERMISSIONS,
    SERVER,
    directory,
    environment,
    executable,
)

START_SECONDS = 30
REQUEST_SECONDS = 30
# How long the model may stay silent; a small GPU can need minutes for a long prompt.
SILENCE_SECONDS = 600

_FINISHED = "session.execution."


class OpenCodeSession:
    """One conversation with an OpenCode server."""

    def __init__(self, url: str, http: requests.Session) -> None:
        self._url = url
        self._http = http
        # The rules are sent again here, so they hold even if the settings file did not.
        created = self._post(
            "session",
            {
                "agent": AGENT,
                "model": _model_reference(),
                "permissions": PERMISSIONS,
            },
        )
        self._id = created.json()["data"]["id"]

    def ask(
        self,
        text: str,
        on_text: Callable[[str], None],
        approve: Callable[[Mapping[str, object]], bool],
    ) -> str:
        """Send a message once and return the whole answer.

        `approve` gets the real arguments of an order request and returns whether the
        user agreed to it. Anything else that asks for approval is rejected.
        """
        answer: list[str] = []

        def say(piece: str) -> None:
            answer.append(piece)
            on_text(piece)

        finished = False
        try:
            with self._events() as events:
                self._post(f"session/{self._id}/prompt", {"text": text})
                self._follow(events, say, approve)
            finished = True
        except requests.RequestException as error:
            raise RuntimeError(f"Lost the connection to OpenCode: {error}") from error
        finally:
            if not finished:
                # Also withdraws a request that is still waiting for approval.
                with suppress(requests.RequestException):
                    self._post(f"session/{self._id}/interrupt", None)
        return "".join(answer).strip()

    def _follow(
        self,
        events: Iterator[dict],
        say: Callable[[str], None],
        approve: Callable[[Mapping[str, object]], bool],
    ) -> None:
        """Handle the events of one turn until OpenCode has finished it."""
        calls: dict[str, Mapping[str, object]] = {}
        order_call = None
        wrote = False
        for event in events:
            kind, data = event["type"], event.get("data", {})
            if data.get("sessionID") != self._id:
                continue
            if kind == "session.text.started" and wrote:
                say("\n\n")
            elif kind == "session.text.delta":
                say(data["delta"])
                wrote = True
            elif kind == "session.tool.called":
                calls[data["id"]] = data["input"]
                debug(f"[opencode] tool call {data['input']}")
            elif kind == "permission.asked":
                call = data.get("source", {}).get("id")
                agreed = (
                    data["action"] == ORDER_TOOL
                    and bool(calls.get(call))
                    and approve(calls[call]) is True
                )
                if agreed:
                    order_call = call
                self._post(
                    f"session/{self._id}/permission/{data['id']}/reply",
                    {"decision": "once" if agreed else "reject"},
                )
                debug(f"[opencode] {data['action']}: {'approved' if agreed else 'rejected'}")
            elif kind == "session.tool.success" and data["id"] == order_call:
                say(
                    "\n\nThe request was sent to Questrade. Nothing is placed until you "
                    "approve it in the Questrade app.\n\n"
                )
                wrote = False
            elif kind == "session.tool.failed" and data["id"] == order_call:
                say(
                    "\n\nThe order request failed or its outcome is unknown. Check the "
                    "Questrade app before trying again.\n\n"
                )
                wrote = False
            elif kind == f"{_FINISHED}failed":
                message = data.get("error", {}).get("message", "unknown error")
                raise RuntimeError(f"OpenCode could not answer: {message}")
            elif kind in (f"{_FINISHED}succeeded", f"{_FINISHED}interrupted"):
                return
        raise RuntimeError("OpenCode stopped before it finished the answer.")

    @contextmanager
    def _events(self) -> Iterator[Iterator[dict]]:
        """Subscribe to events, which must start before the message is sent."""
        with self._http.get(
            f"{self._url}/api/event",
            stream=True,
            timeout=(REQUEST_SECONDS, SILENCE_SECONDS),
        ) as response:
            response.raise_for_status()
            response.encoding = "utf-8"
            events = (
                json.loads(line.removeprefix("data:"))
                # Read in tiny pieces; a larger buffer would hold back streamed text.
                for line in response.iter_lines(chunk_size=1, decode_unicode=True)
                if line.startswith("data:")
            )
            for event in events:
                if event["type"] == "server.connected":
                    break
            yield events

    def _post(self, path: str, body: object) -> requests.Response:
        response = self._http.post(
            f"{self._url}/api/{path}", json=body, timeout=REQUEST_SECONDS
        )
        response.raise_for_status()
        return response


def _model_reference() -> dict[str, str]:
    provider, _, model = MODEL_ID.partition("/")
    return {"providerID": provider, "id": model}


@contextmanager
def opencode_session() -> Iterator[OpenCodeSession]:
    """Run a private OpenCode server, reachable only from here, during a chat."""
    password = secrets.token_urlsafe(32)
    process = subprocess.Popen(
        [executable(), "serve", "--hostname", "127.0.0.1", "--port", "0"],
        cwd=directory(),
        env={**environment(), "OPENCODE_PASSWORD": password},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        with requests.Session() as http:
            http.auth = ("opencode", password)
            http.trust_env = False  # Never send the password through a proxy.
            url = _wait_for_url(process)
            _wait_for_tools(url, http)
            yield OpenCodeSession(url, http)
    except requests.RequestException as error:
        raise RuntimeError(f"Cannot talk to OpenCode: {error}") from error
    finally:
        process.terminate()
        try:
            process.wait(10)
        except subprocess.TimeoutExpired:
            process.kill()


def _wait_for_url(process: subprocess.Popen) -> str:
    """Return the address the server prints, and keep reading so it never blocks."""
    found: queue.Queue[str | None] = queue.Queue()

    def read_output() -> None:
        for line in process.stdout:
            if match := re.search(r"http://127\.0\.0\.1:\d+", line):
                found.put(match[0])
        found.put(None)

    threading.Thread(target=read_output, daemon=True).start()
    try:
        url = found.get(timeout=START_SECONDS)
    except queue.Empty:
        url = None
    if url is None:
        raise RuntimeError("OpenCode's server did not start.")
    return url


def _wait_for_tools(url: str, http: requests.Session) -> None:
    """Wait for Questrade's server, or the first message would be sent without tools."""
    deadline = time.monotonic() + START_SECONDS
    while True:
        response = http.get(f"{url}/api/mcp", timeout=REQUEST_SECONDS)
        response.raise_for_status()
        for server in response.json()["data"]:
            if server["name"] == SERVER and server["status"]["status"] == "connected":
                return
        if time.monotonic() >= deadline:
            raise RuntimeError("OpenCode could not connect to Questrade.")
        time.sleep(0.5)


def describe_order(arguments: Mapping[str, object]) -> str:
    """Write the confirmation prompt from the arguments Questrade would receive."""
    rows = [
        (
            name.replace("_", " "),
            value if isinstance(value, str) else json.dumps(value, ensure_ascii=False),
        )
        for name, value in arguments.items()
    ]
    return (
        "Please confirm this LIVE order request:\n\n"
        f"{markdown_table(('Field', 'Value'), rows)}\n\n"
        "This app's order limits do not apply here. After a yes, you still have to "
        "approve the order in the Questrade app."
    )


def run_chat(
    session: OpenCodeSession,
    read: Callable[[str], str],
    write: Callable[[str], None],
    speak: Callable[[str], None],
) -> None:
    """Talk to the user until they quit."""
    next_command: str | None = None

    def approve(arguments: Mapping[str, object]) -> bool:
        """Ask about one order; any answer but a clear yes declines it."""
        nonlocal next_command
        question = describe_order(arguments)
        table = TableWriter(write)
        table.write(f"\n{question}\n")
        table.finish()
        speak(spoken_text(question))
        answer = read("\nConfirm order? (yes/no, or say what to change): ")
        word = keyword(answer)
        if word in YES_WORDS:
            return True
        write("\nOrder request cancelled.\n")
        speak("Order request cancelled.")
        if word not in NO_WORDS:
            next_command = answer  # A change, a new request, or the wish to quit.
        return False

    while True:
        command, next_command = next_command, None
        if command is None:
            command = read("\nAsk a question or enter an order: ")
        if keyword(command) in EXIT_WORDS:
            return
        if not command:
            continue
        write("\n")
        answer = TableWriter(write)
        try:
            try:
                response = session.ask(command, answer.write, approve)
            finally:
                answer.finish()
            write("\n")
            if response:  # Empty when a declined order ended the turn.
                speak(spoken_text(response))
        except RuntimeError as error:
            write(f"\nAn error occurred: {error}\n")
