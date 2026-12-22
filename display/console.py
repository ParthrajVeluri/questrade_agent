"""Terminal output that keeps debug messages out of partly written lines."""

from __future__ import annotations

import string
import sys
import threading

from config import settings

EXIT_WORDS = {"quit", "exit"}
YES_WORDS = {"yes", "y"}
NO_WORDS = {"no", "n", ""}

_lock = threading.Lock()
_line_is_open = False


def write(text: str) -> None:
    """Print part of an answer without adding a line break."""
    global _line_is_open
    if not text:
        return
    with _lock:
        print(text, end="", flush=True)
        _line_is_open = not text.endswith("\n")


def ask(prompt: str) -> str:
    """Read a line from the keyboard."""
    global _line_is_open
    _line_is_open = True
    try:
        return input(prompt).strip()
    finally:
        _line_is_open = False


def keyword(text: str) -> str:
    """Normalize a one-word answer; speech recognition adds punctuation."""
    return text.strip().strip(string.punctuation).casefold()


def debug(message: str) -> None:
    """Report a step when `debug` is on in `.config`.

    Uses stderr because the standalone MCP server's stdout carries its protocol.
    """
    global _line_is_open
    if not settings.debug:
        return
    with _lock:
        start = "\n" if _line_is_open else ""
        print(f"{start}[DEBUG] {message}", file=sys.stderr, flush=True)
        _line_is_open = False
