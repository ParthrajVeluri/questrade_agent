"""Command-line and Python entry points for the Questrade assistant."""

from __future__ import annotations

import string
from collections.abc import Callable
from threading import Thread
from time import perf_counter

from langchain_core.messages import AIMessage, HumanMessage

from agents.markdown_table import TableWriter, spoken_text
from agents.single_agent import build_graph, warm_up
from config import settings
from console import ask, debug, write
from tools.questrade_mcp_client import call_questrade_mcp_tool
from tools.text_to_speech import TTS

__all__ = ["build_graph", "discard_pending_order", "process_command"]

DEFAULT_CONFIG = {"configurable": {"thread_id": "stock-trading-session"}}
EXIT_WORDS = {"quit", "exit"}
YES_WORDS = {"yes", "y"}
NO_WORDS = {"no", "n", ""}


def process_command(
    graph,
    command: str = "",
    confirmed: bool = False,
    *,
    config: dict[str, object] | None = None,
    on_text: Callable[[str], None] | None = None,
) -> dict:
    """Send the user's message, or confirm the prepared order.

    A new message replaces an order that is still waiting for confirmation. The
    result's `response` is the answer and `tables` holds any long lists in full.
    `on_text` receives the answer piece by piece while it is being written.
    """
    if type(confirmed) is not bool:
        raise ValueError("Order confirmation must be a yes/no boolean.")
    if confirmed == bool(command.strip()):
        raise ValueError("Provide either a command or an order confirmation.")
    config = config or DEFAULT_CONFIG

    inputs: dict[str, object] = {"confirmed": confirmed, "accounts": None}
    if command:
        discard_pending_order(graph, config)
        inputs["messages"] = [HumanMessage(content=command)]
    try:
        message_id = None
        for message, _ in graph.stream(inputs, config, stream_mode="messages"):
            if on_text and isinstance(message, AIMessage) and message.text:
                if message_id not in (None, message.id):
                    on_text("\n")
                message_id = message.id
                on_text(message.text)
        return graph.get_state(config).values
    except Exception:
        discard_pending_order(graph, config)
        raise


def discard_pending_order(
    graph,
    config: dict[str, object] | None = None,
    *,
    reply: str | None = None,
) -> bool:
    """Cancel the order awaiting confirmation; return whether there was one.

    `reply` is what the user answered, kept in the conversation history.
    """
    config = config or DEFAULT_CONFIG
    pending = graph.get_state(config).values.get("pending_order")
    if not pending:
        return False

    update: dict[str, object] = {
        "pending_order": None,
        "pending_confirmation": False,
        "confirmed": False,
    }
    if reply is not None:
        update["messages"] = [
            HumanMessage(content=reply or "no"),
            AIMessage(content="Order cancelled."),
        ]
    debug("[order] cancelling the prepared order")
    try:
        call_questrade_mcp_tool(
            "cancel_prepared_equity_order",
            {"confirmation_token": pending["confirmation_token"]},
        )
    finally:
        graph.update_state(config, update)
    return True


def _keyword(text: str) -> str:
    """Normalize a one-word answer; speech recognition adds punctuation."""
    return text.strip().strip(string.punctuation).casefold()


def run_chat(
    graph,
    read: Callable[[str], str],
    write: Callable[[str], None],
    speak: Callable[[str], None],
) -> None:
    """Talk to the user until they quit."""

    def handle(command: str = "", *, confirmed: bool = False) -> dict:
        debug(f"[agent] {'order confirmation' if confirmed else f'command={command!r}'}")
        started = perf_counter()
        write("\n")
        answer = TableWriter(write)
        try:
            result = process_command(graph, command, confirmed, on_text=answer.write)
        finally:
            answer.finish()
        write("\n")
        for table in result.get("tables") or []:
            write(f"\n{table}\n")
        debug(
            f"[agent] finished in {perf_counter() - started:.1f}s; "
            f"{len(result.get('tables') or [])} table(s) printed"
        )
        speak(spoken_text(result["response"]))
        return result

    while True:
        command = read("\nAsk a question or enter an order: ")
        if _keyword(command) in EXIT_WORDS:
            return
        if not command:
            continue
        try:
            result = handle(command)
            while result.get("pending_confirmation"):
                answer = read("\nConfirm order? (yes/no, or say what to change): ")
                keyword = _keyword(answer)
                if keyword in YES_WORDS:
                    result = handle(confirmed=True)
                elif keyword in NO_WORDS | EXIT_WORDS:
                    discard_pending_order(graph, reply=answer)
                    write("\nOrder cancelled.\n")
                    speak("Order cancelled.")
                    if keyword in EXIT_WORDS:
                        return
                    break
                else:
                    write("\nThe previous order proposal was cancelled.\n")
                    result = handle(answer)
        except Exception as error:
            write(f"\nAn error occurred: {error}\n")


def _create_listener():
    """Return a microphone listener, or None to use the keyboard."""
    if not settings.speech_to_text.enabled:
        return None
    try:
        from tools.voice_to_text import VoiceListener

        listener = VoiceListener()
    except Exception as error:
        print(f"Speech-to-text unavailable: {error}\nUsing keyboard input.")
        return None
    print("Speech-to-text enabled.")
    return listener


def get_user_input(prompt: str, listener=None) -> str:
    """Read from the microphone if there is one, otherwise from the keyboard."""
    if listener is not None:
        print(prompt)
        try:
            if spoken := listener.listen_until_silence().strip():
                return spoken
            print("No speech was recognized.")
        except Exception as error:
            print(f"\nSpeech recognition unavailable: {error}")
    return ask(prompt)


def _warm_up_quietly() -> None:
    """Prepare the model; a real request will report any problem."""
    try:
        warm_up()
    except Exception as error:
        debug(f"[warm-up] failed: {error}")


def main() -> None:
    """Run the interactive assistant."""
    model = settings.model
    debug(f"[config] model={model.name} context={model.context_tokens} tokens")
    graph = build_graph()
    Thread(target=_warm_up_quietly, daemon=True).start()
    tts = TTS()
    listener = _create_listener()

    print("\nQuestrade Assistant")
    print("Chat naturally, ask about Questrade, request analysis, or enter an order.")
    print("Enter 'quit' or 'exit' to close the assistant.")
    try:
        run_chat(graph, lambda prompt: get_user_input(prompt, listener), write, tts.speak)
    except (EOFError, KeyboardInterrupt):
        discard_pending_order(graph)
    print("\nClosing Questrade assistant.")


if __name__ == "__main__":
    main()
