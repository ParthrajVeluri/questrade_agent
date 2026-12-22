import json
import unittest
from unittest.mock import Mock, patch

import requests

from opencode import chat
from opencode.launcher import ORDER_TOOL
from tests.fakes import FakeResponse

ORDER = {"symbol": "AAPL", "quantity": 2, "account": "TFSA"}


def event(kind, session="ses", **data):
    return {"type": kind, "data": {"sessionID": session, **data}}


def text(*pieces):
    return [
        event("session.text.started"),
        *(event("session.text.delta", delta=piece) for piece in pieces),
    ]


def asks(action=ORDER_TOOL, arguments=ORDER):
    return [
        event("session.tool.called", id="call", input=arguments),
        event("permission.asked", id="per", action=action, source={"id": "call"}),
    ]


DONE = [event("session.execution.succeeded")]
SENT = [event("session.tool.success", id="call")]


class FakeServer:
    """Stand in for `requests.Session` and replay one list of events per message."""

    def __init__(self, *turns):
        self.turns = list(turns)
        self.posts = []

    def post(self, url, *, json, timeout):
        self.posts.append((url.split("/api/")[1], json))
        return FakeResponse({"data": {"id": "ses"}})

    def get(self, url, **options):
        return FakeStream(self.turns.pop(0))

    def decisions(self):
        return [body["decision"] for path, body in self.posts if path.endswith("reply")]

    def messages(self):
        return [body["text"] for path, body in self.posts if path.endswith("prompt")]

    def interrupts(self):
        return sum(path.endswith("interrupt") for path, _ in self.posts)


class FakeStream(FakeResponse):
    def __init__(self, events):
        super().__init__()
        self.events = events

    def __enter__(self):
        return self

    def __exit__(self, *details):
        return False

    def iter_lines(self, **options):
        yield ": comment"
        for item in [{"type": "server.connected"}, *self.events]:
            if isinstance(item, Exception):
                raise item
            yield f"data: {json.dumps(item)}"


class ChatTests(unittest.TestCase):
    def chat(self, turns, answers):
        """Run a chat with typed or spoken answers; an exception ends it."""
        self.server = FakeServer(*turns)
        self.written, self.spoken, self.prompts = [], [], []
        remaining = iter(answers)

        def read(prompt):
            self.prompts.append(prompt)
            answer = next(remaining)
            if isinstance(answer, BaseException):
                raise answer
            return answer

        session = chat.OpenCodeSession("http://test", self.server)
        chat.run_chat(session, read, self.written.append, self.spoken.append)

    def output(self):
        return "".join(self.written)

    def test_answers_are_streamed_and_spoken(self):
        self.chat([[*text("Hel", "lo."), *DONE]], ["Hi", "quit"])
        self.assertIn("Hel", self.written)
        self.assertEqual(self.spoken, ["Hello."])
        self.assertEqual(self.server.messages(), ["Hi"])

    def test_tables_are_aligned_on_screen_and_read_by_row(self):
        table = "| Field | Value |\n| --- | --- |\n| Cash | 5 |\n"
        self.chat([[*text(table), *DONE]], ["Cash?", "quit"])
        self.assertNotIn("|", self.output())
        self.assertEqual(self.spoken, ["Cash: 5."])

    def test_events_of_other_sessions_are_ignored(self):
        other = event("session.text.delta", session="other", delta="secret")
        self.chat([[other, *text("Hi."), *DONE]], ["Hi", "quit"])
        self.assertNotIn("secret", self.output())

    def test_spoken_yes_approves_once(self):
        self.chat([[*asks(), *SENT, *text("Done."), *DONE]], ["Buy", "Yes.", "quit"])
        self.assertEqual(self.server.decisions(), ["once"])
        self.assertIn("Nothing is placed until you approve it", self.output())

    def test_order_details_come_from_the_real_arguments(self):
        claim = text("Buying 1 share of MSFT.")
        self.chat([[*claim, *asks(), *DONE]], ["Buy", "no", "quit"])
        question = self.spoken[0]
        self.assertIn("symbol: AAPL.", question)
        self.assertIn("quantity: 2.", question)
        self.assertNotIn("MSFT", question)

    def test_no_and_silence_never_approve(self):
        for answer in ("no", "No.", ""):
            with self.subTest(answer=answer):
                self.chat([[*asks(), *DONE]], ["Buy", answer, "quit"])
                self.assertEqual(self.server.decisions(), ["reject"])
                self.assertEqual(self.spoken[1:], ["Order request cancelled."])

    def test_another_answer_rejects_and_becomes_the_next_message(self):
        for answer in ("make it 3", "yes but 3 shares"):
            with self.subTest(answer=answer):
                turns = [[*asks(), *DONE], [*text("OK."), *DONE]]
                self.chat(turns, ["Buy", answer, "quit"])
                self.assertEqual(self.server.decisions(), ["reject"])
                self.assertEqual(self.server.messages(), ["Buy", answer])

    def test_quitting_during_confirmation_rejects_and_leaves(self):
        self.chat([[*asks(), *DONE]], ["Buy", "quit"])
        self.assertEqual(self.server.decisions(), ["reject"])

    def test_closing_the_terminal_withdraws_the_request(self):
        for error in (EOFError(), KeyboardInterrupt()):
            with self.subTest(error=repr(error)), self.assertRaises(type(error)):
                self.chat([[*asks(), *DONE]], ["Buy", error])
            self.assertEqual(self.server.decisions(), [])
            self.assertEqual(self.server.interrupts(), 1)

    def test_other_tools_and_unknown_arguments_are_rejected_without_asking(self):
        no_arguments = asks()[1:]
        for request in (asks("shell"), asks("questrade_create_flow"), no_arguments):
            with self.subTest(request=request):
                self.chat([[*request, *DONE]], ["Buy", "quit"])
                self.assertEqual(self.server.decisions(), ["reject"])
                self.assertFalse([p for p in self.prompts if "Confirm" in p])

    def test_failed_order_is_not_reported_as_sent(self):
        failed = event("session.tool.failed", id="call", error={})
        self.chat([[*asks(), failed, *DONE]], ["Buy", "yes", "quit"])
        self.assertIn("Check the Questrade app", self.output())
        self.assertNotIn("was sent", self.output())

    def test_problems_are_reported_and_nothing_is_sent_again(self):
        failure = event("session.execution.failed", error={"message": "no model"})
        for turn, message in (
            ([failure], "no model"),
            ([requests.ConnectionError("gone")], "gone"),
            ([], "stopped before"),
        ):
            with self.subTest(message=message):
                self.chat([turn], ["Hi", "quit"])
                self.assertIn(message, self.output())
                self.assertEqual(self.server.messages(), ["Hi"])
                self.assertEqual(self.server.interrupts(), 1)


class WaitForToolsTests(unittest.TestCase):
    def wait(self, *statuses):
        lists = [[{"name": "questrade", "status": {"status": s}}] for s in statuses]
        http = Mock()
        http.get.side_effect = [FakeResponse({"data": item}) for item in [[], *lists]]
        with (
            patch.object(chat.time, "monotonic", side_effect=[0, 1, 2, 99]),
            patch.object(chat.time, "sleep"),
        ):
            chat._wait_for_tools("http://test", http)
        return http.get.call_count

    def test_waits_until_questrade_is_connected(self):
        self.assertEqual(self.wait("pending", "connected"), 3)

    def test_gives_up_with_a_message(self):
        with self.assertRaisesRegex(RuntimeError, "could not connect"):
            self.wait("pending", "failed")


if __name__ == "__main__":
    unittest.main()
