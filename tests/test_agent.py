import json
import unittest
from datetime import datetime
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import (
    _warm_up_quietly,
    discard_pending_order,
    process_command,
    run_chat,
)
from agents.single_agent import (
    EXPIRED_RESULT,
    HISTORY_TURNS,
    MAX_TOOL_CALLS,
    RESULT_CHARACTERS_PER_TURN,
    _describe_order,
    build_graph,
    model_context,
)
from agents.toolset import MAX_ROWS_WRITTEN_BY_MODEL, present_result
from config import settings
from tests.fakes import (
    CLOSED_RRSP,
    MARGIN,
    MARGIN_2,
    TFSA,
    ScriptedChatModel,
    tool_calls,
)


def tool(name, *arguments, required=None, read_only=True, is_lookup=False):
    return {
        "name": name,
        "description": f"Run {name}.",
        "input_schema": {
            "type": "object",
            "properties": {argument: {"type": "string"} for argument in arguments},
            "required": list(arguments if required is None else required),
        },
        "read_only": read_only,
        "is_lookup": is_lookup,
    }


CATALOG = [
    tool("list_accounts"),
    tool("get_account_balances", "account_number"),
    tool("get_account_executions", "account_number", "start_time", "end_time"),
    tool("get_market_quote", "ticker"),
    tool("search_symbols", "prefix", is_lookup=True),
    tool("preview_order", "account_number", "symbol", "quantity", read_only=False),
    tool("execute_order", "confirmation_token", read_only=False),
    tool("cancel_prepared_equity_order", "confirmation_token", read_only=False),
]


class AgentTestCase(unittest.TestCase):
    """Run the real graph with a scripted model and a fake MCP server."""

    def setUp(self):
        self.accounts = [TFSA, MARGIN, MARGIN_2, CLOSED_RRSP]
        self.mcp_calls = []
        self.account_requests = 0
        self.results = {"execute_order": {"order": {"orderId": 8675309}}}
        for target, fake in (
            ("agents.toolset.list_questrade_mcp_tools", lambda: CATALOG),
            ("agents.toolset.call_questrade_mcp_tool", self.call_mcp),
            ("agents.single_agent.call_questrade_mcp_tool", self.call_mcp),
            ("agent.call_questrade_mcp_tool", self.call_mcp),
        ):
            patcher = patch(target, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def call_mcp(self, name, arguments=None):
        if name == "list_accounts":
            self.account_requests += 1
            return {"accounts": self.accounts}
        self.mcp_calls.append((name, arguments))
        if name == "preview_order":
            return {
                "confirmation_token": f"secret-token-{len(self.mcp_calls)}",
                "idempotency_key": "secret-key",
                "order": {
                    "account_number": arguments["account_number"],
                    "side": "buy",
                    "symbol": arguments["symbol"],
                    "quantity": arguments["quantity"],
                    "order_type": "limit",
                    "limit_price": "200",
                    "currency": "USD",
                    "estimated_notional": "400",
                    "market_session": "closed",
                },
            }
        result = self.results.get(name, {})
        if isinstance(result, Exception):
            raise result
        return result

    def called(self):
        return [name for name, _ in self.mcp_calls]

    def start(self, *responses, account_id=None):
        self.model = ScriptedChatModel(*responses)
        self.graph = build_graph(account_id, chat_model=self.model)

    def say(self, text):
        return process_command(self.graph, text)


class ConversationTests(AgentTestCase):
    def test_general_conversation_does_not_call_questrade(self):
        self.start(AIMessage(content="Hello!"))
        self.assertEqual(self.say("Hi")["response"], "Hello!")
        self.assertEqual(self.mcp_calls, [])

    def test_model_is_told_todays_date(self):
        self.start(AIMessage(content="Hello!"))
        self.say("Hi")
        self.assertIn(f"{datetime.now():%Y-%m-%d}", self.model.calls[0][0].content)

    def test_model_sees_read_only_tools_and_preview_without_account_numbers(self):
        self.start()
        functions = {
            item["function"]["name"]: item["function"]["parameters"]
            for item in self.model.definitions
        }
        self.assertEqual(
            set(functions),
            {
                "list_accounts",
                "get_account_balances",
                "get_account_executions",
                "get_market_quote",
                "search_symbols",
                "preview_order",
            },
        )
        balances = functions["get_account_balances"]
        self.assertEqual(set(balances["properties"]), {"account"})
        self.assertEqual(balances.get("required", []), [])

    def test_model_cannot_execute_orders_by_naming_the_tool(self):
        self.start(
            tool_calls(("execute_order", {"confirmation_token": "guess"})),
            AIMessage(content="I can't do that."),
        )
        self.say("Execute it")
        self.assertEqual(self.mcp_calls, [])

    def test_missing_arguments_are_requested_instead_of_invented(self):
        self.start(
            tool_calls(("get_account_executions", {"account": "TFSA"})),
            AIMessage(content="What date range?"),
        )
        self.assertEqual(self.say("Show executions")["response"], "What date range?")
        self.assertIn("start_time, end_time", self.model.calls[-1][-1].content)
        self.assertEqual(self.mcp_calls, [])

    def test_tool_errors_are_explained_to_the_model(self):
        self.results["get_market_quote"] = RuntimeError("Questrade unavailable")
        self.start(
            tool_calls(("get_market_quote", {"ticker": "AAPL"})),
            AIMessage(content="Questrade is down."),
        )
        self.assertEqual(self.say("Quote AAPL")["response"], "Questrade is down.")
        self.assertIn("Questrade unavailable", self.model.calls[-1][-1].content)

    def test_answers_without_tools_once_the_call_limit_is_reached(self):
        quotes = [
            tool_calls(("get_market_quote", {"ticker": "AAPL"}))
            for _ in range(MAX_TOOL_CALLS)
        ]
        self.start(*quotes, AIMessage(content="Here is what I found."))
        result = self.say("Keep looking")
        self.assertEqual(result["response"], "Here is what I found.")
        self.assertEqual(self.model.calls_with_tools, MAX_TOOL_CALLS)

    def test_empty_model_answers_are_replaced(self):
        self.start(AIMessage(content=""))
        self.assertIn("rephrase", self.say("???")["response"])

    def test_earlier_turns_keep_tool_calls_but_not_their_results(self):
        history = [
            HumanMessage(content="Cash in my TFSA?"),
            tool_calls(("get_account_balances", {})),
            ToolMessage(content="bulky", tool_call_id="call-0"),
            AIMessage(content="You have $5."),
            HumanMessage(content="And my margin account?"),
        ]
        self.assertEqual(
            [message.content for message in model_context(history)],
            [
                "Cash in my TFSA?",
                "",
                EXPIRED_RESULT,
                "You have $5.",
                "And my margin account?",
            ],
        )
        self.assertTrue(model_context(history)[1].tool_calls)
        self.assertEqual(history[2].content, "bulky")

    def test_only_recent_whole_turns_are_kept(self):
        history = [
            message
            for turn in range(HISTORY_TURNS + 3)
            for message in (HumanMessage(content=str(turn)), AIMessage(content="ok"))
        ]
        kept = model_context(history)
        self.assertEqual(kept[0].content, "2")
        self.assertEqual(len(kept), 2 * (HISTORY_TURNS + 1))

    def list_quotes(self, count, *extra_responses):
        self.results["get_market_quote"] = {
            "quotes": [{"id": f"quote-{index}"} for index in range(count)]
        }
        self.start(
            *extra_responses,
            tool_calls(("get_market_quote", {"ticker": "AAPL"})),
            AIMessage(content="Done."),
            AIMessage(content="You're welcome."),
        )
        return self.say("List the quotes")

    def test_long_lists_are_returned_in_full_outside_the_conversation(self):
        result = self.list_quotes(2000)
        (table,) = result["tables"]
        for index in range(2000):
            self.assertRegex(table, rf"quote-{index}\b")
        seen_by_model = self.model.calls[-1][-1].content
        self.assertLess(len(seen_by_model), RESULT_CHARACTERS_PER_TURN + 500)
        self.assertIn("of 2000 rows", seen_by_model)
        self.assertIn("never write it again", seen_by_model)
        self.assertEqual(self.say("Thanks")["tables"], [])

    def test_short_lists_are_left_to_the_model(self):
        self.assertEqual(self.list_quotes(MAX_ROWS_WRITTEN_BY_MODEL)["tables"], [])
        self.assertNotIn("never write it again", self.model.calls[-1][-1].content)

    def test_lookup_tables_are_shown_only_when_nothing_followed_them(self):
        matches = {"symbols": [{"symbol": f"A{index}"} for index in range(20)]}
        self.results["search_symbols"] = matches
        search = tool_calls(("search_symbols", {"prefix": "A"}))
        self.assertEqual(self.list_quotes(1, search)["tables"], [])
        self.start(search, AIMessage(content="Found 20."))
        self.assertEqual(len(self.say("Find symbols starting with A")["tables"]), 1)

    def test_oversized_text_is_cut_off_visibly(self):
        text, tables = present_result({"text": "x" * 5000}, None, 1000)
        self.assertLessEqual(text.count("x"), 1000)
        self.assertIn("cut off", text)
        self.assertEqual(tables, [])


class AccountTests(AgentTestCase):
    def test_named_account_is_resolved_and_labelled(self):
        self.results["get_account_balances"] = {"cash": 5}
        self.start(
            tool_calls(("get_account_balances", {"account": "my TFSA"})),
            AIMessage(content="You have $5."),
        )
        self.say("Cash in my TFSA?")
        self.assertEqual(
            self.mcp_calls, [("get_account_balances", {"account_number": "11111111"})]
        )
        self.assertEqual(
            json.loads(self.model.calls[-1][-1].content.splitlines()[0]),
            {"account": "11111111 (TFSA)", "cash": 5},
        )

    def test_several_accounts_can_be_read_in_one_request(self):
        self.start(
            tool_calls(
                ("get_account_balances", {"account": "TFSA"}),
                ("get_account_balances", {"account": "22222222"}),
            ),
            AIMessage(content="Compared."),
        )
        self.say("Compare my TFSA with 22222222")
        self.assertEqual(
            [arguments["account_number"] for _, arguments in self.mcp_calls],
            ["11111111", "22222222"],
        )
        self.assertEqual(self.account_requests, 1)

    def test_accounts_are_fetched_once_per_turn(self):
        def balances(account):
            return tool_calls(("get_account_balances", {"account": account}))

        self.start(
            balances("TFSA"),
            balances("22222222"),
            AIMessage(content="Compared."),
            balances("TFSA"),
            AIMessage(content="Done."),
        )
        self.say("Compare my TFSA with 22222222")
        self.assertEqual(self.account_requests, 1)
        self.say("TFSA again")
        self.assertEqual(self.account_requests, 2)

    def test_ambiguous_account_is_asked_for_and_then_used(self):
        self.start(
            tool_calls(("get_account_balances", {"account": "margin"})),
            tool_calls(("get_account_balances", {"account": "2"})),
            AIMessage(content="You have $5."),
        )
        question = self.say("Cash in my margin account?")["response"]
        self.assertIn("| 1 | 22222222 | Margin |\n| 2 | 33333333 | Margin |", question)
        self.assertEqual(self.mcp_calls, [])

        self.assertEqual(self.say("2")["response"], "You have $5.")
        self.assertEqual(
            self.mcp_calls, [("get_account_balances", {"account_number": "33333333"})]
        )

    def test_default_account_is_used_when_none_is_named(self):
        self.start(
            tool_calls(("get_account_balances", {})),
            AIMessage(content="Done."),
            account_id="22222222",
        )
        self.say("What is my cash balance?")
        self.assertEqual(self.mcp_calls[0][1], {"account_number": "22222222"})


class OrderTests(AgentTestCase):
    def preview(self, quantity=2, account="TFSA"):
        return tool_calls(
            (
                "preview_order",
                {"account": account, "symbol": "AAPL", "quantity": quantity},
            )
        )

    def test_preview_waits_for_confirmation_and_hides_secrets(self):
        self.start(self.preview())
        result = self.say("Buy 2 AAPL at $200 in my TFSA")
        self.assertTrue(result["pending_confirmation"])
        self.assertIn("| Quantity | 2 |", result["response"])
        self.assertIn("USD 200", result["response"])
        self.assertIn("11111111 (TFSA)", result["response"])
        self.assertEqual(self.called(), ["preview_order"])
        for message in result["messages"]:
            self.assertNotIn("secret", str(message.content))

    def test_confirmation_shows_every_detail_and_warning(self):
        order = {
            "side": "sell",
            "symbol": "AAPL",
            "quantity": 7,
            "order_type": "limit",
            "limit_price": "200.5",
            "currency": "USD",
            "estimated_notional": "1403.5",
            "market_session": "closed",
            "account_label": "11111111 (TFSA)",
        }
        limit = _describe_order(order)
        for row in (
            "| Side | sell |",
            "| Symbol | AAPL |",
            "| Quantity | 7 |",
            "| Order type | limit |",
            "| Limit price | USD 200.5 |",
            "| Estimated notional | USD 1403.5 |",
            "| Account | 11111111 (TFSA) |",
        ):
            self.assertIn(row, limit)
        self.assertIn("market is closed", limit)
        self.assertIn("Fees", limit)
        self.assertIn(f"{settings.orders.approval_seconds} seconds", limit)

        market = _describe_order(
            {
                **order,
                "order_type": "market",
                "limit_price": None,
                "market_session": "open",
            }
        )
        self.assertIn("| Order type | market |", market)
        self.assertIn("can exceed this estimate", market)
        self.assertNotIn("Limit price", market)
        self.assertNotIn("market is closed", market)

    def test_only_boolean_confirmation_executes_the_order(self):
        self.start(self.preview())
        self.say("Buy 2 AAPL at $200 in my TFSA")
        config = {"configurable": {"thread_id": "stock-trading-session"}}
        reminder = self.graph.invoke({"confirmed": "yes"}, config=config)
        self.assertTrue(reminder["pending_confirmation"])
        self.assertNotIn("execute_order", self.called())

        result = process_command(self.graph, confirmed=True)
        self.assertIn("8675309", result["response"])
        self.assertFalse(result["pending_confirmation"])
        self.assertEqual(
            self.mcp_calls[-1],
            (
                "execute_order",
                {
                    "confirmation_token": "secret-token-1",
                    "idempotency_key": "secret-key",
                    "user_confirmed": True,
                },
            ),
        )
        again = process_command(self.graph, confirmed=True)
        self.assertIn("no prepared order", again["response"])
        self.assertEqual(self.called().count("execute_order"), 1)

    def test_failed_execution_is_not_reported_as_placed(self):
        self.results["execute_order"] = RuntimeError("timed out")
        self.start(self.preview())
        self.say("Buy 2 AAPL at $200 in my TFSA")
        response = process_command(self.graph, confirmed=True)["response"]
        self.assertIn("could not be confirmed", response)

    def test_new_message_cancels_and_can_replace_the_pending_order(self):
        self.start(self.preview(), self.preview(quantity=3))
        self.say("Buy 2 AAPL at $200 in my TFSA")
        result = self.say("Make it 3")
        self.assertEqual(
            self.called(),
            ["preview_order", "cancel_prepared_equity_order", "preview_order"],
        )
        self.assertIn("| Quantity | 3 |", result["response"])

    def test_only_one_order_is_prepared_at_a_time(self):
        first, second = self.preview().tool_calls + self.preview(3).tool_calls
        self.start(AIMessage(content="", tool_calls=[first, {**second, "id": "b"}]))
        result = self.say("Buy 2 AAPL and then 3 more")
        self.assertEqual(self.called(), ["preview_order"])
        self.assertIn("| Quantity | 2 |", result["response"])

    def test_command_and_confirmation_cannot_be_combined(self):
        self.start()
        for arguments in (("Buy", True), ("", False)):
            with self.assertRaises(ValueError):
                process_command(self.graph, *arguments)

    def test_discard_without_an_order_does_nothing(self):
        self.start()
        self.assertFalse(discard_pending_order(self.graph))
        self.assertEqual(self.mcp_calls, [])


class ChatLoopTests(AgentTestCase):
    def chat(self, *answers):
        spoken = []
        self.written = []
        replies = iter(answers)
        with patch("builtins.print"):
            run_chat(
                self.graph,
                lambda _: next(replies),
                self.written.append,
                spoken.append,
            )
        return spoken

    def test_answers_are_written_once_and_tables_are_not_spoken(self):
        records = [{"id": index} for index in range(MAX_ROWS_WRITTEN_BY_MODEL + 1)]
        self.results["get_market_quote"] = {"quotes": records}
        self.start(
            tool_calls(("get_market_quote", {"ticker": "AAPL"})),
            AIMessage(content="Here they are."),
        )
        self.assertEqual(self.chat("List quotes", "quit"), ["Here they are."])
        written = "".join(self.written)
        self.assertEqual(written.count("Here they are."), 1)
        self.assertIn(f"quotes: {len(records)} rows", written)

    def test_tables_from_the_model_are_aligned_and_read_by_row(self):
        self.start(AIMessage(content="Rates:\n\n| A | B |\n|---|---|\n| long | 1 |"))
        self.assertEqual(self.chat("Show rates", "quit"), ["Rates:\n\nlong: 1."])
        self.assertIn("A     B\n-------\nlong  1\n", "".join(self.written))

    def test_failed_warm_up_does_not_stop_the_assistant(self):
        with (
            patch("agent.warm_up", side_effect=ConnectionError("offline")) as warm_up,
            patch("builtins.print"),
        ):
            _warm_up_quietly()
        warm_up.assert_called_once()

    def order(self, quantity=2):
        return OrderTests.preview(self, quantity)

    def test_spoken_yes_with_punctuation_confirms(self):
        self.start(self.order())
        spoken = self.chat("Buy 2 AAPL", "Yes.", "Quit.")
        self.assertIn("Questrade order placed", spoken[-1])
        for detail in ("Side: buy.", "Symbol: AAPL.", "Quantity: 2.", "USD 200."):
            self.assertIn(detail, spoken[0])

    def test_no_blank_and_quit_cancel(self):
        for answers in (("no", "quit"), ("", "quit"), ("quit",)):
            with self.subTest(answers=answers):
                self.mcp_calls.clear()
                self.start(self.order())
                self.assertEqual(self.chat("Buy", *answers)[-1], "Order cancelled.")
                self.assertEqual(self.called()[-1], "cancel_prepared_equity_order")

    def test_any_other_answer_is_a_new_request_and_never_confirms(self):
        self.start(self.order(), self.order(3))
        spoken = self.chat("Buy 2 AAPL", "yes but make it 3", "no", "quit")
        self.assertIn("Quantity: 3.", spoken[1])
        self.assertNotIn("execute_order", self.called())


if __name__ == "__main__":
    unittest.main()
