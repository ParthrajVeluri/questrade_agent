import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from decimal import Decimal
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from config import ConfigError, Settings, load_settings
from display import console


class ConfigTests(unittest.TestCase):
    def load(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".config"
            path.write_text(text)
            return load_settings(path)

    def test_missing_file_and_missing_settings_use_defaults(self):
        self.assertEqual(load_settings(Path("/nonexistent/.config")), Settings())
        self.assertEqual(self.load("debug = true"), Settings())

    def test_values_replace_the_defaults(self):
        loaded = self.load(
            """
            debug = false
            [model]
            name = "other"
            [orders]
            max_quantity = 5
            max_value = { USD = 99.5 }
            [text_to_speech.kokoro]
            speed = 1.5
            """
        )
        self.assertFalse(loaded.debug)
        self.assertEqual(loaded.model.name, "other")
        self.assertEqual(loaded.model.context_tokens, 8192)
        self.assertEqual(loaded.orders.max_quantity, 5)
        self.assertEqual(loaded.orders.max_value, {"USD": Decimal("99.5")})
        self.assertEqual(loaded.text_to_speech.kokoro.speed, 1.5)

    def test_problems_are_reported_by_name(self):
        for text, message in (
            ("[model]\nnmae = 'x'", "model.nmae"),
            ("[orders]\nmax_quantity = 0", "orders.max_quantity"),
            ("[orders]\nmax_value = { USD = -1 }", "orders.max_value"),
            ("[orders]\nmax_value = { USD = inf }", "orders.max_value"),
            ("[orders]\nmax_value = { usd = 5 }", "orders.max_value"),
            ("[model]\ncontext_tokens = 100", "model.context_tokens"),
            ("[model]\nmax_output_tokens = 8000", "at most half"),
            ("[text_to_speech]\nengine = 'x'", "text_to_speech.engine"),
            ("debug = ", "Cannot read"),
        ):
            with (
                self.subTest(text=text),
                self.assertRaisesRegex(ConfigError, message),
            ):
                self.load(text)


class ConsoleTests(unittest.TestCase):
    def capture(self, *, debug):
        with (
            patch.object(console, "settings", Settings(debug=debug)),
            redirect_stdout(StringIO()) as output,
            redirect_stderr(StringIO()) as errors,
        ):
            console.write("partial answer")
            console.debug("step")
            console.write("done\n")
            console.debug("next")
        return output.getvalue(), errors.getvalue()

    def test_debug_messages_start_on_their_own_line_on_stderr(self):
        output, errors = self.capture(debug=True)
        self.assertEqual(output, "partial answerdone\n")
        self.assertEqual(errors, "\n[DEBUG] step\n[DEBUG] next\n")

    def test_debug_can_be_turned_off(self):
        self.assertEqual(self.capture(debug=False)[1], "")


if __name__ == "__main__":
    unittest.main()
