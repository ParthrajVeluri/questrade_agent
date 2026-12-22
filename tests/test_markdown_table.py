import unittest
from unittest.mock import patch

from display.markdown_table import TableWriter, markdown_table, spoken_text

ANSWER = """Your balances:

| Currency | Cash |
|:---|---:|
| **CAD** | 1,000.50 |
| USD | 5 |

That is all."""


class MarkdownTableTests(unittest.TestCase):
    def show(self, text, size=None, width=80):
        written = []
        writer = TableWriter(written.append)
        size = size or len(text)
        with patch("display.markdown_table.terminal_width", return_value=width):
            for start in range(0, len(text), size):
                writer.write(text[start : start + size])
            writer.finish()
        return "".join(written)

    def test_tables_are_aligned_however_the_text_is_split(self):
        expected = (
            "Your balances:\n\n"
            "Currency  Cash\n"
            "------------------\n"
            "CAD       1,000.50\n"
            "USD       5\n"
            "\nThat is all."
        ).replace("-" * 18, "-" * len("Currency  Cash"))
        for size in (1, 2, 3, 7, len(ANSWER)):
            with self.subTest(size=size):
                self.assertEqual(self.show(ANSWER, size), expected)

    def test_prose_is_passed_on_immediately(self):
        written = []
        writer = TableWriter(written.append)
        for word in ("Hel", "lo ", "there"):
            writer.write(word)
        self.assertEqual(written, ["Hel", "lo ", "there"])

    def test_other_text_is_unchanged(self):
        for text in ("a | b\n  c\n\n", "| only one line", "| x |\n| y |\n", "  "):
            with self.subTest(text=text):
                self.assertEqual(self.show(text, 1), text)

    def test_uneven_rows_and_escaped_borders_lose_nothing(self):
        text = self.show("| A |\n|---|\n| 1 | extra |\n| x\\|y |\n")
        self.assertIn("extra", text)
        self.assertIn("x|y", text)

    def test_wide_tables_fit_the_terminal(self):
        names = [f"column{index}" for index in range(10)]
        rows = [names, ["---"] * 10, [f"value{index}" for index in range(10)]]
        text = self.show("\n".join(f"| {' | '.join(row)} |" for row in rows), width=40)
        self.assertTrue(all(len(line) <= 40 for line in text.splitlines()))
        for index in range(10):
            self.assertIn(f"value{index}", text)

    def test_long_text_is_wrapped_inside_its_column(self):
        long = "Contributions are deductible and withdrawals are taxed"
        text = self.show(
            markdown_table(("Topic", "TFSA", "RRSP"), [("Tax", "None", long)]), width=50
        )
        self.assertTrue(all(len(line) <= 50 for line in text.splitlines()))
        self.assertIn("Topic  TFSA  RRSP", text)
        for word in long.split():
            self.assertIn(word, text)

    def test_written_tables_keep_borders_and_line_breaks_in_values(self):
        text = markdown_table(("Name", "Value"), [("a|b", "one\ntwo"), ("c", 3)])
        shown = self.show(text)
        for expected in ("a|b", "one two", "c     3"):
            self.assertIn(expected, shown)

    def test_tables_are_read_aloud_row_by_row(self):
        self.assertEqual(
            spoken_text(ANSWER),
            "Your balances:\n\nCAD: 1,000.50.\nUSD: 5.\n\nThat is all.",
        )
        wide = markdown_table(("#", "Account", "Type"), [(1, "11", "TFSA")])
        self.assertEqual(spoken_text(wide), "# 1, Account 11, Type TFSA.")
        self.assertEqual(spoken_text("| not a table"), "| not a table")


if __name__ == "__main__":
    unittest.main()
