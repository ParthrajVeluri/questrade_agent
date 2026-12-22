import json
import unittest

from display.record_table import RecordTable, extract_tables


class RecordTableTests(unittest.TestCase):
    def test_no_value_or_field_is_lost(self):
        records = [
            {
                "id": index,
                "side": "Buy",
                "note": None,
                "price": index + 0.25,
                "venue": {"code": f"X{index}", "fees": [1, index]},
            }
            for index in range(300)
        ]
        for width in (40, 1000):
            text = RecordTable("executions", records).display(width)
            for record in records:
                self.assertIn(f"{record['price']}", text)
                self.assertIn(record["venue"]["code"], text)
                self.assertIn(json.dumps(record["venue"]["fees"]), text)
            for expected in ("300 rows", "Empty in every row: note", "venue.code"):
                self.assertIn(expected, text)
            self.assertIn("side: Buy" if width == 40 else "Buy", text)

    def test_shared_values_stay_in_the_table_when_there_is_room(self):
        records = [{"id": 1, "side": "Buy"}, {"id": 2, "side": "Buy"}]
        text = RecordTable("orders", records).display(80)
        self.assertNotIn("Same in every row", text)
        self.assertEqual(text.count("Buy"), 2)

    def test_table_is_smaller_than_json(self):
        records = [
            {"symbol": "AAPL", "quantity": index, "price": 100, "currency": "USD"}
            for index in range(50)
        ]
        table = RecordTable("executions", records).compact(100_000)
        self.assertLess(len(table), len(json.dumps(records)) / 4)

    def test_wide_tables_continue_in_blocks_that_fit(self):
        records = [
            {f"field{column}": f"{row}-{column}" for column in range(12)}
            for row in range(3)
        ]
        lines = RecordTable("rows", records).display(50).splitlines()
        self.assertTrue(all(len(line) <= 50 for line in lines))
        self.assertGreater(sum(line.startswith("#") for line in lines), 1)

    def test_nested_records_become_rows(self):
        chain = [
            {"expiry": "2027-01-15", "strikes": [{"strike": 100}, {"strike": 110}]},
            {"expiry": "2027-02-19", "strikes": [{"strike": 105}]},
        ]
        table = RecordTable("chain", chain)
        self.assertEqual(table.columns, ["expiry", "strikes.strike"])
        self.assertEqual(
            table.rows,
            [("2027-01-15", "100"), ("2027-01-15", "110"), ("2027-02-19", "105")],
        )

    def test_a_second_nested_list_is_kept_in_a_cell(self):
        legs = {"calls": [{"id": 1}, {"id": 2}], "puts": [{"id": 3}, {"id": 4}]}
        table = RecordTable("legs", [{"n": 1, **legs}, {"n": 2, **legs}])
        self.assertEqual(table.row_count, 4)
        self.assertEqual(json.loads(table.shared["puts"]), legs["puts"])

    def test_identical_and_uneven_records(self):
        same = RecordTable("same", [{"a": 1}, {"a": 1}])
        self.assertIn("2 rows", same.display(80))
        self.assertIn("a: 1", same.compact(500))
        uneven = RecordTable("uneven", [{"a": 1}, {"b": 2}])
        self.assertEqual(uneven.rows, [("1", ""), ("", "2")])

    def test_extracts_tables_at_any_depth(self):
        remaining, tables = extract_tables(
            {
                "total": 5,
                "portfolios": [{"currency": "USD", "holdings": [{"s": 1}, {"s": 2}]}],
                "ids": [1, 2, 3],
                "none": [],
            }
        )
        self.assertEqual([table.title for table in tables], ["holdings"])
        self.assertEqual(
            remaining,
            {
                "total": 5,
                "portfolios": [{"currency": "USD", "holdings": "see table holdings"}],
                "ids": [1, 2, 3],
                "none": [],
            },
        )


if __name__ == "__main__":
    unittest.main()
