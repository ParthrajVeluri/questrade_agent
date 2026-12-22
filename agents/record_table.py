"""Turn lists of records into compact tables without losing information.

A table names each field once, where JSON repeats every name in every record.
"""

from __future__ import annotations

import json
import textwrap
from itertools import zip_longest
from typing import Any

# Narrower columns break words and numbers apart.
MIN_WRAPPED_WIDTH = 12


class RecordTable:
    """A list of similar records laid out as columns and rows of text.

    Fields that are always empty are listed once instead of taking up a column, and
    so are fields that are the same in every row unless the user's screen has room
    for them. Nested fields become columns named `outer.inner`.
    """

    def __init__(self, title: str, records: list[dict[str, Any]]) -> None:
        self.title = title
        rows = [row for record in records for row in _flatten(record)]
        names = list(dict.fromkeys(name for row in rows for name in row))
        cells = {name: [_cell(row.get(name)) for row in rows] for name in names}

        self.row_count = len(rows)
        self.empty = [name for name in names if not any(cells[name])]
        self.shared = {
            name: values[0]
            for name, values in cells.items()
            if name not in self.empty and len(set(values)) == 1
        }
        self.columns = [
            name for name in names if name not in self.empty and name not in self.shared
        ]
        self.rows = list(zip(*(cells[name] for name in self.columns), strict=True))
        self._filled = {name: cells[name] for name in names if name not in self.empty}

    def _notes(self, *, with_shared: bool = True) -> list[str]:
        notes = [f"{self.title}: {self.row_count} rows"]
        if self.shared and with_shared:
            shared = "; ".join(f"{name}: {text}" for name, text in self.shared.items())
            notes.append(f"Same in every row: {shared}")
        if self.empty:
            notes.append(f"Empty in every row: {', '.join(self.empty)}")
        return notes

    def compact(self, max_characters: int) -> str:
        """Return the table for the model, with as many rows as fit."""
        lines = [*self._notes(), "|".join(self.columns)]
        used = len("\n".join(lines))
        for position, row in enumerate(self.rows):
            line = "|".join(row)
            used += len(line) + 1
            if used > max_characters:
                lines.append(
                    f"[You can see only the first {position} of {self.row_count} rows.]"
                )
                break
            lines.append(line)
        return "\n".join(lines)

    def display(self, width: int) -> str:
        """Return the complete table for the user, aligned in columns.

        A table wider than `width` continues in further blocks of columns, and
        every block starts with the row number.
        """
        everything = [[name, *values] for name, values in self._filled.items()]
        blocks = _numbered_blocks(everything, width)
        fits = len(blocks) == 1
        if not fits:
            varying = [[name, *self._filled[name]] for name in self.columns]
            blocks = _numbered_blocks(varying, width)
        return "\n".join([*self._notes(with_shared=not fits), "", _draw(blocks)])


def format_table(rows: list[list[str]], width: int) -> str:
    """Align rows of text, the first being the header, in the same style.

    Long text is wrapped inside its column. Only a table with too many columns for
    that continues in further blocks, with numbered rows.
    """
    columns = [list(column) for column in zip(*rows, strict=True)]
    widths = [max(map(len, column)) for column in columns]
    available = width - 2 * (len(columns) - 1)
    if sum(widths) <= available:
        return _draw([[_align(column) for column in columns]])
    if available < MIN_WRAPPED_WIDTH * len(columns):
        return _draw(_numbered_blocks(columns, width))
    while sum(widths) > available:
        widths[widths.index(max(widths))] -= 1
    return _draw_wrapped(rows, widths)


def _draw_wrapped(rows: list[list[str]], widths: list[int]) -> str:
    """Draw a table whose cells may take several lines."""
    drawn = []
    for row in rows:
        cells = [
            textwrap.wrap(text, width) or [""]
            for text, width in zip(row, widths, strict=True)
        ]
        lines = [
            "  ".join(
                part.ljust(width) for part, width in zip(parts, widths, strict=True)
            ).rstrip()
            for parts in zip_longest(*cells, fillvalue="")
        ]
        drawn.append("\n".join(lines))
    header, *body = drawn
    line = "-" * (sum(widths) + 2 * (len(widths) - 1))
    return "\n".join([header, line, "\n\n".join(body)])


def extract_tables(value: Any, name: str = "result") -> tuple[Any, list[RecordTable]]:
    """Move every list of two or more records out of a result into tables.

    Returns the remaining value, with a reference where each table was.
    """
    if isinstance(value, dict):
        remaining, tables = {}, []
        for key, item in value.items():
            remaining[key], found = extract_tables(item, key)
            tables += found
        return remaining, tables
    if _is_records(value):
        if len(value) > 1:
            return f"see table {name}", [RecordTable(name, value)]
        item, tables = extract_tables(value[0], name)
        return [item], tables
    return value, []


def _is_records(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, dict) for item in value)
    )


def _flatten(record: dict[str, Any], prefix: str = "") -> list[dict[str, Any]]:
    """Return the rows for one record; a nested list of records adds rows."""
    row: dict[str, Any] = {}
    nested: list[dict[str, Any]] | None = None
    for key, value in record.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            value = [value]
        # Expanding a second list would pair up unrelated rows, so it stays in a cell.
        if _is_records(value) and (len(value) == 1 or nested is None):
            children = [row for item in value for row in _flatten(item, f"{name}.")]
            if len(children) == 1:
                row.update(children[0])
                continue
            if nested is None:
                nested = children
                continue
        row[name] = value
    return [{**row, **child} for child in nested] if nested else [row]


def _cell(value: Any) -> str:
    if value is None or value == "" or value == [] or value == {}:
        return ""
    text = (
        value
        if isinstance(value, str)
        else json.dumps(value, ensure_ascii=False, default=str)
    )
    return " ".join(text.split())


def _align(column: list[str]) -> list[str]:
    width = max(map(len, column))
    return [text.ljust(width) for text in column]


def _draw(blocks: list[list[list[str]]]) -> str:
    """Draw blocks of aligned columns below each other."""
    drawn = []
    for block in blocks:
        header, *body = ("  ".join(line).rstrip() for line in zip(*block, strict=True))
        drawn.append("\n".join([header, "-" * len(header), *body]))
    return "\n\n".join(drawn)


def _numbered_blocks(columns: list[list[str]], width: int) -> list[list[list[str]]]:
    """Align columns, which start with their names, in blocks with row numbers."""
    row_count = len(columns[0]) if columns else 1
    numbers = ["#", *(str(number) for number in range(1, row_count))]
    return _fit_blocks(_align(numbers), [_align(column) for column in columns], width)


def _fit_blocks(
    numbers: list[str], columns: list[list[str]], width: int
) -> list[list[list[str]]]:
    """Group columns into blocks that fit the width, each led by row numbers."""
    blocks = [[numbers]]
    used = len(numbers[0])
    for column in columns:
        needed = len(column[0]) + 2
        if used + needed > width and len(blocks[-1]) > 1:
            blocks.append([numbers])
            used = len(numbers[0])
        blocks[-1].append(column)
        used += needed
    return blocks
