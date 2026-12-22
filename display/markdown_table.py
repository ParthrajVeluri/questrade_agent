"""Write Markdown tables, and show those in an answer as aligned text or speech."""

from __future__ import annotations

import re
import shutil
from collections.abc import Callable, Iterable, Sequence

from display.record_table import format_table

_SEPARATOR_CELL = re.compile(r":?-+:?")
_CELL_BORDER = re.compile(r"(?<!\\)\|")


def terminal_width() -> int:
    return shutil.get_terminal_size(fallback=(120, 24)).columns


def markdown_table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    """Write rows as a Markdown table."""

    def line(cells: Iterable[object]) -> str:
        texts = (" ".join(str(cell).split()).replace("|", "\\|") for cell in cells)
        return f"| {' | '.join(texts)} |"

    return "\n".join([line(header), line("---" for _ in header), *map(line, rows)])


def spoken_text(text: str) -> str:
    """Return an answer with its tables as phrases, such as "Side: buy"."""
    spoken: list[str] = []
    table: list[str] = []
    for line in [*text.splitlines(), ""]:
        if _is_row(line):
            table.append(line)
            continue
        if rows := _parse(table):
            header, *body = rows
            spoken += [_phrase(header, row) for row in body]
        else:
            spoken += table
        table = []
        spoken.append(line)
    return "\n".join(spoken).strip()


def _phrase(header: list[str], row: list[str]) -> str:
    if len(row) == 2:
        return f"{row[0]}: {row[1]}."
    cells = zip(header, row, strict=True)
    return ", ".join(f"{name} {cell}".strip() for name, cell in cells if cell) + "."


class TableWriter:
    """Pass on streamed text, holding back each table until it can be aligned."""

    def __init__(self, write: Callable[[str], None]) -> None:
        self._write = write
        self._line = ""  # Start of a line that may still become a table row.
        self._rows: list[str] = []
        self._in_prose = False  # The current line has already been passed on.

    def write(self, text: str) -> None:
        for piece in text.splitlines(keepends=True):
            if not self._in_prose:
                self._line += piece
                if not self._line.strip(" \t"):
                    continue
                if _is_row(self._line):
                    if self._line.endswith("\n"):
                        self._rows.append(self._line)
                        self._line = ""
                    continue
                self._write_rows()
                piece, self._line = self._line, ""
            self._write(piece)
            self._in_prose = not piece.endswith("\n")

    def finish(self) -> None:
        """Write whatever is still held back at the end of an answer."""
        if _is_row(self._line):
            self._rows.append(self._line)
            self._line = ""
        self._write_rows()
        if self._line:
            self._write(self._line)
        self._line = ""
        self._in_prose = False

    def _write_rows(self) -> None:
        lines, self._rows = self._rows, []
        if not lines:
            return
        if rows := _parse(lines):
            self._write(format_table(rows, terminal_width()) + "\n")
        else:
            self._write("".join(lines))


def _is_row(line: str) -> bool:
    return line.lstrip().startswith("|")


def _parse(lines: list[str]) -> list[list[str]]:
    """Return the header and rows, equally long, or nothing if this is no table."""
    rows = [_cells(line) for line in lines]
    if len(rows) < 2 or not all(map(_SEPARATOR_CELL.fullmatch, rows[1])):
        return []
    del rows[1]
    width = max(map(len, rows))
    return [row + [""] * (width - len(row)) for row in rows]


def _cells(line: str) -> list[str]:
    text = line.strip().removeprefix("|")
    cells = _CELL_BORDER.split(text)
    if len(cells) > 1 and not cells[-1].strip():
        cells.pop()  # The border at the end of the line.
    return [cell.replace("\\|", "|").replace("**", "").strip() for cell in cells]
