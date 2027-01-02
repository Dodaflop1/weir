"""Pine Script tokens and layout (design 0033, D14): blocks from indentation, wrapped lines joined.

A line starts a statement when its indent is a multiple of four spaces (a tab counts as four) and no bracket is
open; any other line continues the one before it.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import pine``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

NUM, STR, COLOR, NAME, OP, NEWLINE, INDENT, DEDENT, EOF = (
    "number", "string", "color", "name", "operator", "end of line", "indent", "dedent", "end of script")

VERSION = re.compile(r"\s*//\s*@version\s*=\s*(\d{1,9})\s*$")
_TOKEN = re.compile(r"""
    (?P<space>[ ]+)
  | (?P<comment>//.*)
  | (?P<number>(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)
  | (?P<color>\#[0-9a-fA-F]{8}|\#[0-9a-fA-F]{6})
  | (?P<name>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<string>"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')
  | (?P<operator>=>|:=|\+=|-=|\*=|/=|%=|==|!=|<=|>=|[-+*/%<>=?:,.()\[\]])
""", re.VERBOSE)
_OPEN, _CLOSE = {"(": ")", "[": "]"}, {")": "(", "]": "["}


@dataclass(frozen=True)
class Span:
    """Where something is in the script: 1-based lines, 0-based columns, the end exclusive."""
    line: int
    col: int
    end_line: int
    end_col: int

    def _to(self, other: "Span") -> "Span":
        return Span(self.line, self.col, other.end_line, other.end_col)


@dataclass(frozen=True)
class Token:
    kind: str
    text: str
    span: Span


class PineSyntaxError(Exception):
    """The script isn't Pine this parser reads: a message and where (P0002)."""

    def __init__(self, message: str, span: Span, label: str = "", code: str = "P0002"):
        super().__init__(message)
        self.message, self.span, self.label, self.code = message, span, label, code


def normal(source: str) -> str:
    """The script's text as every system and editor means it: ``\\n`` line endings and no byte-order mark."""
    return source.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def source_lines(source: str) -> list[str]:
    """The script's lines as the lexer and the reports number them: any line ending, no byte-order mark, a tab
    as four spaces."""
    return normal(source).replace("\t", "    ").split("\n")


def find_version(lines: list[str]) -> tuple[int | None, int]:
    """The script's ``//@version=`` (None without one) and its line (1 without one)."""
    for i, line in enumerate(lines, 1):
        if m := VERSION.match(line):
            return int(m.group(1)), i
    return None, 1


def _scan(text: str, no: int) -> list[Token]:
    """One physical line's tokens, without spaces and comments."""
    out, at = [], 0
    while at < len(text):
        m = _TOKEN.match(text, at)
        if m is None:
            ch = text[at]
            if ch in "\"'":
                raise PineSyntaxError("a string is not closed on its line", Span(no, at, no, len(text)),
                                      "opened here")
            raise PineSyntaxError(f"unexpected character {ch!r}", Span(no, at, no, at + 1), "not Pine syntax")
        kind = m.lastgroup
        if kind not in ("space", "comment"):
            out.append(Token(kind, m.group(), Span(no, at, no, m.end())))
        at = m.end()
    return out


def tokenize(lines: list[str]) -> list[Token]:
    """The script's tokens, with NEWLINE after each statement line and INDENT/DEDENT around each block."""
    out: list[Token] = []
    brackets: list[Token] = []
    level = 0
    started = False
    for no, text in enumerate(lines, 1):
        toks = _scan(text, no)
        if not toks:
            continue
        width = len(text) - len(text.lstrip(" "))
        if not (started and (brackets or width % 4)):
            here = Span(no, width, no, width + 1)
            if width % 4:
                raise PineSyntaxError("the script starts with an indented line", here, "indented")
            if started:
                last = out[-1].span
                out.append(Token(NEWLINE, "", Span(last.end_line, last.end_col, last.end_line, last.end_col + 1)))
            new = width // 4
            if new > level + 1 or (new > level and not started):
                raise PineSyntaxError("this line is indented further than any block it could belong to", here,
                                      "a block is indented by four spaces")
            if new > level:
                out.append(Token(INDENT, "", here))
            out.extend(Token(DEDENT, "", here) for _ in range(level - new))
            level, started = new, True
        for tok in toks:
            if tok.kind == OP and tok.text in _OPEN:
                brackets.append(tok)
            elif tok.kind == OP and tok.text in _CLOSE:
                if not brackets or brackets[-1].text != _CLOSE[tok.text]:
                    raise PineSyntaxError(f"`{tok.text}` closes nothing", tok.span, "no matching bracket")
                brackets.pop()
        out.extend(toks)
    if brackets:
        raise PineSyntaxError(f"`{brackets[-1].text}` is never closed", brackets[-1].span, "opened here")
    if out:
        last = out[-1].span
        end = Span(last.end_line, last.end_col, last.end_line, last.end_col + 1)
    else:
        end = Span(1, 0, 1, 1)
    if started:
        out.append(Token(NEWLINE, "", end))
        out.extend(Token(DEDENT, "", end) for _ in range(level))
    out.append(Token(EOF, "", end))
    return out
