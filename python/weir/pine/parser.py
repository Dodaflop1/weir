"""Pine Script's tree and its recursive-descent parser (design 0033, D14).

The parser reads all of Pine v5 and v6's statements and expressions, the ones the importer refuses included, so
that a refusal can name the construct. It never evaluates anything.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import pine``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .lexer import (COLOR, DEDENT, EOF, INDENT, NAME, NEWLINE, NUM, OP, STR, PineSyntaxError, Span, Token, find_version,
                    source_lines, tokenize)

MAX_NESTING = 40  # brackets and blocks inside each other: reading one takes about ten calls
MAX_DEPTH = 250  # operators in one chain: the passes over the tree are recursive

QUALIFIERS = {"const", "input", "simple", "series"}
# `type`, `method`, `enum` and `export` start a statement, and are ordinary names elsewhere (`ma(source, length, type)`)
KEYWORDS = {"if", "else", "for", "while", "switch", "var", "varip", "and", "or", "not", "true", "false", "import",
            "break", "continue", "to", "by", "in"}


# --- the tree -------------------------------------------------------------------
@dataclass(eq=False)
class Node:
    span: Span


@dataclass(eq=False)
class Num(Node):
    text: str

    @property
    def is_int(self) -> bool:
        return self.text.isdigit()

    @property
    def value(self):
        return int(self.text) if self.is_int else float(self.text)


@dataclass(eq=False)
class Str(Node):
    value: str


@dataclass(eq=False)
class Bool(Node):
    value: bool


@dataclass(eq=False)
class Color(Node):
    text: str


@dataclass(eq=False)
class Name(Node):
    """A variable or a built-in, dots included: ``close``, ``strategy.position_size``."""
    id: str


@dataclass(eq=False)
class Attr(Node):
    """A field or method of a value that isn't a plain name: ``f(x).field``."""
    value: Node
    name: str


@dataclass(eq=False)
class Call(Node):
    func: Node
    args: list
    kwargs: dict
    template: bool = False


@dataclass(eq=False)
class Hist(Node):
    """``value[offset]``."""
    value: Node
    offset: Node


@dataclass(eq=False)
class Unary(Node):
    op: str
    value: Node


@dataclass(eq=False)
class Binary(Node):
    op: str
    left: Node
    right: Node


@dataclass(eq=False)
class Ternary(Node):
    cond: Node
    then: Node
    other: Node


@dataclass(eq=False)
class Tuple(Node):
    items: list


@dataclass(eq=False)
class Decl(Node):
    """``name = value``, typed or not; ``mode`` is "", "var" or "varip"."""
    name: str
    value: Node
    mode: str = ""
    type: str | None = None
    name_span: Span | None = None


@dataclass(eq=False)
class TupleDecl(Node):
    names: list
    value: Node


@dataclass(eq=False)
class Assign(Node):
    """``name := value`` and the compound forms."""
    name: str
    op: str
    value: Node


@dataclass(eq=False)
class ExprStmt(Node):
    value: Node


@dataclass(eq=False)
class If(Node):
    """``branches`` are (condition, block) in order; ``other`` is the ``else`` block or None. Also a value."""
    branches: list
    other: list | None


@dataclass(eq=False)
class For(Node):
    var: str
    start: Node
    stop: Node
    step: Node | None
    body: list


@dataclass(eq=False)
class ForIn(Node):
    names: list
    value: Node
    body: list


@dataclass(eq=False)
class While(Node):
    cond: Node
    body: list


@dataclass(eq=False)
class Switch(Node):
    """``cases`` are (value or None for the default, block)."""
    subject: Node | None
    cases: list


@dataclass(eq=False)
class Jump(Node):
    word: str


@dataclass(eq=False)
class Param:
    name: str
    default: Node | None
    span: Span


@dataclass(eq=False)
class FuncDef(Node):
    name: str
    params: list
    body: list
    method: bool = False


@dataclass(eq=False)
class TypeDef(Node):
    word: str
    name: str


@dataclass(eq=False)
class Import(Node):
    path: str


@dataclass(eq=False)
class Script:
    version: int | None
    version_line: int
    body: list
    lines: list = field(repr=False, default_factory=list)


STRUCTURES = (If, For, ForIn, While, Switch)


# --- the parser -------------------------------------------------------------------
_LEVELS = [("or",), ("and",), ("==", "!="), ("<", ">", "<=", ">="), ("+", "-"), ("*", "/", "%")]


class _Parser:
    def __init__(self, toks: list[Token]):
        self.toks, self.at, self.depth = toks, 0, 0
        self.depths: dict[int, int] = {}
        self.keep: list = []  # nodes stay alive while `depths` holds their ids

    # tokens
    @property
    def tok(self) -> Token:
        return self.toks[self.at]

    def peek(self, k: int = 1) -> Token:
        return self.toks[min(self.at + k, len(self.toks) - 1)]

    def next(self) -> Token:
        t = self.tok
        if t.kind != EOF:
            self.at += 1
        return t

    def is_op(self, *ops) -> bool:
        return self.tok.kind == OP and self.tok.text in ops

    def is_word(self, *words) -> bool:
        return self.tok.kind == NAME and self.tok.text in words

    @staticmethod
    def shown(t: Token) -> str:
        return f"`{t.text}`" if t.text else {INDENT: "an indented block", DEDENT: "the end of the block"}.get(
            t.kind, f"the {t.kind}")

    def fail(self, wanted: str):
        raise PineSyntaxError(f"expected {wanted}, found {self.shown(self.tok)}", self.tok.span, f"expected {wanted}")

    def op(self, text: str) -> Token:
        if not self.is_op(text):
            self.fail(f"`{text}`")
        return self.next()

    def name(self, what: str = "a name") -> Token:
        if self.tok.kind != NAME or self.tok.text in KEYWORDS:
            self.fail(what)
        return self.next()

    @property
    def last(self) -> Span:
        return self.toks[self.at - 1].span

    # nesting
    def enter(self) -> None:
        self.depth += 1
        if self.depth > MAX_NESTING:
            raise PineSyntaxError("this is nested too deeply to read", self.tok.span, f"more than {MAX_NESTING} levels")

    def grown(self, node, *children):
        """``node``, refused when its tree is too deep (a chain of operators grows without nesting the parser)."""
        d = 1 + max((self.depths.get(id(c), 0) for c in children if c is not None), default=0)
        if d > MAX_DEPTH:
            raise PineSyntaxError("this expression is too long to read; split it over several variables", node.span,
                                  f"more than {MAX_DEPTH} operators deep")
        self.depths[id(node)] = d
        self.keep.append(node)
        return node

    # statements
    def script(self) -> list:
        body = []
        while self.tok.kind != EOF:
            body.extend(self.line())
        return body

    def block(self) -> list:
        """The indented block after a header line."""
        if self.tok.kind != NEWLINE:
            self.fail("the end of the line")
        self.next()
        if self.tok.kind != INDENT:
            raise PineSyntaxError("expected an indented block", self.tok.span, "indent the block by four spaces")
        self.next()
        self.enter()
        body = []
        while self.tok.kind != DEDENT:
            body.extend(self.line())
        self.next()
        self.depth -= 1
        return body

    def line(self) -> list:
        """One line's statements: usually one, several when separated by commas."""
        if self.tok.kind == INDENT:
            raise PineSyntaxError("this block belongs to no statement", self.tok.span, "unexpected indent")
        out = [self.statement()]
        while self.is_op(","):
            self.next()
            out.append(self.statement())
        if self.toks[self.at - 1].kind != DEDENT:  # a statement that ends with a block has taken its line's end
            if self.tok.kind != NEWLINE:
                self.fail("the end of the statement")
            self.next()
        return out

    def statement(self):
        t = self.tok
        if t.kind == NAME:
            if t.text in ("if", "for", "while", "switch"):
                return self.structure()
            if t.text in ("break", "continue"):
                self.next()
                return Jump(t.span, t.text)
            if t.text in ("var", "varip"):
                self.next()
                return self.declaration(t, t.text) or self.fail("a declaration")
            if t.text == "import" and self.peek().kind == NAME:
                return self.import_()
            if t.text in ("type", "enum") and self.peek().kind == NAME and self.peek(2).kind == NEWLINE:
                return self.typedef()
            if t.text in ("export", "method") and self.peek().kind == NAME:
                self.next()
                if self.tok.text in ("type", "enum", "method"):
                    return self.statement()
                f = self.function()
                if f is None:
                    self.fail("a function definition")
                f.method, f.span = t.text == "method", t.span._to(f.span)
                return f
            f = self.function()
            if f is not None:
                return f
            d = self.declaration(t, "")
            if d is not None:
                return d
        if t.kind == OP and t.text == "[":
            start = self.at
            names = self.name_list()
            if names is not None and self.is_op("="):
                self.next()
                v = self.value()
                return TupleDecl(t.span._to(v.span), names, v)
            self.at = start
        e = self.expr()
        if self.is_op(":=", "+=", "-=", "*=", "/=", "%="):
            op = self.next().text
            v = self.value()
            if not isinstance(e, Name):
                raise PineSyntaxError(f"`{op}` can only assign to a variable", e.span, "not a variable")
            return Assign(t.span._to(v.span), e.id, op, v)
        return ExprStmt(e.span, e)

    def value(self):
        """The right-hand side of an assignment: an expression, or a structure used as a value."""
        return self.structure() if self.is_word("if", "for", "while", "switch") else self.expr()

    def name_list(self) -> list | None:
        """``[a, b, c]``, or None (the caller goes back) when it isn't a list of names."""
        self.op("[")
        names = []
        while self.tok.kind == NAME and self.tok.text not in KEYWORDS:
            names.append(self.next())
            if self.is_op("]"):
                self.next()
                return [(n.text, n.span) for n in names]
            if not self.is_op(","):
                return None
            self.next()
        return None

    def type_name(self) -> str | None:
        """A type such as ``series float``, ``array<int>`` or ``float[]``, or None (the caller goes back)."""
        words = []
        while self.tok.kind == NAME and self.tok.text in QUALIFIERS and self.peek().kind == NAME:
            words.append(self.next().text)
        if self.tok.kind != NAME or self.tok.text in KEYWORDS:
            return None
        base = self.next().text
        while self.is_op(".") and self.peek().kind == NAME:
            self.next()
            base += "." + self.next().text
        if self.is_op("<"):
            self.next()
            self.enter()
            inner = []
            while True:
                one = self.type_name()
                if one is None:
                    self.depth -= 1
                    return None
                inner.append(one)
                if not self.is_op(","):
                    break
                self.next()
            self.depth -= 1
            if not self.is_op(">"):
                return None
            self.next()
            base += f"<{', '.join(inner)}>"
        if self.is_op("[") and self.peek().kind == OP and self.peek().text == "]":
            self.next()
            self.next()
            base += "[]"
        return " ".join([*words, base])

    def declaration(self, first: Token, mode: str):
        """``[type] name = value`` from here, or None with nothing read."""
        start, depth = self.at, self.depth
        type_ = None
        if not (self.tok.kind == NAME and self.peek().kind == OP and self.peek().text == "="):
            type_ = self.type_name()
            if type_ is None or self.tok.kind != NAME or not (self.peek().kind == OP and self.peek().text == "="):
                self.at, self.depth = start, depth
                return None
        name = self.name("a variable name")
        self.op("=")
        v = self.value()
        return Decl(first.span._to(v.span), name.text, v, mode, type_, name.span)

    def function(self) -> FuncDef | None:
        """``name(params) => body`` from here, or None with nothing read."""
        if self.tok.kind != NAME or self.tok.text in KEYWORDS or not (
                self.peek().kind == OP and self.peek().text == "("):
            return None
        i, depth = self.at + 1, 0
        while True:  # the matching bracket, then `=>`
            t = self.toks[i]
            if t.kind == EOF:
                return None
            if t.kind == OP and t.text in "([":
                depth += 1
            elif t.kind == OP and t.text in ")]":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        after = self.toks[min(i + 1, len(self.toks) - 1)]
        if after.kind != OP or after.text != "=>":
            return None
        name = self.next()
        self.op("(")
        params = []
        while not self.is_op(")"):
            at = self.at
            if not (self.tok.kind == NAME and self.peek().kind == OP and self.peek().text in ",)="):
                if self.type_name() is None:
                    self.at = at
                    self.fail("a parameter")
            p = self.name("a parameter name")
            default = None
            if self.is_op("="):
                self.next()
                default = self.expr()
            params.append(Param(p.text, default, p.span))
            if not self.is_op(","):
                break
            self.next()
        self.op(")")
        self.op("=>")
        if self.tok.kind == NEWLINE:
            body = self.block()
        else:
            self.enter()
            body = [self.statement()]
            while self.is_op(","):
                self.next()
                body.append(self.statement())
            self.depth -= 1
        return FuncDef(name.span._to(body[-1].span), name.text, params, body)

    def import_(self) -> Import:
        first = self.next()
        words = []
        while self.tok.kind != NEWLINE:
            words.append(self.next().text)
        return Import(first.span._to(self.last), "".join(words))

    def typedef(self) -> TypeDef:
        word, name = self.next(), self.name()
        self.next()  # the end of the line
        if self.tok.kind != INDENT:
            raise PineSyntaxError(f"expected the fields of `{name.text}`", self.tok.span, "indent by four spaces")
        depth = 0
        while True:
            t = self.next()
            depth += (t.kind == INDENT) - (t.kind == DEDENT)
            if depth == 0:
                break
        return TypeDef(word.span._to(name.span), word.text, name.text)

    def structure(self):
        t = self.next()
        self.enter()
        node = getattr(self, "_" + t.text)(t)
        self.depth -= 1
        return node

    def _if(self, t):
        cond = self.expr()
        branches, other = [(cond, self.block())], None
        while self.is_word("else"):
            self.next()
            if self.is_word("if"):
                self.next()
                c = self.expr()
                branches.append((c, self.block()))
            else:
                other = self.block()
                break
        last = (other or branches[-1][1])[-1]
        return If(t.span._to(last.span), branches, other)

    def _for(self, t):
        if self.is_op("["):
            names = self.name_list() or self.fail("a list of names")
        else:
            n = self.name("the loop variable")
            if self.is_op("="):
                self.next()
                a = self.expr()
                if not self.is_word("to"):
                    self.fail("`to`")
                self.next()
                b = self.expr()
                step = None
                if self.is_word("by"):
                    self.next()
                    step = self.expr()
                body = self.block()
                return For(t.span._to(body[-1].span), n.text, a, b, step, body)
            names = [(n.text, n.span)]
        if not self.is_word("in"):
            self.fail("`=` or `in`")
        self.next()
        v = self.expr()
        body = self.block()
        return ForIn(t.span._to(body[-1].span), names, v, body)

    def _while(self, t):
        cond = self.expr()
        body = self.block()
        return While(t.span._to(body[-1].span), cond, body)

    def _switch(self, t):
        subject = None if self.tok.kind == NEWLINE else self.expr()
        if self.tok.kind != NEWLINE:
            self.fail("the end of the line")
        self.next()
        if self.tok.kind != INDENT:
            raise PineSyntaxError("expected the cases of `switch`", self.tok.span, "indent the cases by four spaces")
        self.next()
        cases = []
        while self.tok.kind != DEDENT:
            value = None if self.is_op("=>") else self.expr()
            self.op("=>")
            if self.tok.kind == NEWLINE:
                cases.append((value, self.block()))
            else:
                cases.append((value, self.line()))
        self.next()
        return Switch(t.span._to(cases[-1][1][-1].span), subject, cases)

    # expressions
    def expr(self):
        self.enter()
        e = self.binary(0)
        if self.is_op("?"):
            self.next()
            a = self.expr()
            self.op(":")
            b = self.expr()
            e = self.grown(Ternary(e.span._to(b.span), e, a, b), e, a, b)
        self.depth -= 1
        return e

    def binary(self, level):
        if level == len(_LEVELS):
            return self.unary()
        e = self.binary(level + 1)
        words = _LEVELS[level]
        while (self.is_word(*words) if level < 2 else self.is_op(*words)):
            op = self.next().text
            r = self.binary(level + 1)
            e = self.grown(Binary(e.span._to(r.span), op, e, r), e, r)
        return e

    def unary(self):
        if self.is_op("-", "+") or self.is_word("not"):
            t = self.next()
            self.enter()
            v = self.unary()
            self.depth -= 1
            return self.grown(Unary(t.span._to(v.span), t.text, v), v)
        return self.postfix()

    def template(self) -> bool:
        """Skips ``<type>`` before a call's bracket (``array.new<float>(5)``); nothing read when it isn't one."""
        start, depth = self.at, self.depth
        self.next()
        while self.type_name() is not None:
            if self.is_op(","):
                self.next()
                continue
            if self.is_op(">") and self.peek().kind == OP and self.peek().text == "(":
                self.next()
                return True
            break
        self.at, self.depth = start, depth
        return False

    def postfix(self):
        e = self.primary()
        while True:
            if self.is_op("."):
                self.next()
                n = self.next()
                if n.kind != NAME:
                    self.at -= 1
                    self.fail("a name after `.`")
                span = e.span._to(n.span)
                e = Name(span, f"{e.id}.{n.text}") if isinstance(e, Name) else self.grown(Attr(span, e, n.text), e)
            elif self.is_op("["):
                self.next()
                i = self.expr()
                end = self.op("]")
                e = self.grown(Hist(e.span._to(end.span), e, i), e, i)
            elif self.is_op("(") or (self.is_op("<") and isinstance(e, Name) and self.template()):
                template = self.toks[self.at - 1].text == ">"
                self.next()
                args, kwargs = [], {}
                while not self.is_op(")"):
                    if self.tok.kind == NAME and self.peek().kind == OP and self.peek().text == "=":
                        k = self.next()
                        self.next()
                        if k.text in kwargs:
                            raise PineSyntaxError(f"the argument `{k.text}` is given twice", k.span, "given again")
                        kwargs[k.text] = self.expr()
                    else:
                        if kwargs:
                            self.fail("a named argument (positional ones come first)")
                        args.append(self.expr())
                    if not self.is_op(","):
                        break
                    self.next()
                end = self.op(")")
                e = self.grown(Call(e.span._to(end.span), e, args, kwargs, template), e, *args, *kwargs.values())
            else:
                return e

    def primary(self):
        t = self.tok
        if t.kind == NUM:
            self.next()
            if not t.text.isdigit() and float(t.text) in (float("inf"),):
                raise PineSyntaxError("this number is too large", t.span, "too large")
            if t.text.isdigit() and len(t.text) > 18:
                raise PineSyntaxError("this whole number is too large", t.span, "at most 18 digits")
            return Num(t.span, t.text)
        if t.kind == STR:
            self.next()
            return Str(t.span, t.text[1:-1])
        if t.kind == COLOR:
            self.next()
            return Color(t.span, t.text)
        if t.kind == NAME and t.text in ("true", "false"):
            self.next()
            return Bool(t.span, t.text == "true")
        if t.kind == NAME and t.text not in KEYWORDS:
            self.next()
            return Name(t.span, t.text)
        if t.kind == OP and t.text == "(":
            self.next()
            e = self.expr()
            self.op(")")
            return e
        if t.kind == OP and t.text == "[":
            self.next()
            items = [self.expr()]
            while self.is_op(","):
                self.next()
                items.append(self.expr())
            end = self.op("]")
            return self.grown(Tuple(t.span._to(end.span), items), *items)
        self.fail("a value")


def parse(source: str) -> Script:
    """The script's tree. Raises ``PineSyntaxError`` on anything that isn't Pine."""
    lines = source_lines(source)
    version, line = find_version(lines)
    return Script(version, line, _Parser(tokenize(lines)).script(), lines)


def children(node) -> list:
    """The expression nodes directly under an expression."""
    if isinstance(node, Attr):
        return [node.value]
    if isinstance(node, Call):
        return [node.func, *node.args, *node.kwargs.values()]
    if isinstance(node, Hist):
        return [node.value, node.offset]
    if isinstance(node, Unary):
        return [node.value]
    if isinstance(node, Binary):
        return [node.left, node.right]
    if isinstance(node, Ternary):
        return [node.cond, node.then, node.other]
    if isinstance(node, Tuple):
        return list(node.items)
    return []


def walk(node):
    """Every expression node under ``node``, itself first."""
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        stack.extend(reversed(children(n)))
