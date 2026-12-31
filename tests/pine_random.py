"""Random Pine strategies for the differential test (design 0033, §9.2): expressions, `if` nests, state variables,
loops, functions and the order shapes the importer reads. Every script is well-typed Pine."""

import random
import re


class Script:
    """One script. ``conditional`` also puts calls with history where Pine runs them only on some bars."""

    def __init__(self, seed: int, conditional: bool = False, head: tuple = (), given: tuple = ()):
        """``head`` are lines to start with, and ``given`` the prices they declare."""
        self.r = random.Random(seed)
        self.version = self.r.choice((5, 6))
        self.conditional = conditional
        self.lines: list[str] = []
        self.vars = {"P": [], "R": [], "B": []}        # assigned on every bar
        self.state = {"P": [], "R": [], "B": []}       # may be assigned again
        self.count = 0
        self.hist = True                               # whether a call with history may stand here
        self.local: dict[str, list] = {"P": [], "R": [], "B": []}
        self.functions: list[tuple] = []
        self.used: set[str] = set()
        self.head = head
        self.vars["P"] += given

    def pick(self, *options):
        return self.r.choice(options)()

    def new(self, letter: str) -> str:
        self.count += 1
        if self.vars["P"] and self.r.random() < 0.15:      # names the output might want for itself
            some = self.r.choice([v for vs in self.vars.values() for v in vs])
            name = self.r.choice(("on", "started", "when", "value", "cond", f"{some}_prev", f"{some}_prev2", f"{some}_2",
                                  f"{some}_ok", f"{some}_in", f"{some}_0", f"_{some}"))
            if name not in self.used:
                self.used.add(name)
                return name
        return f"{letter}{self.count}"

    # --- expressions ---
    def price(self, d=2) -> str:
        r = self.r
        atoms = [lambda: r.choice(("open", "high", "low", "close", "hl2", "hlc3")),
                 lambda: f"{r.choice(('open', 'high', 'low', 'close'))}[{r.randint(0, 4)}]"]
        known = self.vars["P"] + self.local["P"]
        if known:
            atoms += [lambda: r.choice(known)] * 3
        if self.vars["P"]:
            atoms.append(lambda: f"{r.choice(self.vars['P'])}[{r.randint(1, 3)}]")
        if d <= 0:
            return self.pick(*atoms)
        some = atoms + [
            lambda: f"({self.price(d - 1)} {r.choice('+-')} {r.choice((0.25, 0.5, 1, 2))})",
            lambda: f"math.{r.choice(('max', 'min'))}({self.price(d - 1)}, {self.price(d - 1)})",
            lambda: f"({self.bool(d - 1)} ? {self.branch(self.price, d - 1)} : {self.branch(self.price, d - 1)})",
            lambda: f"nz({self.price(d - 1)}, {self.price(d - 1)})",
            lambda: f"{self.price(d - 1)} * {r.choice((0.5, 1.01, 2))}",
            lambda: f"math.avg({self.price(d - 1)}, {self.price(d - 1)})"]
        if self.may():
            some += [lambda: f"ta.{r.choice(('sma', 'ema', 'rma', 'wma', 'highest', 'lowest'))}({self.price(d - 1)}, "
                             f"{r.randint(1, 9)})",
                     lambda: f"ta.atr({r.randint(1, 8)})", lambda: f"ta.valuewhen({self.bool(d - 1)}, "
                             f"{self.price(d - 1)}, 0)", lambda: f"fixnan({self.price(d - 1)})"] * 2
        if self.functions and self.hist:
            some.append(lambda: f"{r.choice(self.functions)[0]}({self.price(d - 1)}, {self.price(0)})")
        return self.pick(*some)

    def may(self) -> bool:
        return self.hist or self.conditional and self.r.random() < 0.4

    def branch(self, kind, d) -> str:
        """An expression where only some bars run."""
        before, self.hist = self.hist, False
        out = kind(d)
        self.hist = before
        return out

    def ratio(self, d=2) -> str:
        r = self.r
        atoms = [lambda: str(r.choice((0, 1, 2, 3, 0.5, 1.5)))]
        known = self.vars["R"] + self.local["R"]
        if known:
            atoms += [lambda: r.choice(known)] * 4
        if self.vars["R"]:
            atoms.append(lambda: f"{r.choice(self.vars['R'])}[{r.randint(1, 2)}]")
        if d <= 0:
            return self.pick(*atoms)
        some = atoms + [
            lambda: f"({self.ratio(d - 1)} {r.choice('+-*')} {self.ratio(d - 1)})",
            lambda: f"{self.price(d - 1)} / {self.price(0)}",
            lambda: f"({self.bool(d - 1)} ? {self.branch(self.ratio, d - 1)} : {self.branch(self.ratio, d - 1)})",
            lambda: f"nz({self.ratio(d - 1)})", lambda: f"math.abs({self.ratio(d - 1)})",
            lambda: f"-({self.ratio(d - 1)})"]
        if self.may():
            some += [lambda: f"ta.rsi({self.price(d - 1)}, {r.randint(2, 9)}) / 20",
                     lambda: f"ta.barssince({self.bool(d - 1)})"] * 2
        return self.pick(*some)

    def bool(self, d=2) -> str:
        r = self.r
        op = lambda: r.choice(("<", ">", "<=", ">=", "<", ">", "==", "!="))  # noqa: E731
        some = [lambda: f"{self.price(max(d - 1, 0))} {op()} {self.price(max(d - 1, 0))}"] * 3 + [
            lambda: f"{self.nonconstant(max(d - 1, 0))} {op()} {self.ratio(max(d - 1, 0))}"]
        known = self.vars["B"] + self.local["B"]
        if known:
            some += [lambda: r.choice(known)] * 3
        if self.vars["B"]:
            some.append(lambda: f"{r.choice(self.vars['B'])}[{r.randint(1, 2)}]")
        if d > 0:
            some += [lambda: f"not ({self.bool(d - 1)})", self.both(d), self.both(d),
                     lambda: f"na({self.price(d - 1)})"]
            if self.may():
                some += [lambda: f"ta.{r.choice(('crossover', 'crossunder', 'cross'))}({self.price(d - 1)}, "
                                 f"{self.price(d - 1)})"] * 2
        return self.pick(*some)

    def nonconstant(self, d) -> str:
        return f"(close / open + {self.ratio(d)})"

    def both(self, d):
        def make():
            left = self.bool(d - 1)
            right = self.branch(self.bool, d - 1) if self.version == 6 else self.bool(d - 1)
            return f"({left} {self.r.choice(('and', 'or'))} {right})"
        return make

    def of(self, kind, d=2) -> str:
        return {"P": self.price, "R": self.ratio, "B": self.bool}[kind](d)

    # --- statements ---
    def put(self, text, indent=0) -> None:
        self.lines.append("    " * indent + text)

    def plain(self) -> None:
        kind = self.r.choice("PPRB")
        name = self.new(kind.lower())
        self.put(f"{name} = {self.of(kind)}")
        self.vars[kind].append(name)
        if self.r.random() < 0.4:
            self.state[kind].append(name)

    def persistent(self) -> None:
        kind = self.r.choice("PRRB")
        name = self.new("v" + kind.lower())
        first = {"P": ("na", "na", "close", "100.0"), "R": ("0", "0", "1.5", "na"), "B": ("false", "true")}[kind]
        word = {"P": "float ", "R": "float ", "B": "bool "}[kind]
        self.put(f"var {word}{name} = {self.r.choice(first)}")
        self.vars[kind].append(name)
        self.state[kind].append(name)
        self.writes(name, kind)

    def recursive(self) -> None:
        kind = self.r.choice("PR")
        name = self.new("s" + kind.lower())
        self.put(f"{name} = {'0.0' if kind == 'R' or self.r.random() < 0.5 else 'close'}")
        back = self.r.choice((f"nz({name}[1], {self.of(kind, 0)})", f"{name}[1]", f"nz({name}[{self.r.randint(1, 3)}])"))
        body = {"P": lambda: self.r.choice((f"math.max({back}, {self.price(1)})", f"({back} + {self.price(1)}) / 2",
                                            f"{self.price(1)} > {back} ? {self.branch(self.price, 1)} : {back}")),
                "R": lambda: self.r.choice((f"{self.bool(1)} ? {back} + 1 : 0", f"{back} * 0.5 + {self.ratio(1)}"))}
        self.put(f"{name} := {body[kind]()}")
        self.vars[kind].append(name)
        self.state[kind].append(name)

    def writes(self, name=None, kind=None) -> None:
        """An `if` that assigns state."""
        self.put(f"if {self.bool()}")
        self.block(1, name, kind)
        for _ in range(self.r.randint(0, 2)):
            if self.r.random() < 0.5:
                before, self.hist = self.hist, False
                test = self.bool(1)
                self.hist = before
                self.put(f"else if {test}")
            else:
                self.put("else")
                self.block(1, name, kind)
                break
            self.block(1, name, kind)

    def block(self, indent, name=None, kind=None) -> None:
        before, self.hist = self.hist, False
        saved = {k: list(v) for k, v in self.local.items()}
        for i in range(self.r.randint(1, 3)):
            roll = self.r.random()
            if roll < 0.2:
                k = self.r.choice("PRB")
                local = self.new("t" + k.lower())
                self.put(f"{local} = {self.of(k, 1)}", indent)
                self.local[k].append(local)
            elif roll < 0.35 and indent < 3:
                self.put(f"if {self.bool(1)}", indent)
                self.block(indent + 1, name, kind)
            else:
                k = kind if kind and (i == 0 or self.r.random() < 0.5) else self.r.choice("PRB")
                if name and k == kind:
                    target = name
                elif self.state[k]:
                    target = self.r.choice(self.state[k])
                else:
                    self.put(f"{self.new('u')} = close", indent)
                    continue
                value = "na" if self.r.random() < 0.1 and k != "B" else self.of(k, 1)
                if k == "R" and self.r.random() < 0.4:
                    self.put(f"{target} += {self.r.choice((1, 2, 0.5))}", indent)
                else:
                    self.put(f"{target} := {value}", indent)
        self.local = saved
        self.hist = before

    def loop(self) -> None:
        r = self.r
        kind = r.choice("RB")
        name = self.new("l" + kind.lower())
        self.put(f"{name} = {'0.0' if kind == 'R' else self.bool(1)}")
        a, b = r.choice(((0, 3), (1, 4), (3, 0), (0, 4)))
        self.put(f"for i = {a} to {b}" + (" by 2" if r.random() < 0.2 else ""))
        x, y = r.choice(("close", "low", *self.vars["P"])), r.choice(("open", "high", *self.vars["P"]))
        test = f"{x}[i] {r.choice('<>')} {y}[i{r.choice(('', ' + 1'))}]"
        if kind == "R":
            self.put(f"{name} {r.choice(('+=', '-='))} {test} ? 1 : 0", 1)
        else:
            self.put(f"{name} := {name} {r.choice(('and', 'or'))} {test}", 1)
            if r.random() < 0.5:
                self.put(f"if i < {b} and i > 0", 1)
                self.put(f"{name} := not {name}", 2)
        self.vars[kind].append(name)

    def function(self) -> None:
        name = self.new("f")
        body = self.r.choice(("ta.sma(x, 3) + (x - y)", "math.max(x, y[1])", "nz(x[2], y)", None))
        if body:
            self.put(f"{name}(x, y) => {body}")
        else:
            self.put(f"{name}(x, y) =>")
            self.put("m = ta.ema(x, 4)", 1)
            self.put("d = x > m ? 1.0 : -1.0", 1)
            self.put("if y > x", 1)
            self.put("d := d * 2", 2)
            self.put("m + d", 1)
        self.functions.append((name,))

    def value_if(self) -> None:
        name = self.new("w")
        self.put(f"{name} = if {self.bool(1)}")
        if self.r.random() < 0.3:
            self.put(f"if {self.branch(self.bool, 1)}", 1)
            self.put(self.branch(self.price, 1), 2)
            self.put("else", 1)
            self.put(self.branch(self.price, 1), 2)
        else:
            self.put(self.branch(self.price, 1), 1)
        if self.r.random() < 0.6:
            self.put("else")
            self.put(self.branch(self.price, 1), 1)
        self.vars["P"].append(name)

    def again(self) -> None:
        """A variable assigned again at the top level, after others have read it."""
        kind = self.r.choice([k for k in "PRB" if self.state[k]] or ["P"])
        if self.state[kind]:
            self.put(f"{self.r.choice(self.state[kind])} := {self.of(kind, 1)}")
        if self.state["R"] and self.r.random() < 0.3:      # a loop that changes one of them
            name = self.r.choice(self.state["R"])
            self.put(f"for i = 1 to {self.r.randint(1, 3)}")
            self.put(f"{name} := {name} * 0.5 + (close[i] > open[i] ? 1 : 0)", 1)

    # --- orders ---
    def orders(self) -> None:
        r = self.r
        flat = " and strategy.position_size == 0"
        long, short, out = self.name("buy"), self.name("sell"), self.name("leave")
        shape = r.choice(("one", "reverse", "brackets", "both brackets", "relative", "relative both", "limit"))
        if shape in ("one", "relative"):
            guard = r.choice(("", flat))
            self.put(f"if {long}{guard}")
            self.put('strategy.entry("L", strategy.long)', 1)
        if shape in ("reverse", "relative both"):
            for cond, name, side in ((long, "L", "long"), (short, "S", "short")):
                self.put(f"if {cond}")
                self.put(f'strategy.entry("{name}", strategy.{side})', 1)
        if shape == "brackets":
            side = r.choice(("long", "short"))
            s = "-" if side == "long" else "+"
            t = "+" if side == "long" else "-"
            levels = r.choice((f"stop = low {s} 2, limit = high {t} 3", f"stop = close {s} ta1", f"limit = close {t} ta1",
                               f"stop = {self.vars['P'][-1]}, limit = {self.vars['P'][0]}"))
            self.lines.insert(-1, "ta1 = ta.atr(5)")
            self.put(f"if {long}{flat}")
            self.put(f'strategy.entry("E", strategy.{side})', 1)
            self.put(f'strategy.exit("X", "E", {levels})', 1)
        if shape == "both brackets":
            for cond, name, side, s, t in ((long, "L", "long", "-", "+"), (short, "S", "short", "+", "-")):
                self.put(f"if {cond}{flat}")
                self.put(f'strategy.entry("{name}", strategy.{side})', 1)
                self.put(f'strategy.exit("{name}X", "{name}", stop = close {s} {r.choice((1, 2))}, '
                         f'limit = close {t} {r.choice((1, 3))})', 1)
        if shape == "relative":
            self.put(f"if strategy.position_size {r.choice(('>', '!='))} 0")
            self.put('strategy.exit("X", "L", stop = strategy.position_avg_price * (1 - 0.02), '
                     'limit = strategy.position_avg_price * (1 + 3 / 100))', 1)
        if shape == "relative both":
            for name, op, s, t in (("L", ">", "-", "+"), ("S", "<", "+", "-")):
                self.put(f"if strategy.position_size {op} 0")
                self.put(f'strategy.exit("{name}X", "{name}", stop = strategy.position_avg_price * (1 {s} 0.015), '
                         f'limit = strategy.position_avg_price * (1 {t} 0.03))', 1)
        if shape == "limit":
            self.put(f"if {long}")
            self.put(f'strategy.entry("L", strategy.long, limit = {r.choice(("close - 1", "low", "open - 0.5"))})', 1)
        if r.random() < 0.7:
            self.put(f"if {out}")
            self.put("strategy.close_all()", 1)

    def name(self, word) -> str:
        """A condition for an order: a variable, so that calls with history run on every bar."""
        name = self.new(word)
        self.put(f"{name} = {self.bool()}")
        return name

    def text(self) -> str:
        self.put(f"//@version={self.version}")
        self.put('strategy("Random", overlay=true)')
        self.lines += self.head
        for _ in range(self.r.randint(0, 2)):
            self.function()
        makers = [self.plain, self.plain, self.persistent, self.recursive, self.loop, self.value_if, self.writes,
                  self.again, self.again]
        self.plain()
        self.put("p0 = ta.sma(close, 3)")
        self.vars["P"].append("p0")
        for _ in range(self.r.randint(2, 7)):
            self.r.choice(makers)()
        self.orders()
        for i in range(len(self.lines) - 1, 0, -1):       # an order's block may assign state too
            if self.lines[i].startswith("    strategy.entry") and self.r.random() < 0.2:
                kind = self.r.choice([k for k in "PRB" if self.state[k]] or [""])
                if kind:
                    before, self.hist = self.hist, False
                    self.lines.insert(i, f"    {self.r.choice(self.state[kind])} := {self.of(kind, 1)}")
                    self.hist = before
        return "\n".join(self.lines) + "\n"


def script(seed: int, conditional: bool = False) -> str:
    return Script(seed, conditional).text()


_TOKENS = re.compile(r'[A-Za-z_][\w.]*|\d+\.?\d*|[<>=!:+*/-]=?|\[1\]|"[^"]*"|.', re.S)
_NAMES = ("close", "open", "high", "low", "hl2", "volume", "strategy.position_size", "strategy.position_avg_price",
          "close[1]", "na", "true", "false", "0", "1", "2", "5", "(close > open)")


def changed(seed: int, sources: list) -> str:
    """One of ``sources`` with one to three words swapped for others, and sometimes two lines exchanged or repeated."""
    r = random.Random(seed)
    words = _TOKENS.findall(r.choice(sources))
    places = [i for i, w in enumerate(words) if w.strip() and i > 12]
    plain = [w for w in words if re.fullmatch(r"[a-z]\w*", w)]
    for _ in range(r.randint(1, 3)):
        i = r.choice(places)
        w = words[i]
        if w in ("<", ">", "<=", ">=", "==", "!="):
            words[i] = r.choice(("<", ">", "<=", ">=", "==", "!="))
        elif w in ("and", "or"):
            words[i] = r.choice(("and", "or", "and not"))
        elif w in ("+", "-", "*", "/"):
            words[i] = r.choice("+-*/")
        elif re.fullmatch(r"\d+\.?\d*", w):
            words[i] = r.choice(("0", "1", "2", "3", "7", "0.5"))
        elif re.fullmatch(r"[a-z]\w*", w):
            words[i] = r.choice([*plain, *_NAMES])
        elif w in (":=", "="):
            words[i] = r.choice((":=", "="))
    lines = "".join(words).split("\n")
    if r.random() < 0.3:
        a, b = r.randrange(3, len(lines)), r.randrange(3, len(lines))
        lines[a], lines[b] = lines[b], lines[a]
    if r.random() < 0.2:
        lines.insert(r.randrange(3, len(lines)), lines[r.randrange(3, len(lines))])
    return re.sub(r"(commission_value|slippage)\s*=\s*[\d.]+", r"\1 = 0", "\n".join(lines))
