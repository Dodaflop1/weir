"""Order ids (design 0031, §3.2) and the rows a step is written as.

0031 isn't built, so the runner computes its ids here (design 0034, §5), on designs that came after it too. An order's
*base* id is a hash of the program, the order's decision (the anchor), its instrument and its reason; what is sent is
``base.N``, with N the bars from the anchor to the bar it is sent on. The anchor is a bar's own timestamp, the only
time a backtest of the log has:

* a market entry: the bar it is listed on, always. It is for the next open and no later one, so an entry listed again
  is another order, whether the first filled, was cut (0021) or was refused (0022, 0037, 0039);
* a resting entry: the bar it was first listed on, for as long as every bar lists it with the same side and type (a
  moved level is the same order, amended), and nothing of it has filled, been cut or been refused;
* a market exit, an account flatten, a portfolio's liquidation: the bar it was first listed on;
* a rebalance: its step;
* a stop, a target, an account level, a carried rest (0021): the entry's anchor, so a stop can go out with its entry;
* a market-on-close, a delisting: the bar itself;
* a strategy's liquidation (0022): the bar before, whose close set the level.

Two orders of a run can't have one key. An instrument has at most one entry, one market exit and one of each bracket at
a time, each reason that can share an anchor with another is a different word (an account rule's level is
``account_level``, its flatten ``account``), and an entry's anchor is never used twice: a fill, a cut or a refusal ends
the entry.
The hash can still collide, with a chance of about n^2 / 2^65 for n orders.
"""

from __future__ import annotations

import json

from ..snapshot import fnv1a

_BASE32 = "0123456789abcdefghjkmnpqrstvwxyz"  # Crockford's, lower case


def order_id(fingerprint: int, t_us: int, instrument: str, reason: str, n: int = 0) -> str:
    """The client order id of design 0031, §3.2: ``w``, 13 characters, ``.N``. The key's parts are joined by ``|``."""
    h = fnv1a(f"{fingerprint:016x}|{int(t_us)}|{instrument}|{reason}".encode("utf-8"))
    return "w" + "".join(_BASE32[(h >> s) & 31] for s in range(60, -1, -5)) + f".{n}"


def side(q) -> str:
    return "buy" if q > 0 else "sell"


def more(d: dict) -> str:
    """The rest of an order's or a fill's fields as JSON, the floats exact; empty for none."""
    return json.dumps(d, sort_keys=True, separators=(",", ":")) if d else ""


INTENT_FIELDS = ("type", "side", "reason", "qty", "price", "limit")
AT_CLOSE = ("close", "flat_time")
REFUSALS = ("borrow_refused", "stop_limit_refused", "cost_refused", "rule_refused", "margin_capped", "zero_size")
LEVEL = "account_level"  # the id's reason for the account level: a flatten decided on its anchor bar is `account` too


class StrategyOrders:
    """One instrument of a strategy, step by step: its orders and fills with their ids and quantities."""

    def __init__(self, fingerprint: int, instrument: str):
        self.fp, self.instrument = fingerprint, instrument
        self.i = -1                # this instrument's bars so far, less one
        self.last = None           # (t, i) of the bar before
        self.position = 0.0
        self.entry = None          # (anchor, (type, side)) of the entry listed on the bar before
        self.exit = None           # (anchor, reason) of the market exit listed on the bar before
        self.trade = None          # the open trade's anchor: its entry's
        self.resting = False       # an exit was cut and its rest is carried (0021)

    def _id(self, anchor, reason, i) -> str:
        return order_id(self.fp, anchor[0], self.instrument, reason, i - anchor[1])

    def step(self, t: int, step, split: float = 1.0) -> tuple:
        """``(orders, fills)`` of one bar: dicts with ``id``, ``reason``, ``type``, ``side``, ``qty``, ``price``..."""
        self.i += 1
        now = (t, self.i)
        fills = self._fills(now, step, split)
        if self._entry_over(step):
            self.entry = None
        orders = self._orders(now, step)
        self.last, self.position = now, step.values["position"]
        if self.position == 0.0:
            self.trade, self.resting = None, False
        return orders, fills

    @staticmethod
    def _entry_over(step) -> bool:
        """Whether this bar ended the entry listed before it: filled, even in part (a reversal's closing half too),
        cut, or refused."""
        v = step.values
        return (any(f["kind"] in ("entry", "reverse") for f in step.expected_fills)
                or any(u["kind"] == "entry" for u in step.unfilled) or any(v.get(c, 0.0) > 0.0 for c in REFUSALS))

    def _fills(self, now, step, split) -> list:
        out = []
        pos = self.position * split
        before = self.last if self.last is not None else now
        for f in step.expected_fills:
            kind = f["kind"]
            q = f["qty"] if "qty" in f else -pos
            pos = pos + q
            reason, typ = kind, "market"
            sent = self.i - 1  # whatever fills on this bar was sent on the one before, but for a market-on-close
            if kind == "entry":
                anchor, what = self.entry if self.entry is not None else (before, ("market", 0))
                typ, self.trade, self.resting = what[0], anchor, False
                self.exit = None  # an exit listed from here on is the new trade's
            elif kind == "reverse":  # the reversing entry's own order closes the old position first
                anchor, reason = (self.entry[0] if self.entry is not None else before), "entry"
            elif kind in ("stop", "target"):
                anchor, typ = self.trade or before, "stop" if kind == "stop" else "limit"
            elif kind == "rest":
                anchor = self.trade or before
            elif kind in AT_CLOSE:
                anchor, sent = now, self.i
                # the flat-by flatten after a gap is at the open (W0962)
                typ = "market" if kind == "flat_time" and step.values.get("flat_gap", 0.0) != 0.0 else "moc"
            elif kind == "account" and not (self.exit is not None and self.exit[1] == "account"):
                anchor, typ, reason = self.trade or before, "stop", LEVEL  # the account level, hit inside the bar
            elif kind in ("exit", "account"):
                anchor = self.exit[0] if self.exit is not None else before
            else:  # a liquidation
                anchor = before
            extra = {k: v for k, v in f.items() if k not in ("kind", "qty", "price")}
            out.append({"id": self._id(anchor, reason, sent), "reason": kind, "type": typ, "side": side(q),
                        "qty": abs(q), "price": f["price"], "more": extra})
        return out

    def _orders(self, now, step) -> list:
        out = []
        entry = exit_ = None
        if any(u["kind"] != "entry" for u in step.unfilled):
            self.resting = True
        for it in step.intents:
            reason, typ = it["reason"], it["type"]
            if reason == "entry":
                what = (typ, it["side"])
                same = typ != "market" and self.entry is not None and self.entry[1] == what
                anchor = self.entry[0] if same else now
                entry = (anchor, what)
            elif reason == "exit" and self.resting:
                anchor, reason = self.trade or now, "rest"
            elif typ == "market":  # an exit, or an account rule's flatten
                anchor = self.exit[0] if self.exit is not None and self.exit[1] == reason else now
                exit_ = (anchor, reason)
            else:  # a stop, a target, the account level
                anchor, reason = self.trade or now, LEVEL if reason == "account" else reason
            out.append({"id": self._id(anchor, reason, self.i), "reason": it["reason"], "type": typ,
                        "side": side(it["side"]), "qty": it.get("qty"), "price": it.get("price"),
                        "limit": it.get("limit"),
                        "more": {k: v for k, v in it.items() if k not in INTENT_FIELDS}})
        for it in step.on_close:
            out.append({"id": self._id(now, it["reason"], self.i), "reason": it["reason"], "type": it["type"],
                        "side": None, "qty": None, "price": None, "limit": None, "more": {}})
        self.entry, self.exit = entry, exit_
        return out


class PortfolioOrders:
    """A portfolio, step by step: every instrument's orders and fills with their ids. N counts cross-sections: a
    liquidation is listed again on each, for an instrument with no bar too."""

    def __init__(self, fingerprint: int):
        self.fp = fingerprint
        self.i = -1
        self.sent: dict = {}         # instrument -> the id sent on the step before
        self.liquidating: dict = {}  # instrument -> (t, i): the step its liquidation was first listed on

    def step(self, t: int, step) -> tuple:
        """``(orders, fills)``: dicts as ``StrategyOrders.step``'s, with their ``instrument``."""
        self.i += 1
        fills, orders = [], []
        for inst, f in step.expected_fills.items():
            fills.append(self._fill(inst, f, self.sent.get(inst) or order_id(self.fp, t, inst, f.reason)))
        for inst, f in step.delist_closes.items():
            fills.append(self._fill(inst, f, order_id(self.fp, t, inst, "delist"), "moc"))
        self.sent = {}
        for inst, it in step.intents.items():
            anchor = (t, self.i)
            if it.reason == "liquidation":
                anchor = self.liquidating.setdefault(inst, anchor)
            self.sent[inst] = oid = order_id(self.fp, anchor[0], inst, it.reason, self.i - anchor[1])
            orders.append({"instrument": inst, "id": oid, "reason": it.reason, "type": "market", "side": side(it.qty),
                           "qty": abs(it.qty), "price": None, "limit": None, "more": {"weight": it.weight}})
        return orders, fills

    @staticmethod
    def _fill(inst, f, oid, typ="market") -> dict:
        return {"instrument": inst, "id": oid, "reason": f.reason, "type": typ, "side": side(f.qty),
                "qty": abs(f.qty), "price": f.price, "more": {"cost": f.cost}}


def number(x) -> str:
    """A float as its shortest exact decimal (``nan`` for a missing value); empty for None."""
    return "" if x is None else repr(float(x))

