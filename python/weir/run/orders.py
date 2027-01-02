"""Order ids (design 0031, §3.2) and the rows a step is written as.

0031 isn't built, so the runner computes its ids here (design 0034, §5), on designs that came after it too. An order's
*base* id is a hash of the program, the order's decision (the anchor), its instrument and its reason; what is sent is
``base.N``, with N the bars from the anchor to the bar it is sent on. The anchor is a bar's own timestamp, the only
time a backtest of the log has:

* an entry: the bar it was first listed on, for as long as every bar lists it and the broker still holds it. The broker
  lets go of an entry when it tries to fill it, whether that fills all of it, part of it or nothing (0021, 0022): one
  listed after that is another order. A market entry is tried at the next bar with prices, so it lasts longer only over
  bars without any. A resting one lasts until its level is reached: a request that was refused, or that moves its level,
  leaves it the same order. A stop-limit whose stop was passed goes on as a limit, the same order; one asked for again
  from then on, at that very close too, waits for its stop anew and is another. So is an entry on the other side;
* an add to a position (0036, phase 5): as an entry, with its number in the position in its reason;
* a market exit, an account flatten, a portfolio's liquidation: the bar it was first listed on;
* a rebalance: its step;
* a stop, a target, an account level, a carried rest (0021): the entry's anchor, so a stop can go out with its entry. A
  stop, a target or an account level may fill on its entry's own bar, before any bar lists it. Of several targets
  (0036, phase 5) each is an order of its own, with its leg's number in its reason from the second on. One that was 0
  units until an add made it larger may fill on the add's own bar, before any bar lists it;
* a market-on-close, a delisting: the bar itself;
* a strategy's liquidation (0022): the bar before, whose close set the level.

Two orders of a run can't have one key. An instrument has at most one entry, one market exit and one of each bracket at
a time, each reason that can share an anchor with another is a different word (an account rule's level is
``account_level``, its flatten ``account``), and an entry's anchor is never used twice, because the broker's
attempt to fill an entry ends it.
The hash can still collide, with a chance of about n^2 / 2^65 for n orders.

**Private** (design 0042, D2): this path, and what is here, may change in any release.
Use ``from weir.run import ...``.
"""

from __future__ import annotations

import json
import math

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


INTENT_FIELDS = ("type", "side", "reason", "qty", "price", "limit", "id")
AT_CLOSE = ("close", "flat_time")
LEVEL = "account_level"  # the id's reason for the account level: a flatten decided on its anchor bar is `account` too


def leg_reason(reason, order) -> str:
    """An id's reason for a stop or a target: the target's own, then ``target2`` and ``target3`` for the later legs."""
    leg = order.get("leg", 1)
    return reason if leg == 1 else f"{reason}{leg}"


class StrategyOrders:
    """One instrument of a strategy, step by step: its orders and fills with their ids and quantities."""

    def __init__(self, fingerprint: int, instrument: str):
        self.fp, self.instrument = fingerprint, instrument
        self.i = -1                # this instrument's bars so far, less one
        self.last = None           # (t, i) of the bar before
        self.position = 0.0
        self.entry = None          # (anchor, the order, its id's reason) of the entry listed on the bar before
        self.exit = None           # (anchor, reason) of the market exit listed on the bar before
        self.trade = None          # the open trade's anchor: its entry's
        self.resting = False       # an exit was cut and its rest is carried (0021)

    def _id(self, anchor, reason, i) -> str:
        return order_id(self.fp, anchor[0], self.instrument, reason, i - anchor[1])

    def step(self, t: int, step, bar: dict, split: float = 1.0) -> tuple:
        """``(orders, fills)`` of one bar, ``bar`` its inputs: dicts with ``id``, ``reason``, ``type``, ``side``,
        ``qty``, ``price``..."""
        self.i += 1
        over = self.entry is not None and self._entry_over(step, bar, split)
        now = (t, self.i)
        fills = self._fills(now, step, split)
        if over:
            self.entry = None
        orders = self._orders(now, step)
        self.last, self.position = now, step.values["position"]
        if self.position == 0.0:
            self.trade, self.resting = None, False
        return orders, fills

    def _entry_over(self, step, bar, split) -> bool:
        """Whether the broker let go of the entry listed on the bar before, by trying to fill it on this one. Most tries
        show in the outputs. One whose size came to nothing doesn't (a ``risk()`` size without a stop, a percentage of
        no equity), so the level is compared with the bar as the broker does. A stop-limit whose stop is passed is a
        limit from here on (``self.entry``), so one listed as a stop-limit at this close was asked for anew."""
        o, h, l, c = (bar[k] for k in ("open", "high", "low", "close"))
        if math.isnan(o + h + l + c):
            return False  # a bar without prices is skipped whole
        it, v = self.entry[1], step.values
        if it["type"] == "market":
            return True
        if (any(f["kind"] in ("entry", "add") for f in step.expected_fills) or not math.isnan(v["entry_req"])
                or v["margin_capped"] != 0.0):
            return True
        # flat when the entry is looked at: before the bar, or once an account rule closed the position at its open
        looked = self.position != 0.0 and it["reason"] == "add"  # an add is looked at while its position is held
        flat = looked or self.position == 0.0 or v.get("flat_gap", 0.0) != 0.0 or (
            self.exit is not None and self.exit[1] == "account")
        if not flat or v.get("cost_stale", 0.0) != 0.0:
            return False  # not looked at (0039). A request refused for a stale cost lists nothing
        up = 1.0 if it["side"] > 0 else -1.0  # a sell is a buy upside down
        o, h, l = (o, h, l) if up > 0.0 else (-o, -l, -h)
        stop = up * it["price"] / split if it["type"] != "limit" else None
        cap = up * it.get("limit", it["price"]) / split if it["type"] != "stop" else math.inf
        if stop is not None and o <= cap:
            reached = h >= stop
        else:  # a limit, or a stop-limit whose open passed both: a limit from there
            reached = l <= cap
            self.entry = (self.entry[0], {**it, "type": "limit"}, self.entry[2])
        # reached, but refused by an account rule (0037): it keeps resting
        return reached and v.get("rule_refused", 0.0) == 0.0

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
                anchor, order = self.entry[:2] if self.entry is not None else (before, {"type": "market"})
                typ, self.trade, self.resting = order["type"], anchor, False
                self.exit = None  # an exit listed from here on is the new trade's
            elif kind == "add":
                anchor, order, reason = self.entry
                typ = order["type"]
            elif kind == "reverse":  # the reversing entry's own order closes the old position first
                anchor, reason = (self.entry[0] if self.entry is not None else before), "entry"
            elif kind in ("stop", "target"):
                anchor, typ = self.trade or before, "stop" if kind == "stop" else "limit"
                reason = leg_reason(kind, f)
            elif kind == "rest":
                anchor = self.trade or before
            elif kind in AT_CLOSE:
                anchor, sent = now, self.i
                if kind == "flat_time" and self.exit is not None and self.exit[1] == "flat_time":
                    anchor, sent = self.exit[0], self.i - 1  # listed after a row without prices, for this open
                # the flat-by flatten after a gap is at the open (W0962), unless a late reversal made it a gap
                late = step.values.get("flat_gap", 0.0) != 0.0 and math.isnan(step.values["entry_price"])
                typ = "market" if kind == "flat_time" and late else "moc"
            elif kind == "account" and not (self.exit is not None and self.exit[1] == "account"):
                anchor, typ, reason = self.trade or before, "stop", LEVEL  # the account level, hit inside the bar
            elif kind in ("exit", "account"):
                anchor = self.exit[0] if self.exit is not None else before
                if "exit_size" in step.values:
                    self.exit = None  # a part of the position (0036, phase 5): the next one is another order
            else:  # a liquidation
                anchor = before
            out.append(self._fill_row(f, self._id(anchor, reason, sent), typ, q))
        return out

    @staticmethod
    def _fill_row(f, oid, typ, q):
        extra = {k: v for k, v in f.items() if k not in ("kind", "qty", "price", "id")}  # "id": the live layer's (0031)
        return {"id": oid, "reason": f["kind"], "type": typ, "side": side(q), "qty": abs(q), "price": f["price"],
                "more": extra}

    def _orders(self, now, step) -> list:
        out = []
        entry = exit_ = None
        if any(u["kind"] != "entry" for u in step.unfilled):
            self.resting = True
        # an entry that waits for a newer cost (`Costs(max_age=)`) isn't in the intents: the record goes on listing it
        for it in [*getattr(step, "_waiting", ()), *step.intents]:
            reason, typ = it["reason"], it["type"]
            if reason in ("entry", "add"):
                was = self.entry[1] if self.entry is not None else None
                # a limit that is a stop-limit now was asked for anew: its stop must be passed again
                if reason == "add":
                    reason = f"add{int(step.values['entries'])}"
                same = (was is not None and was["side"] == it["side"] and self.entry[2] == reason
                        and (was["type"], typ) != ("limit", "stop_limit"))
                anchor = self.entry[0] if same else now
                # without the live layer's own id (0031), which a backtest's hasn't: this is in a run's state-day.json
                entry = (anchor, {k: v for k, v in it.items() if k != "id"} if "id" in it else it, reason)
            elif reason == "exit" and self.resting:
                anchor, reason = self.trade or now, "rest"
            elif typ == "market":  # an exit, or an account rule's flatten
                anchor = self.exit[0] if self.exit is not None and self.exit[1] == reason else now
                exit_ = (anchor, reason)
            else:  # a stop, a target, the account level
                anchor, reason = self.trade or now, LEVEL if reason == "account" else leg_reason(reason, it)
            out.append(self._order_row(it, self._id(anchor, reason, self.i), anchor))
        for it in step.on_close:
            out.append(self._order_row(it, self._id(now, it["reason"], self.i)))
        self.entry, self.exit = entry, exit_
        return out

    def _order_row(self, it, oid, anchor=None):
        s = it.get("side")  # a market-on-close has none
        link = {} if anchor is None else {"link": order_id(self.fp, anchor[0], self.instrument, "entry")[:-2]}
        return {**link, "id": oid, "reason": it["reason"], "type": it["type"], "side": None if s is None else side(s),
                "qty": it.get("qty"), "price": it.get("price"), "limit": it.get("limit"),
                "more": {k: v for k, v in it.items() if k not in INTENT_FIELDS}}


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

