"""Brokers' exported files as a fill record (design 0031, D13): one function per broker.

    from weir.reconcile_adapters import oanda_transactions
    fills = oanda_transactions("private/transactions.json", universe=live.universe)
    rec = reconcile(strategy, live.log, fills)

Each reads files you exported yourself, on this computer: nothing here connects to a broker or takes a key. The numbers
stay the broker's own text. Account numbers and names are never copied. What a file has that a record doesn't hold (a
dividend, a deposit) is counted in ``fills.skipped``.

``universe`` maps the broker's symbols to yours: a list of your names (``"EURUSD"`` finds ``EUR_USD``), or a dict from
the broker's name to yours. ``book`` labels the rows, and ``strict_private=True`` refuses a file git would add, as for
``read_fills``.

**Provisional** (design 0042): the names in ``__all__`` are public, but they may change in a 1.x feature release, with a
changelog entry.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from xml.etree import ElementTree

from . import calendars
from .reconcile import Fills, check_private, iso

__all__ = ["alpaca_activities", "oanda_transactions", "binance_trades", "ibkr_flex"]

_RFC3339 = re.compile(r"(\d{4}-\d\d-\d\d)[T ](\d\d:\d\d:\d\d)(?:\.(\d+))?(Z|[+-]\d\d:?\d\d)")
_FLEX_TIME = re.compile(r"(\d{4})-?(\d\d)-?(\d\d)(?:[;, T]+(\d\d):?(\d\d):?(\d\d))?")
_EPOCH = _dt.datetime(1970, 1, 1, tzinfo=_dt.timezone.utc)


# --- shared -----------------------------------------------------------------------------
class _Rows:
    """The rows of one export as they are found."""

    def __init__(self, universe, book):
        self.rows, self.skipped, self.book = [], {}, book
        self.exact = dict(universe) if isinstance(universe, dict) else {str(u): str(u) for u in universe or ()}
        self.loose: dict = {}
        for k, v in self.exact.items():
            self.loose.setdefault(_plain(k), set()).add(str(v))

    def name(self, symbol) -> str:
        """The user's name for the broker's symbol; the broker's own when none fits, or several do."""
        if symbol in self.exact:
            return str(self.exact[symbol])
        found = self.loose.get(_plain(symbol), ())
        return next(iter(found)) if len(found) == 1 else symbol

    def add(self, kind, time, symbol="", **cells) -> None:
        self.rows.append({"kind": kind, "time": time, "instrument": self.name(symbol) if symbol else "",
                          "book": self.book, **{k: "" if v is None else str(v) for k, v in cells.items()}})

    def skip(self, what) -> None:
        self.skipped[what] = self.skipped.get(what, 0) + 1

    def fills(self) -> Fills:
        try:
            out = Fills._of(self.rows)
        except ValueError as e:  # its lines are this list's, not the broker's file's
            at = int(re.search(r"\d+", str(e))[0]) - 3
            row = {k: v for k, v in self.rows[at].items() if v}
            raise ValueError(f"the export has a row a record can't hold: {re.sub('^lines? [^:]*: ', '', str(e))} "
                             f"({row})") from None
        out.skipped = dict(sorted(self.skipped.items()))
        return out


def _plain(symbol) -> str:
    return re.sub(r"[^0-9A-Z]", "", str(symbol).upper())


def _json(path, strict):
    """The file's content, every number as the text it was written with."""
    check_private(path, strict)
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f, parse_float=str, parse_int=str)


def _list(content, what, key=None) -> list:
    if isinstance(content, dict) and key is not None:
        content = content.get(key)
    if not isinstance(content, list) or not all(isinstance(x, dict) for x in content):
        raise ValueError(f"this isn't an export of {what}: it should be a list of them")
    return content


def _need(row, *names):
    """The row's fields; a ``ValueError`` names the one that is missing."""
    for n in names:
        if row.get(n) in (None, ""):
            raise ValueError(f"a row has no `{n}`: {', '.join(sorted(map(str, row)))}")
    return [row[n] for n in names]


def _utc(text) -> str:
    """An RFC 3339 time as the record's, cut to microseconds."""
    m = _RFC3339.fullmatch(str(text))
    if not m:
        raise ValueError(f"{text!r} isn't a time such as 2026-01-05T14:30:00.123456789Z")
    day, clock, part, zone = m.groups()
    at = _dt.datetime.fromisoformat(f"{day}T{clock}{'+00:00' if zone == 'Z' else zone}")
    return iso((at - _EPOCH) // _dt.timedelta(seconds=1) * 1_000_000 + int((part or "0")[:6].ljust(6, "0")))


def _minus(text) -> str:
    """The same number with the other sign: brokers write a cost below 0, a record above."""
    text = str(text).strip()
    return text[1:] if text.startswith("-") else "-" + text.removeprefix("+")


def _zero(text) -> bool:
    return text in (None, "") or not re.search(r"[1-9]", str(text))


# --- Alpaca --------------------------------------------------------------------------------
_ALPACA_TYPES = {"market": "market", "limit": "limit", "stop": "stop", "stop_limit": "stop_limit"}
_ALPACA_OVER = {"canceled": "cancel", "rejected": "reject", "expired": "expire"}
_ALPACA_CHARGES = {"FEE": "fee", "CFEE": "fee", "INT": "interest"}


def alpaca_activities(path, *, orders=None, universe=None, book="", strict_private=False) -> Fills:
    """Alpaca's account activities (the JSON list of ``/v2/account/activities``): its ``FILL`` rows, and its fees and
    interest.

    An activity names the order by Alpaca's own id, not by yours. ``orders`` is the JSON list of the same account's
    orders (``/v2/orders?status=all``), which has both: with it, the fills get your ids and the cancelled, rejected and
    expired orders are recorded too. Without it the fills have no id (``reconcile(..., match="id_then_nearest")``)."""
    out = _Rows(universe, book)
    known = {}
    for o in _list(_json(orders, strict_private), "Alpaca orders") if orders is not None else ():
        oid, client, symbol = _need(o, "id", "client_order_id", "symbol")
        kind = "moc" if o.get("time_in_force") == "cls" and o.get("type") == "market" else _ALPACA_TYPES.get(
            o.get("type"), "other")
        known[oid] = client, kind
        over = _ALPACA_OVER.get(o.get("status"))
        if over is not None and _zero(o.get("filled_qty")):
            ended = o.get({"cancel": "canceled_at", "reject": "failed_at", "expire": "expired_at"}[over])
            out.add(over, _utc(ended or o.get("updated_at") or _need(o, "submitted_at")[0]), symbol, order_id=client)
    for a in _list(_json(path, strict_private), "Alpaca account activities"):
        what, exec_id = _need(a, "activity_type", "id")
        if what == "FILL":
            time, symbol, side, qty, price, oid = _need(a, "transaction_time", "symbol", "side", "qty", "price",
                                                        "order_id")
            if side not in ("buy", "sell", "sell_short"):
                raise ValueError(f"activity {exec_id} has the side {side!r}, not buy, sell or sell_short")
            client, kind = known.get(oid, ("", ""))
            out.add("fill", _utc(time), symbol, order_id=client, exec_id=exec_id, side="buy" if side == "buy" else
                    "sell", qty=qty, price=price, order_type=kind)
        elif what in _ALPACA_CHARGES:
            day, amount = _need(a, "date", "net_amount")
            out.add(_ALPACA_CHARGES[what], f"{day[:10]}T00:00:00Z", a.get("symbol") or "", exec_id=exec_id,
                    amount=_minus(amount), currency=a.get("currency"))
        else:
            out.skip(what)
    return out.fills()


# --- OANDA ---------------------------------------------------------------------------------
_OANDA_TYPES = {"MARKET_ORDER": "market", "LIMIT_ORDER": "limit", "STOP_ORDER": "stop", "STOP_LOSS_ORDER": "stop",
                "TAKE_PROFIT_ORDER": "limit", "TRAILING_STOP_LOSS_ORDER": "stop", "GUARANTEED_STOP_LOSS_ORDER": "stop",
                "MARKET_IF_TOUCHED_ORDER": "other", "FIXED_PRICE_ORDER": "other"}


def oanda_transactions(path, *, universe=None, book="", strict_private=False) -> Fills:
    """OANDA's v20 transactions (JSON: the list, or an object with ``transactions``): the fills, the orders that ended
    without one, and the financing.

    The order id is the client id you gave the order (``clientExtensions.id``). An order from before the export's first
    row, whose instrument it therefore doesn't say, is skipped when it is cancelled. A fill's price is its average over
    the quotes it took (``fullVWAP``), or ``price`` in an older export."""
    out = _Rows(universe, book)
    orders, trades = {}, {}  # order id -> (client id, instrument, type); trade id -> instrument
    for t in _list(_json(path, strict_private), "OANDA transactions", "transactions"):
        what, tid, when = _need(t, "type", "id", "time")
        time, reject = _utc(when), what.endswith("_REJECT")
        kind = what.removesuffix("_REJECT")
        if kind in _OANDA_TYPES:
            client = (t.get("clientExtensions") or {}).get("id") or ""
            instrument = t.get("instrument") or trades.get(t.get("tradeID"), "")
            if not reject:
                orders[tid] = client, instrument, _OANDA_TYPES[kind]
            elif instrument:
                out.add("reject", time, instrument, order_id=client)
            else:
                out.skip(what)
        elif what == "ORDER_FILL":
            oid, instrument, qty = _need(t, "orderID", "instrument", "units")
            client, _, typ = orders.get(oid, ("", "", ""))
            opened = t.get("tradeOpened") or {}
            if opened.get("tradeID"):
                trades[opened["tradeID"]] = instrument
            price = t.get("fullVWAP") or _need(t, "price")[0]
            out.add("fill", time, instrument, order_id=t.get("clientOrderID") or client, exec_id=tid,
                    side="sell" if qty.startswith("-") else "buy", qty=qty.lstrip("+-"), price=price,
                    commission=t.get("commission"), order_type=typ)
            if not _zero(t.get("financing")):
                out.add("interest", time, instrument, exec_id=f"{tid}/financing", amount=_minus(t["financing"]))
        elif what == "ORDER_CANCEL":
            oid = _need(t, "orderID")[0]
            client, instrument, _ = orders.get(oid, ("", "", ""))
            if instrument:
                out.add("expire" if t.get("reason") == "TIME_IN_FORCE_EXPIRED" else "cancel", time, instrument,
                        order_id=t.get("clientOrderID") or client)
            else:
                out.skip(what)
        elif what == "DAILY_FINANCING":
            parts = t.get("positionFinancings") or []
            for p in parts:
                instrument, amount = _need(p, "instrument", "financing")
                if not _zero(amount):
                    out.add("interest", time, instrument, exec_id=f"{tid}/{instrument}", amount=_minus(amount))
            if not parts and not _zero(t.get("financing")):
                out.add("interest", time, exec_id=tid, amount=_minus(t["financing"]))
        else:
            out.skip(what)
    return out.fills()


# --- Binance -------------------------------------------------------------------------------
_BINANCE_TYPES = {"MARKET": "market", "LIMIT": "limit", "LIMIT_MAKER": "limit", "STOP_LOSS": "stop",
                  "STOP_LOSS_LIMIT": "stop_limit", "TAKE_PROFIT": "other", "TAKE_PROFIT_LIMIT": "other",
                  "STOP_MARKET": "stop", "STOP": "stop_limit"}
_BINANCE_OVER = {"CANCELED": "cancel", "REJECTED": "reject", "EXPIRED": "expire", "EXPIRED_IN_MATCH": "expire"}


def binance_trades(path, *, orders=None, income=None, universe=None, book="", strict_private=False) -> Fills:
    """Binance's trades (the JSON list of spot ``myTrades`` or of futures ``userTrades``), and the funding of a futures
    account.

    A trade names its order by Binance's number, not by yours. ``orders`` is the JSON list of ``allOrders``, which has
    both; without it the fills have no id (``match="id_then_nearest"``). ``income`` is the futures income history
    (``/fapi/v1/income``): its ``FUNDING_FEE`` rows, and the ``COMMISSION`` of each trade. A futures trade's own
    commission isn't used, because Binance doesn't document whether a fee paid is above or below 0 there; without
    ``income`` it is left empty, which means not given."""
    out = _Rows(universe, book)
    known = {}
    for o in _list(_json(orders, strict_private), "Binance orders") if orders is not None else ():
        oid, client, symbol = _need(o, "orderId", "clientOrderId", "symbol")
        known[symbol, oid] = client, _BINANCE_TYPES.get(o.get("type"), "other")
        over = _BINANCE_OVER.get(o.get("status"))
        if over is not None and _zero(o.get("executedQty")):
            out.add(over, _millis(o.get("updateTime") or _need(o, "time")[0]), symbol, order_id=client)
    paid: dict = {}
    for i in _list(_json(income, strict_private), "Binance income") if income is not None else ():
        what, amount, time = _need(i, "incomeType", "income", "time")
        symbol = i.get("symbol") or ""
        if what == "FUNDING_FEE":
            tid = _need(i, "tranId")[0]
            out.add("funding", _millis(time), symbol, exec_id=f"funding/{symbol}/{tid}", amount=_minus(amount),
                    currency=i.get("asset"))
        elif what == "COMMISSION" and i.get("tradeId"):
            key = symbol, i["tradeId"]
            if key in paid:
                raise ValueError(f"trade {i['tradeId']} of {symbol} has two commissions in the income history")
            paid[key] = _minus(amount), i.get("asset")
        else:
            out.skip(what)
    for t in _list(_json(path, strict_private), "Binance trades"):
        symbol, tid, oid, price, qty, time = _need(t, "symbol", "id", "orderId", "price", "qty", "time")
        client, kind = known.get((symbol, oid), ("", ""))
        buys = t.get("isBuyer", t.get("buyer"))
        if not isinstance(buys, bool):
            raise ValueError(f"trade {tid} of {symbol} doesn't say who bought (`isBuyer` or `buyer`)")
        futures = "realizedPnl" in t
        fee, asset = paid.get((symbol, tid), (None, None)) if futures else (t.get("commission"),
                                                                             t.get("commissionAsset"))
        out.add("fill", _millis(time), symbol, order_id=client, exec_id=f"{symbol}/{tid}",
                side="buy" if buys else "sell", qty=qty, price=price, commission=fee,
                currency=asset if fee is not None else None, order_type=kind)
    return out.fills()


def _millis(text) -> str:
    if not re.fullmatch(r"\d{13}", str(text)):
        raise ValueError(f"{text!r} isn't a time in milliseconds since 1970")
    return iso(int(text) * 1000)


# --- IBKR -----------------------------------------------------------------------------------
_IBKR_TYPES = {"MKT": "market", "LMT": "limit", "STP": "stop", "STPLMT": "stop_limit", "MOC": "moc"}
_IBKR_CASH = {"Broker Interest Paid": "interest", "Broker Interest Received": "interest", "Other Fees": "fee",
              "Commission Adjustments": "commission"}


def ibkr_flex(path, *, tz, universe=None, book="", strict_private=False) -> Fills:
    """An IBKR Flex query as XML: its trades at the level of detail ``Execution``, and its interest and fees when it has
    cash transactions.

    ``tz`` is the time zone of the query's times, such as ``"America/New_York"``: the file doesn't say it. The order id is
    the order reference you sent (``orderRef``), which a query has only with its audit trail fields on. A cancelled
    trade is refused: Weir can't tell which execution it takes back."""
    check_private(path, strict_private)
    zone = calendars.zone(tz)
    try:
        root = ElementTree.parse(path).getroot()
    except ElementTree.ParseError as e:
        raise ValueError(f"this isn't a Flex query in XML: {e}") from None
    if root.tag != "FlexQueryResponse":
        raise ValueError(f"this isn't a Flex query in XML: it starts with <{root.tag}>, not <FlexQueryResponse>")
    out = _Rows(universe, book)
    for t in root.iter("Trade"):
        t = t.attrib
        if t.get("levelOfDetail") not in (None, "", "EXECUTION"):
            out.skip(f"Trade {t['levelOfDetail']}")
            continue
        side, symbol, qty, price, when = _need(t, "buySell", "symbol", "quantity", "tradePrice", "dateTime")
        exec_id = t.get("ibExecID") or t.get("transactionID") or _need(t, "tradeID")[0]
        if side not in ("BUY", "SELL"):
            raise ValueError(f"trade {exec_id} of {symbol} is {side!r}: a cancelled trade. Take it and the execution it "
                             "cancels out of the file")
        fee = t.get("ibCommission")
        out.add("fill", _flex_time(when, zone), symbol, order_id=t.get("orderReference"), exec_id=exec_id,
                side=side.lower(), qty=qty.replace(",", "").lstrip("+-"), price=price.replace(",", ""),
                commission=None if fee in (None, "") else _minus(fee), currency=t.get("ibCommissionCurrency"),
                order_type=_IBKR_TYPES.get((t.get("orderType") or "").replace(" ", ""), "other" if t.get("orderType")
                                           else ""))
    for c in root.iter("CashTransaction"):
        c = c.attrib
        kind = _IBKR_CASH.get(c.get("type"))
        if kind is None or c.get("levelOfDetail") not in (None, "", "DETAIL"):
            out.skip(f"CashTransaction {c.get('type') or ''}".strip())
            continue
        amount, when = _need(c, "amount", "dateTime")
        out.add(kind, _flex_time(when, zone), c.get("symbol") or "", exec_id=c.get("transactionID"),
                amount=_minus(amount.replace(",", "")), currency=c.get("currency"))
    return out.fills()


def _flex_time(text, zone) -> str:
    m = _FLEX_TIME.fullmatch(text)
    if not m:
        raise ValueError(f"{text!r} isn't a time as Flex writes it, such as 20260105;093000: set the query's date format "
                         "to yyyyMMdd and its time format to HHmmss")
    y, mo, d, h, mi, s = (int(x or 0) for x in m.groups())
    try:
        return iso(calendars.instant(_dt.date(y, mo, d), _dt.timedelta(hours=h, minutes=mi, seconds=s), zone))
    except ValueError as e:
        raise ValueError(f"{text!r} isn't a time: {e}") from None
