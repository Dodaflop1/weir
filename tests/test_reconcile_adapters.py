"""Design 0031, phase 3: brokers' exported files as a record, and the financing beside 0022's. Every export here is
made up, in the shape the brokers' own clients document (alpaca-py, v20, binance-connector, ibflex); no account, no
key, no network."""

import json
import os
import re
import sys
import tempfile
import unittest
from fractions import Fraction
from unittest import mock

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir.reconcile as R  # noqa: E402
import weir.reconcile_adapters as A  # noqa: E402
from test_reconcile import CASES, ROUND_TRIP, hand, hand_ids, hand_log, quiet  # noqa: E402
from weir.reconcile import SimBroker, read_fills, reconcile  # noqa: E402

CANARY = "CANARY-7731"  # an account's number, in every place an export has one


def setUpModule():
    patch = mock.patch("socket.socket", side_effect=AssertionError("an adapter opened a socket"))
    patch.start()
    unittest.addModuleCleanup(patch.stop)


ENTRY, EXIT = (hand_ids()[0][k] + ".0" for k in ("entry", "exit"))  # the round trip's: 14:31 and 14:33 UTC

ALPACA = [
    {"activity_type": "FILL", "id": "20240102093100412::a1", "account_id": CANARY, "cum_qty": "60", "leaves_qty": "40",
     "price": "10.51", "qty": "60", "side": "buy", "symbol": "HAND", "transaction_time": "2024-01-02T14:31:00.412345678Z",
     "order_id": "o-1", "type": "partial_fill", "order_status": "partially_filled"},
    {"activity_type": "FILL", "id": "20240102093101000::a2", "account_id": CANARY, "cum_qty": "100", "leaves_qty": "0",
     "price": "10.52", "qty": "40", "side": "buy", "symbol": "HAND", "transaction_time": "2024-01-02T09:31:01-05:00",
     "order_id": "o-1", "type": "fill", "order_status": "filled"},
    {"activity_type": "FILL", "id": "20240102093300000::a3", "account_id": CANARY, "cum_qty": "100", "leaves_qty": "0",
     "price": "10.79", "qty": "100", "side": "sell_short", "symbol": "HAND", "transaction_time": "2024-01-02T14:33:00Z",
     "order_id": "o-2", "type": "fill", "order_status": "filled"},
    {"activity_type": "FEE", "id": "20240102::f1", "account_id": CANARY, "date": "2024-01-02", "net_amount": "-0.02",
     "description": f"TAF fee for account {CANARY}", "status": "executed"},
    {"activity_type": "INT", "id": "20240102::i1", "date": "2024-01-02", "net_amount": "0.15"},
    {"activity_type": "DIV", "id": "20240102::d1", "date": "2024-01-02", "net_amount": "3", "symbol": "HAND"},
]
ALPACA_ORDERS = [
    {"id": "o-1", "client_order_id": ENTRY, "symbol": "HAND", "type": "market", "time_in_force": "day",
     "status": "filled", "filled_qty": "100", "submitted_at": "2024-01-02T14:30:59Z"},
    {"id": "o-2", "client_order_id": EXIT, "symbol": "HAND", "type": "market", "time_in_force": "day",
     "status": "filled", "filled_qty": "100", "submitted_at": "2024-01-02T14:32:59Z"},
    {"id": "o-3", "client_order_id": "stop.0", "symbol": "HAND", "type": "stop", "time_in_force": "gtc",
     "status": "canceled", "filled_qty": "0", "canceled_at": "2024-01-02T14:33:01Z"},
]
OANDA = {"lastTransactionID": "20", "transactions": [
    {"type": "CREATE", "id": "1", "time": "2024-01-01T00:00:00Z", "accountID": CANARY, "homeCurrency": "USD"},
    {"type": "MARKET_ORDER", "id": "2", "time": "2024-01-02T14:31:00.100000000Z", "accountID": CANARY, "userID": CANARY,
     "instrument": "HA_ND", "units": "100", "clientExtensions": {"id": ENTRY, "comment": CANARY}},
    {"type": "ORDER_FILL", "id": "3", "time": "2024-01-02T14:31:00.412345678Z", "accountID": CANARY, "userID": CANARY,
     "orderID": "2", "clientOrderID": ENTRY, "instrument": "HA_ND", "units": "100", "price": "10.50",
     "fullVWAP": "10.514", "commission": "0.0000", "financing": "0.0000", "pl": "0.0000", "accountBalance": "100000",
     "reason": "MARKET_ORDER", "tradeOpened": {"tradeID": "3", "units": "100", "price": "10.514"}},
    {"type": "STOP_LOSS_ORDER", "id": "4", "time": "2024-01-02T14:31:00.412345678Z", "accountID": CANARY,
     "tradeID": "3", "price": "9.0", "clientExtensions": {"id": "stop.1"}},
    {"type": "DAILY_FINANCING", "id": "5", "time": "2024-01-02T14:32:00Z", "accountID": CANARY, "financing": "-0.0125",
     "positionFinancings": [{"instrument": "HA_ND", "financing": "-0.0150"},
                            {"instrument": "EUR_USD", "financing": "0.0025"}]},
    {"type": "MARKET_ORDER", "id": "6", "time": "2024-01-02T14:33:00Z", "accountID": CANARY, "instrument": "HA_ND",
     "units": "-100", "clientExtensions": {"id": EXIT}},
    {"type": "ORDER_FILL", "id": "7", "time": "2024-01-02T14:33:00.5Z", "accountID": CANARY, "orderID": "6",
     "instrument": "HA_ND", "units": "-100", "fullVWAP": "10.79", "commission": "0.35", "financing": "-0.0010"},
    {"type": "ORDER_CANCEL", "id": "8", "time": "2024-01-02T14:33:00.6Z", "accountID": CANARY, "orderID": "4",
     "clientOrderID": "stop.1", "reason": "LINKED_TRADE_CLOSED"},
    {"type": "LIMIT_ORDER", "id": "9", "time": "2024-01-02T14:33:01Z", "instrument": "HA_ND", "units": "5",
     "clientExtensions": {"id": "late.0"}},
    {"type": "ORDER_CANCEL", "id": "10", "time": "2024-01-02T14:34:01Z", "orderID": "9", "reason": "TIME_IN_FORCE_EXPIRED"},
    {"type": "MARKET_ORDER_REJECT", "id": "11", "time": "2024-01-02T14:34:02Z", "instrument": "HA_ND", "units": "9",
     "clientExtensions": {"id": "big.0"}, "rejectReason": "INSUFFICIENT_MARGIN"},
    {"type": "ORDER_CANCEL", "id": "12", "time": "2024-01-02T14:34:03Z", "orderID": "-5", "reason": "CLIENT_REQUEST"},
]}
BINANCE = [
    {"symbol": "HANDUSDT", "id": 28457, "orderId": 100, "orderListId": -1, "price": "10.51000000", "qty": "100.00000000",
     "quoteQty": "1051.0", "commission": "0.00010000", "commissionAsset": "BNB", "time": 1704205860412, "isBuyer": True,
     "isMaker": False, "isBestMatch": True},
    {"symbol": "HANDUSDT", "id": 28460, "orderId": 101, "price": "10.79000000", "qty": "100.00000000",
     "quoteQty": "1079.0", "commission": "1.07900000", "commissionAsset": "USDT", "time": 1704205980000, "isBuyer": False},
]
BINANCE_ORDERS = [
    {"symbol": "HANDUSDT", "orderId": 100, "clientOrderId": ENTRY, "type": "MARKET", "status": "FILLED",
     "executedQty": "100.0", "time": 1704205860000, "updateTime": 1704205860412},
    {"symbol": "HANDUSDT", "orderId": 101, "clientOrderId": EXIT, "type": "MARKET", "status": "FILLED",
     "executedQty": "100.0", "time": 1704205980000, "updateTime": 1704205980000},
    {"symbol": "HANDUSDT", "orderId": 102, "clientOrderId": "tp.0", "type": "LIMIT", "status": "EXPIRED",
     "executedQty": "0.00", "time": 1704205860000, "updateTime": 1704205990000},
]
FUTURES = [{"symbol": "HANDUSDT", "id": 7, "orderId": 100, "side": "BUY", "positionSide": "BOTH", "buyer": True,
            "maker": False, "price": "10.51", "qty": "100", "quoteQty": "1051", "commission": "-0.42040000",
            "commissionAsset": "USDT", "realizedPnl": "0", "time": 1704205860412}]
INCOME = [{"symbol": "HANDUSDT", "incomeType": "FUNDING_FEE", "income": "-0.37500000", "asset": "USDT",
           "time": 1704205920000, "tranId": 9689322392, "tradeId": ""},
          {"symbol": "HANDUSDT", "incomeType": "COMMISSION", "income": "-0.42040000", "asset": "USDT",
           "time": 1704205860412, "tranId": 9689322393, "tradeId": "7"},
          {"symbol": "", "incomeType": "TRANSFER", "income": "500", "asset": "USDT", "time": 1704205860000, "tranId": 1,
           "tradeId": ""}]
FLEX = f"""<FlexQueryResponse queryName="q" type="AF"><FlexStatements count="1">
<FlexStatement accountId="{CANARY}" fromDate="20240102" toDate="20240102"><Trades>
<Trade accountId="{CANARY}" acctAlias="{CANARY}" symbol="HAND" currency="USD" tradeID="1" transactionID="11"
 ibExecID="0000e0d5.1.01" orderReference="{ENTRY}" dateTime="20240102;093100" buySell="BUY" quantity="100"
 tradePrice="10.51" ibCommission="-0.35" ibCommissionCurrency="USD" orderType="MKT" levelOfDetail="EXECUTION"/>
<Trade accountId="{CANARY}" symbol="HAND" currency="USD" tradeID="2" transactionID="12" ibExecID="0000e0d5.2.01"
 orderReference="{EXIT}" dateTime="2024-01-02, 09:33:00" buySell="SELL" quantity="-100" tradePrice="10.79"
 ibCommission="-0.36" ibCommissionCurrency="USD" orderType="STP LMT" levelOfDetail="EXECUTION"/>
<Trade accountId="{CANARY}" symbol="HAND" levelOfDetail="CLOSED_LOT" quantity="100"/></Trades><CashTransactions>
<CashTransaction accountId="{CANARY}" type="Broker Interest Paid" amount="-1.25" currency="USD" dateTime="20240102"
 transactionID="21" levelOfDetail="DETAIL" description="USD DEBIT INT {CANARY}"/>
<CashTransaction accountId="{CANARY}" type="Dividends" amount="3" currency="USD" dateTime="20240102;202000"/>
</CashTransactions></FlexStatement></FlexStatements></FlexQueryResponse>"""


class Adapters(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.n = 0

    def put(self, content):
        self.n += 1
        path = os.path.join(self.tmp.name, f"export{self.n}")
        with open(path, "w", encoding="utf-8") as f:
            f.write(content if isinstance(content, str) else json.dumps(content))
        return path

    def exports(self):
        """Each broker's, read: the same round trip."""
        names = {"universe": ["hand"]}
        return {"alpaca": A.alpaca_activities(self.put(ALPACA), orders=self.put(ALPACA_ORDERS), **names),
                "oanda": A.oanda_transactions(self.put(OANDA), **names),
                "binance": A.binance_trades(self.put(BINANCE), orders=self.put(BINANCE_ORDERS),
                                            universe={"HANDUSDT": "hand"}),
                "ibkr": A.ibkr_flex(self.put(FLEX), tz="America/New_York", **names)}

    def rows(self, fills, kind="fill"):
        return [r for r in fills.rows if r.kind == kind]

    def test_each_gives_the_round_trip(self):
        for name, f in self.exports().items():
            with self.subTest(broker=name):
                fills = self.rows(f)
                self.assertEqual({r.order_id for r in fills}, {ENTRY, EXIT})
                self.assertEqual({r.instrument for r in fills}, {"hand"})
                self.assertEqual(sum(r.side * r.qty for r in fills), 0)
                self.assertEqual(fills[0].time // 60_000_000 * 60_000_000, 1704205860000000)   # 14:31 UTC
                rec = quiet(reconcile, hand, hand_log(ROUND_TRIP), f, currency={"binance": "USDT", "ibkr": "USD"}.get(name))
                self.assertEqual((rec.outcomes["full"], rec.outcomes["unexpected"]), (2, 0))
                self.assertAlmostEqual(rec.orders.set_index("reason").loc["exit", "a"], 0.01, places=12)

    def test_nothing_of_the_account_is_kept(self):
        for name, f in self.exports().items():
            with self.subTest(broker=name):
                path = os.path.join(self.tmp.name, f"{name}.csv")
                f.write(path)
                with open(path, "rb") as h:
                    self.assertNotIn(CANARY.encode(), h.read())
                self.assertNotIn(CANARY, f.frame.to_csv() + repr(f.skipped) + repr(f))
                self.assertFalse([c for c in f.frame if re.search("account|user|alias", c)])

    def test_through_a_file_and_back(self):
        for name, f in self.exports().items():
            path = os.path.join(self.tmp.name, f"again-{name}.csv")
            f.write(path)
            self.assertEqual(read_fills(path).sha256, f.sha256)

    def test_alpaca(self):
        f = self.exports()["alpaca"]
        a, b, c = self.rows(f)
        self.assertEqual((a.qty, a.price, a.time % 1_000_000, a.order_type), (60, Fraction("10.51"), 412345, "market"))
        self.assertEqual((b.time, c.side), (1704205861000000, -1))   # an offset; a short sale is a sale
        self.assertEqual([r.amount for r in self.rows(f, "fee")], [Fraction("0.02")])
        self.assertEqual([r.amount for r in self.rows(f, "interest")], [Fraction("-0.15")])  # received
        self.assertEqual([(r.order_id, r.time) for r in self.rows(f, "cancel")], [("stop.0", 1704205981000000)])
        self.assertEqual(f.skipped, {"DIV": 1})
        bare = A.alpaca_activities(self.put(ALPACA), universe=["hand"])
        self.assertEqual({r.order_id for r in self.rows(bare)}, {""})
        rec = quiet(reconcile, hand, hand_log(ROUND_TRIP), bare, match="id_then_nearest")
        self.assertEqual(rec.outcomes["matched_nearest"], 2)

    def test_oanda(self):
        f = self.exports()["oanda"]
        a, b = self.rows(f)
        self.assertEqual((a.price, a.commission, b.commission, b.order_id), (Fraction("10.514"), 0, Fraction("0.35"), EXIT))
        self.assertEqual([(r.instrument, r.amount) for r in self.rows(f, "interest")],
                         [("EUR_USD", Fraction("-0.0025")), ("hand", Fraction("0.015")), ("hand", Fraction("0.001"))])
        # a stop names its trade, not its instrument
        self.assertEqual([(r.instrument, r.order_id) for r in self.rows(f, "cancel")], [("hand", "stop.1")])
        self.assertEqual([r.order_id for r in self.rows(f, "expire")], ["late.0"])
        self.assertEqual([r.order_id for r in self.rows(f, "reject")], ["big.0"])
        self.assertEqual(f.skipped, {"CREATE": 1, "ORDER_CANCEL": 1})
        self.assertEqual(A.oanda_transactions(self.put(OANDA["transactions"]), universe=["hand"]).sha256, f.sha256)

    def test_binance(self):
        f = self.exports()["binance"]
        a, b = self.rows(f)
        self.assertEqual((a.commission, a.currency, b.commission, b.currency), (Fraction("0.0001"), "BNB", Fraction("1.079"), "USDT"))
        self.assertEqual([r.order_id for r in self.rows(f, "expire")], ["tp.0"])
        with self.assertRaisesRegex(ValueError, "BNB, USDT"):
            reconcile(hand, hand_log(ROUND_TRIP), f)

    def test_binance_futures(self):
        """A futures trade's own commission has no documented sign: the income history's has."""
        f = A.binance_trades(self.put(FUTURES), income=self.put(INCOME))
        self.assertEqual([(r.commission, r.currency) for r in self.rows(f)], [(Fraction("0.4204"), "USDT")])
        self.assertEqual([(r.instrument, r.amount) for r in self.rows(f, "funding")], [("HANDUSDT", Fraction("0.375"))])
        self.assertEqual(f.skipped, {"TRANSFER": 1})
        self.assertEqual([r.commission for r in self.rows(A.binance_trades(self.put(FUTURES)))], [None])

    def test_ibkr(self):
        f = self.exports()["ibkr"]
        a, b = self.rows(f)
        self.assertEqual((a.commission, a.exec_id, b.qty, b.order_type), (Fraction("0.35"), "0000e0d5.1.01", 100, "stop_limit"))
        self.assertEqual([(r.amount, R.iso(r.time)) for r in self.rows(f, "interest")],
                         [(Fraction("1.25"), "2024-01-02T05:00:00.000000Z")])
        self.assertEqual(f.skipped, {"CashTransaction Dividends": 1, "Trade CLOSED_LOT": 1})
        with self.assertRaises(TypeError):
            A.ibkr_flex(self.put(FLEX))   # the file doesn't say its zone
        for old, new, why in (('buySell="BUY"', 'buySell="BUY (Ca.)"', "cancelled trade"),
                              ("20240102;093100", "01/02/2024;093100", "yyyyMMdd"),
                              ("20240102;093100", "20241302;093100", "isn't a time"),
                              ("FlexQueryResponse", "Other", "<Other>"), ("</Trades>", "", "in XML")):
            with self.subTest(new=new), self.assertRaisesRegex(ValueError, why):
                A.ibkr_flex(self.put(FLEX.replace(old, new)), tz="America/New_York")

    def test_symbols(self):
        rows = A._Rows(["EURUSD", "A.B", "A-B", "X"], "")
        self.assertEqual([rows.name(s) for s in ("EUR_USD", "EURUSD", "AB", "A.B", "x", "Y")],
                         ["EURUSD", "EURUSD", "AB", "A.B", "X", "Y"])
        self.assertEqual(A._Rows({"BTCUSDT": "BTC"}, "").name("BTCUSDT"), "BTC")

    def test_what_isnt_an_export(self):
        for read in (A.alpaca_activities, A.oanda_transactions, A.binance_trades):
            for content in ({"code": 40110000}, [1], "3"):
                with self.subTest(read=read.__name__, content=content), self.assertRaisesRegex(ValueError, "isn't an export"):
                    read(self.put(content))
        with self.assertRaisesRegex(ValueError, "no `side`"):
            A.alpaca_activities(self.put([{k: v for k, v in ALPACA[0].items() if k != "side"}]))
        with self.assertRaisesRegex(ValueError, "`price` above 0.*HAND"):
            A.alpaca_activities(self.put([{**ALPACA[0], "price": "0"}]))
        with self.assertRaisesRegex(ValueError, "who bought"):
            A.binance_trades(self.put([{k: v for k, v in BINANCE[0].items() if k != "isBuyer"}]))
        with self.assertRaisesRegex(ValueError, "milliseconds"):
            A.binance_trades(self.put([{**BINANCE[0], "time": 1704205860}]))

    def test_an_export_in_a_work_tree(self):
        os.mkdir(os.path.join(self.tmp.name, ".git"))
        for read, content, kw in ((A.alpaca_activities, ALPACA, {}), (A.oanda_transactions, OANDA, {}),
                                  (A.binance_trades, BINANCE, {}), (A.ibkr_flex, FLEX, {"tz": "UTC"})):
            with self.subTest(read=read.__name__), self.assertWarns(R.PrivacyWarning):
                read(self.put(content), **kw)
            with self.assertRaisesRegex(ValueError, "account data"):
                read(self.put(content), strict_private=True, **kw)


class Financing(unittest.TestCase):
    def test_beside_the_models(self):
        """D10: per day, instrument and kind; the same charges give no difference, half as much again half the
        model's."""
        for name in ("margin", "margin panel"):
            _, s, df = next(c for c in CASES if c[0] == name)
            t = reconcile(s, df, SimBroker().fills(s, df)).financing
            self.assertGreater(len(t), 3)
            kinds = t[t.index.get_level_values("kind") != "fee"]   # a deficit forgiven isn't a charge of 0022's
            self.assertTrue((kinds["difference"] == 0.0).all(), name)
            t = reconcile(s, df, SimBroker(financing=1.5).fills(s, df)).financing
            kinds = t[t.index.get_level_values("kind") != "fee"]
            self.assertTrue(np.allclose(kinds["difference"], 0.5 * kinds["model"], rtol=1e-9), name)
            total = reconcile(s, df, SimBroker().fills(s, df))._model.res.margin
            self.assertAlmostEqual(kinds["model"].sum(), total["funding"] + total["borrow"] + total["carry"], places=6)
            self.assertLessEqual(set(t["rate"]), {"funding", "borrow_pct", "cash_pct", ""})

    def test_a_portfolios_borrow(self):
        _, s, df = next(c for c in CASES if c[0] == "portfolio1")
        t = reconcile(s, df, SimBroker().fills(s, df)).financing
        self.assertEqual({k[1:] for k in t.index}, {("", "borrow")})
        self.assertTrue((t["difference"] == 0.0).all())

    def test_none(self):
        self.assertEqual(len(reconcile(hand, hand_log(ROUND_TRIP), SimBroker().fills(hand, hand_log(ROUND_TRIP))).financing), 0)


if __name__ == "__main__":
    unittest.main()
