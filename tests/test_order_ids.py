"""Order ids on live intents and expected fills (design 0031, D3 and §3.2).

The ids the live layer gives are checked against the ones written from the backtest of its log, over the corpus of the
paper runs' tests: random strategies, panels and portfolios, and a program of every broker feature.
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from test_paper_run import ENGINES, MIN, T0, feature_cases, panel_cases, quiet, random_cases, us  # noqa: E402
from weir import Orders, Price, Time, Weights, portfolio, strategy, units  # noqa: E402
from weir.run import order_id  # noqa: E402
from weir.run import program as programs  # noqa: E402
from weir.run.book import Book, Rebuild  # noqa: E402
from weir.snapshot import fnv1a  # noqa: E402


def frame_inputs(s, df):
    return [n for n, _ in s.inputs if n in df]


def expected(s, df):
    """From the backtest: ``{(t, instrument): (order ids, fill ids)}``, by the rules a paper run writes its record by."""
    res = quiet(s.backtest, df)
    book, panel = Book(s, programs.fingerprint(s)), isinstance(df.index, pd.MultiIndex)
    t = us(df.index.get_level_values(0))
    who = list(df.index.get_level_values(1)) if panel else [s.name] * len(df)
    given = {}
    names = frame_inputs(s, df)
    for a, i, row in zip(t.tolist(), who, df[names].to_numpy(dtype=float).tolist()):
        given.setdefault(a, {})[i] = dict(zip(names, row))
    out = {}
    for a, step in Rebuild(s, None if panel else s.name).steps(res.bars, 0, len(res.bars)):
        for r in book.step(a, step, given[a]).steps:
            if r[1] != "step":
                out.setdefault((a, r[2]), ([], []))[r[1] == "fill"].append(r[3])
    return {k: v for k, v in out.items() if v != ([], [])}


def ids_of(step, inst=None):
    """A live step's ids, as ``expected`` gives them."""
    if isinstance(step, weir.live.PortfolioStep):
        out = {}
        for i, it in step.intents.items():
            out.setdefault(i, ([], []))[0].append(it.id)
        for fills in (step.expected_fills, step.delist_closes):
            for i, f in fills.items():
                out.setdefault(i, ([], []))[1].append(f.id)
        return out
    steps = step.steps if inst is None else {inst: step}
    out = {i: ([o["id"] for o in (*s.intents, *s.on_close)], [f["id"] for f in s.expected_fills])
           for i, s in steps.items()}
    return {i: v for i, v in out.items() if v != ([], [])}


def sections(s, df):
    names = frame_inputs(s, df)
    level = us(df.index.get_level_values(0))
    for t in np.unique(level):
        part = df[level == t]
        yield part.index[0][0], int(t), {i: dict(zip(names, r)) for (_, i), r in
                                         zip(part.index, part[names].to_numpy(dtype=float).tolist())}


def run_live(live, s, df):
    got = {}
    for label, t, rows in sections(s, df):
        got.update({(t, i): v for i, v in ids_of(quiet(live.update, label, rows)).items()})
    return got


def panels():
    return [(n, s, df) for n, s, df in panel_cases() + feature_cases() if isinstance(df.index, pd.MultiIndex)]


@strategy(size=units(10))
def timed(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:
    up = close > weir.rolling_mean(close, 3)
    return Orders(entry=weir.where(up, 1.0, 0.0), exit=close < weir.lag(close, 1), stop=weir.from_entry(-0.02))


class LiveIds(unittest.TestCase):
    def test_a_live_panel_gives_the_backtests_ids(self):
        n = 0
        for name, s, df in panels():
            want = expected(s, df)
            n += len(want)
            for engine in ENGINES:
                with self.subTest(name=name, engine=engine):
                    live = s.live(universe=list(dict.fromkeys(df.index.get_level_values(1))), engine=engine)
                    self.assertEqual(run_live(live, s, df), want)
        self.assertGreater(n, 2000)

    def test_after_a_warmup(self):
        """At several cuts: what the warmup fed is known without having been returned step by step."""
        for name, s, df in panels():
            want = expected(s, df)
            times = df.index.get_level_values(0).unique()
            for cut in {1, len(times) // 3, len(times) // 2, len(times) - 5} if len(times) > 5 else ():
                with self.subTest(name=name, cut=cut):
                    live = s.live(universe=list(dict.fromkeys(df.index.get_level_values(1))))
                    first = df.index.get_level_values(0) < times[cut]
                    quiet(live.warmup, df[first])
                    at = int(us(times[cut:cut + 1])[0])
                    self.assertEqual(run_live(live, s, df[~first]), {k: v for k, v in want.items() if k[0] >= at})

    def test_after_load_state_never_a_wrong_id(self):
        """A snapshot has no times: an order from before it has no id, and every id that is given is right."""
        given = lost = 0
        for name, s, df in panels():
            want = expected(s, df)
            times = df.index.get_level_values(0).unique()
            universe = list(dict.fromkeys(df.index.get_level_values(1)))
            for cut in {len(times) // 3, len(times) // 2} if len(times) > 5 else ():
                with self.subTest(name=name, cut=cut):
                    old = s.live(universe=universe)
                    first = df.index.get_level_values(0) < times[cut]
                    quiet(old.warmup, df[first])
                    t = times[cut - 1] if cut % 2 else None
                    live = weir.load_state(s, old.state_bytes(), universe=universe, instruments=old.instruments, t=t)
                    at = int(us(times[cut:cut + 1])[0])
                    got = run_live(live, s, df[~first])
                    right = {k: v for k, v in want.items() if k[0] >= at}
                    self.assertEqual(got.keys(), right.keys())
                    for k, sides in got.items():
                        for a, b in zip(sides, right[k]):
                            self.assertEqual(len(a), len(b))
                            for x, y in zip(a, b):
                                self.assertIn(x, (None, y), (name, k))
                                given, lost = given + (x is not None), lost + (x is None)
        self.assertGreater(given, 20 * lost)
        self.assertGreater(lost, 0)

    def test_one_instrument(self):
        df = pd.DataFrame(random_cases()[0][2][["open", "high", "low", "close"]])
        bars = df.assign(t=us(df.index).astype(float))
        want = {k[0]: v for k, v in expected(timed, df).items()}
        for warm in (0, 1, 150):
            for named in (False, True):
                live = timed.live()
                if warm:
                    live.warmup(df.iloc[:warm])
                got = {}
                for row in bars[["t", "open", "high", "low", "close"]].iloc[warm:].itertuples(index=False):
                    step = live.update(**row._asdict()) if named else live.update(*row)
                    got.update({int(row.t): v for v in ids_of(step, "timed").values()})
                self.assertEqual(got, {t: v for t, v in want.items() if t >= us(df.index[warm:warm + 1])[0]})
        self.assertGreater(len(want), 50)

    def test_one_bar_then_a_restart_then_one_more(self):
        """A snapshot of one bar has orders of unknown age, however few bars there were: warmed up or not."""
        df = pd.DataFrame(random_cases()[0][2][["open", "high", "low", "close"]])

        @strategy(size=units(1))
        def eager(t: Time, open: Price, high: Price, low: Price, close: Price) -> Orders:  # an order from the first bar
            return Orders(entry=weir.where(close > 0.0, 1.0, 0.0), stop=weir.from_entry(-0.005))

        rows = list(df.assign(t=us(df.index).astype(float))[["t", "open", "high", "low", "close"]].itertuples(index=False))
        given = lost = 0
        for start in range(0, 60):
            for warm in (0, 1):
                old = eager.live()
                for r in rows[start:start + 1]:
                    old.update(*r)
                new = weir.load_state(eager, old.state_bytes())
                if warm:
                    new.warmup(df.iloc[start + 1:start + 2])
                fresh = eager.live()  # never stopped, fed the same bars
                truth = {}
                for r in rows[start:start + 12]:
                    truth.update({int(r.t): v for v in ids_of(fresh.update(*r), "eager").values()})
                for r in rows[start + 1 + warm:start + 12]:
                    got = next(iter(ids_of(new.update(*r), "eager").values()), ([], []))
                    for a, b in zip(got, truth.get(int(r.t), ([], [])), strict=True):
                        for x, y in zip(a, b, strict=True):
                            self.assertIn(x, (None, y), (start, warm))
                            given, lost = given + (x is not None), lost + (x is None)
        self.assertGreater(lost, 20)
        self.assertGreater(given, 200)

    def test_the_cached_hash_is_the_ids_own(self):
        """The live layer hashes an order once, in pieces: the same bytes as ``order_id``, past the cache's size too."""
        from weir.order_ids import _Orders
        o = _Orders(2 ** 64 - 1, "é|USD")
        for _ in range(2):
            for t in range(-40, 40):
                for why in ("entry", "stop", "target", "account_level"):
                    self.assertEqual(o._id((t * MIN, 5), why, 5 + abs(t)), order_id(2 ** 64 - 1, t * MIN, "é|USD", why, abs(t)))
        self.assertLessEqual(len(o.bases), 65)

    def test_every_broker_feature_on_one_instrument(self):
        """Programs without a `Time` input have no id at all, as before; the others the backtest's."""
        timeless = 0
        for name, s, df in random_cases() + feature_cases():
            if isinstance(df.index, pd.MultiIndex):
                continue
            with self.subTest(name=name):
                t = next((n for n, ty in s.inputs if ty.is_time), None)
                times = us(df.index)
                live, got = s.live(), {}
                names = [n for n, _ in s.inputs]
                for i, row in enumerate(df.assign(**{n: times.astype(float) for n, ty in s.inputs
                                                     if ty.is_time and n not in df})[names].to_dict("records")):
                    step = quiet(live.update, **row)
                    if t is None:
                        self.assertFalse(any("id" in o for o in (*step.intents, *step.on_close, *step.expected_fills)))
                    else:
                        got.update({(int(times[i]), k): v for k, v in ids_of(step, s.name).items()})
                timeless += t is None
                if t is not None:
                    self.assertEqual(got, expected(s, df))
        self.assertGreater(timeless, 5)

    def test_a_warning_made_an_error_loses_the_ids_not_the_run(self):
        """The engine took the bar and its step was never returned: what was working has no known id."""
        s = next(s for n, s, _ in panels() if n == "panel0")
        df = next(df for n, _, df in panels() if n == "panel0")
        live = s.live(universe=list(dict.fromkeys(df.index.get_level_values(1))))
        want = expected(s, df)
        cuts = list(sections(s, df))
        got = {}
        for i, (label, t, rows) in enumerate(cuts):
            if i == len(cuts) // 2:
                watch, live._watch = live._watch, True
                live._watch_rows = lambda *a: (_ for _ in ()).throw(UserWarning("x"))
                with self.assertRaises(UserWarning):
                    live.update(label, rows)
                live._watch = watch
                continue
            got.update({(t, k): v for k, v in ids_of(quiet(live.update, label, rows)).items()})
        for k, sides in got.items():
            for a, b in zip(sides, want[k]):
                self.assertTrue(all(x in (None, y) for x, y in zip(a, b)))

    def test_a_stop_is_named_before_its_entry_fills(self):
        """0031 §6: its base is computable on the entry's decision bar."""
        t = pd.date_range("2024-01-01", periods=8, freq="1min", tz="UTC")
        close = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0]
        fp, live = programs.fingerprint(timed), timed.live()
        entry = None
        for k, x in enumerate(close):
            step = live.update(t[k], x, x + 0.5, x - 0.5, x)
            at = T0 + k * MIN
            for o in step.intents:
                if o["reason"] == "entry" and entry is None:
                    entry = at
                    self.assertEqual(o["id"], order_id(fp, at, "timed", "entry", 0))
                if o["reason"] == "stop":
                    self.assertEqual(o["id"], order_id(fp, entry, "timed", "stop", (at - entry) // MIN))

    def test_a_bust_portfolio(self):
        @portfolio(capital=100.0, max_gross=5.0)
        def bust(open: Price, close: Price) -> Weights:
            return Weights(2.4 * weir.where(close > 0.0, 1.0, 1.0))

        t = pd.date_range("2024-01-01", periods=6, freq="1min", tz="UTC")
        rows = [(t[i], inst, 100.0 if i < 2 else 40.0, 0.0) for i in range(6) for inst in ("A", "B")
                if not (inst == "B" and i in (3, 4))]
        df = pd.DataFrame(rows, columns=["t", "instrument", "open", "_delist"]).assign(close=lambda d: d["open"])
        df = df.set_index(["t", "instrument"])
        fp = programs.fingerprint(bust)
        for warm in range(5):
            live = bust.live(universe=["A", "B"])
            if warm:
                quiet(live.warmup, df[df.index.get_level_values(0) < t[warm]])
            for k, (label, _, rows) in enumerate(list(sections(bust, df))[warm:], warm):
                step = quiet(live.update, label, rows)
                if "B" in step.intents and k >= 2:
                    self.assertEqual(step.intents["B"].id, order_id(fp, T0 + 2 * MIN, "B", "liquidation", k - 2), warm)


class RustAgrees(unittest.TestCase):
    """`weir_signals::order_id` (`engine/src/client_order_id.rs`) is tested on the same keys and against the same numbers."""

    def test_hand_picked_keys(self):
        for fp, t, inst, why, n, want in (
                (0, 0, '', '', 0, 'w0tkr1hy1cdg6h.0'),
                (18446744073709551615, 1704067200000000, 'EUR_USD', 'stop', 12, 'w4nt8q6x1f3nq9.12'),
                (7, -1, 'é', 'rebalance', 999999, 'w384nbm28cr8c5.999999'),
                (9223372036854775808, -9223372036854775808, 'a|b', 'sync', 0, 'wftnvfdsd374j1.0'),
                (12345, 9223372036854775807, 'BTC-USDT', 'rest', 100000, 'wffqspyd97exb2.100000'),
        ):
            self.assertEqual(order_id(fp, t, inst, why, n), want)

    def test_random_keys(self):
        state = 31

        def draw():  # splitmix64
            nonlocal state
            state = (state + 0x9E3779B97F4A7C15) % 2 ** 64
            z = (state ^ (state >> 30)) * 0xBF58476D1CE4E5B9 % 2 ** 64
            z = (z ^ (z >> 27)) * 0x94D049BB133111EB % 2 ** 64
            return z ^ (z >> 31)

        names = ["AAPL", "EUR_USD", "BTC-USDT", "é", "", "a|b", "日経", "x y"]
        reasons = ["entry", "exit", "stop", "target", "close", "rebalance", "liquidation", "delist", "rest", "sync",
                   "account_level"]
        ids = []
        for _ in range(10_000):
            fp, t = draw(), draw()
            t = (t - 2 ** 64 if t >= 2 ** 63 else t) >> draw() % 40
            inst = names[draw() % 8]
            inst += str(draw() % 1000)
            why, n = reasons[draw() % 11], draw() % 1_000_000
            ids.append(order_id(fp, t, inst, why, n >> draw() % 20) + "\n")
        self.assertEqual(fnv1a("".join(ids).encode()), 0xf351ea7d9619fe4d)


if __name__ == "__main__":
    unittest.main()
