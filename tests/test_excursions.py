"""Trade excursions (LUC-118): ``res.excursions(data)``, each trade's worst and best price, on design 0036, §3.5.

- An independent reference (``reference``), written from §3.4-§3.5 with none of the library's code: each trade's
  fill and exit points from the levels the bars show and the fill rules of 0014, 0022 and 0036 §3.2, the replay
  matcher's polyline (``test_orders.tv_polyline``) in whole ticks on a grid, and every point the trade held
  enumerated in time order. Compared on two random corpora (``test_entry_orders``'s stop, stop-limit and limit
  entries with ticks, capacity and margin; ``test_margin``'s market entries, reversals, liquidations, margin
  series, capacity and market-on-close), single and panel, asserting every case fires.
- Both engines; backtest == live (``backtest(live.log)``, single and panel); causality, two ways: a trade's row
  doesn't move when the bars outside it change, and closed trades don't move when the data after a cut does.
- Hand cases: §3.4's two worked bars, a short's stop on a tied bar, the tie compared in ticks, a liquidation on
  the fill bar, a limit closed at its fill bar's close, R.
- Planted bugs, each caught: the whole fill bar instead of the path from the fill, and a short's best and worst
  not swapped.
"""

import functools
import math
import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import test_entry_orders as eo  # noqa: E402
import test_margin as mg  # noqa: E402
import test_trade_management as tm  # noqa: E402
from test_guarantees import same  # noqa: E402
from test_live_panel import feed  # noqa: E402
from test_orders import tv_polyline  # noqa: E402
import weir  # noqa: E402
from weir import Bool, Costs, Margin, Orders, Price, Ratio, engine_py, excursions, lag, limit, stop, units  # noqa: E402
from weir.orders import Strategy, _excursion_inputs  # noqa: E402

N_SINGLE = int(os.environ.get("WEIR_EXCURSIONS_SINGLE", "30"))
N_PANEL = int(os.environ.get("WEIR_EXCURSIONS_PANEL", "8"))
ENGINES = ["python", "rust"] if weir.engine() == "rust" else ["python"]
quiet = mg.quiet
nan = math.nan
STOP, TARGET, EXIT, REVERSE, CLOSE, REST, LIQ = 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0


STOP_RATIO = {}  # each case's `from_entry` stop (None: no stop), from its settings


def _cases(eo_part, mg_part):
    out = []
    for prefix, part in (("eo", eo_part), ("m", mg_part)):
        for sp, s, df, r in part:
            STOP_RATIO[s] = sp["stop"]
            out.append((f"{prefix}{sp['seed']}", s, df, r))
    return out


@functools.lru_cache(maxsize=None)
def single_cases():
    """(name, strategy, data, Python result) for both corpora's first ``N_SINGLE`` single strategies."""
    return _cases(eo.single_corpus()[:N_SINGLE], mg.single_corpus()[:N_SINGLE])


@functools.lru_cache(maxsize=None)
def panel_cases():
    return _cases(eo.panel_corpus()[:N_PANEL], mg.panel_corpus()[:N_PANEL])


# --- the reference: §3.4-§3.5 from the design alone ---------------------------------------------
def _tick(s):
    ty = dict(s.inputs)["open"]
    return ty.tick


def _float_tick(s):
    """``_tick`` as a float: numpy before 2 can't round a column divided by a Fraction."""
    return None if _tick(s) is None else float(_tick(s))


def _slip(s):
    """The constant adverse move per unit (slippage and half spread), as a price."""
    c, tick = s.costs, _tick(s)
    if tick is None:
        return c.slippage + c.half_spread
    return (c.slippage_ticks + c.half_spread_ticks) * tick


def _cut_from(path, at):
    """``path`` from the first point that reaches ``at`` (the start when it is there)."""
    if at == path[0]:
        return list(path)
    for k in range(len(path) - 1):
        lo, hi = sorted(path[k:k + 2])
        if lo <= at <= hi:
            return [at] + list(path[k + 1:])
    raise AssertionError(f"{path} never reaches {at}")


def _cut_until(path, at, past=False):
    """``path`` up to the first point that reaches ``at``; ``past``: if it never does, all of it and then ``at``
    (a liquidation on its fill bar, from an extreme before the fill: design 0036, §3.4)."""
    if at == path[0]:
        return [path[0]]
    for k in range(len(path) - 1):
        lo, hi = sorted(path[k:k + 2])
        if lo <= at <= hi:
            return list(path[:k + 1]) + [at]
    if past:
        return list(path) + [at]
    raise AssertionError(f"{path} never reaches {at}")


def _decision_stop(s, entry, side):
    """The stop of a corpus strategy (``from_entry(r)``) priced from the fill: ``entry * (1 + side * r)``, on a
    grid placed by 0002 (``test_margin.on_grid``, exact), the way a fall reaches a long's stop (down)."""
    r, tick = STOP_RATIO[s], _tick(s)
    if r is None:
        return nan
    level = entry * (1.0 + side * r)
    return level if tick is None else float(mg.on_grid(mg.F(level), mg.F(tick), side < 0))


def _entry_point(side, o, lim, trig):
    """Where a fill at bar open ``o`` happens before costs (0014, 0036 §3.2), for the order resting at the last
    close: a market order (no levels) at the open; a limit at the open if it opens through it, else at it; a stop
    the same way round; a stop-limit gapped past its limit is a limit there (it fills at it), else a stop."""
    buy = side > 0
    if lim != lim and trig != trig:
        return o
    if trig == trig and lim == lim and (o > lim if buy else o < lim):
        return lim
    if trig != trig:
        return o if (o <= lim if buy else o >= lim) else lim
    return o if (o >= trig if buy else o <= trig) else trig


def _final_exit(b, e, x):
    """(slot, reason, whether an earlier fill of bar ``x`` came before it) of the fill that ends the trade
    entered at ``e`` and closed at ``x``: a bar's fills are, in time order, an exit at the open or inside the
    bar (slot 0), the entry, slot 0 again when it is a market-on-close or a liquidation after the bar's entry,
    and slot 2."""
    has_entry = b["entry_price"][x] == b["entry_price"][x]
    x1 = b["exit_price"][x] == b["exit_price"][x]
    x2 = "exit2_price" in b and b["exit2_price"][x] == b["exit2_price"][x]
    late = x1 and has_entry and b["exit_reason"][x] in (CLOSE, LIQ)
    order = ([0] if x1 and not late else []) + (["entry"] if has_entry else []) + ([0] if late else []) + (
        [2] if x2 else [])
    if has_entry and e < x:
        k = order.index("entry") - 1  # the bar's entry opens a new trade: this one ended just before it
    else:
        k = len(order) - 1  # its last exit on the bar (after its entry, when it entered on this bar)
    slot = order[k]
    reason = b["exit2_reason"][x] if slot == 2 else b["exit_reason"][x]
    return slot, reason, k > 0


def reference(s, b, ohlc, trades):
    """Per trade: (MAE, MFE, the bar of each, whether an exit level had to be inferred from the fill price).
    ``b``: the instrument's bars (column -> array, prices); ``ohlc``: its data's open, high, low, close."""
    tick = _tick(s)
    unit = (lambda x: x) if tick is None else (lambda x: x if x != x else float(round(x / tick)))
    back = (lambda x: x) if tick is None else (lambda x: x * tick)
    o, h, l, c = ([unit(v) for v in a] for a in ohlc)
    prev = (lambda k, t: unit(b[k][t - 1]) if t and k in b else nan)
    out = []
    for e, x, side in zip(trades["entry_bar"], trades["exit_bar"], trades["side"]):
        e, x = int(e), int(x)
        start = _entry_point(side, o[e], prev("entry_limit", e), prev("entry_stop", e))
        slot, why, earlier = _final_exit(b, e, x)
        inferred = False

        def held_until(path, t):
            nonlocal inferred
            if why == CLOSE:
                return path
            if why in (EXIT, REVERSE, REST):
                return path[:1]
            if why == LIQ and earlier:  # the level after an earlier fill on the bar: from the fill price
                inferred = True
                if s.capacity is not None:  # its impact isn't modelled here: not compared
                    return path
                px = unit(b["exit2_price"][t] if slot == 2 else b["exit_price"][t])
                level = px + side * unit(_slip(s))
            else:
                level = prev({STOP: "stop", TARGET: "target", LIQ: "liq_price"}[why], t)
            favourable = why == TARGET
            gap = ((path[0] >= level if side > 0 else path[0] <= level) if favourable
                   else (path[0] <= level if side > 0 else path[0] >= level))
            return _cut_until(path, path[0] if gap else level, past=why == LIQ and earlier)

        first = _cut_from(tv_polyline(o[e], h[e], l[e], c[e]), start)
        points = [(e, v) for v in (held_until(first, e) if x == e else first)]
        for t in range(e + 1, x):
            if o[t] == o[t] and h[t] == h[t] and l[t] == l[t] and c[t] == c[t]:
                points += [(t, h[t]), (t, l[t])]
        if x > e:
            points += [(x, v) for v in held_until(tv_polyline(o[x], h[x], l[x], c[x]), x)]
        values = [v for _, v in points]
        best, worst = (max(values), min(values)) if side > 0 else (min(values), max(values))
        out.append((back(worst), back(best), next(t for t, v in points if v == worst),
                    next(t for t, v in points if v == best), inferred, why, slot, e == x, back(start), o[e]))
    return out


def reference_failures(name, s, b, ohlc, trades, got) -> tuple:
    """(failures, the events seen). ``got``: ``excursions()``'s rows for ``trades``. Exact, except an exit level
    inferred from a fill price (relative 1e-12) and a capacity strategy's (its impact isn't modelled) there."""
    failures, seen = [], {}
    ref = reference(s, b, ohlc, trades)
    entry = trades["entry_price"].to_numpy(dtype=float)
    side = trades["side"].to_numpy(dtype=float)
    stop_at = np.array([_decision_stop(s, x, d) for x, d in zip(entry, side)], dtype=float)
    unit = 1.0 if _tick(s) is None else _tick(s)
    for i, (mae, mfe, mae_bar, mfe_bar, inferred, why, slot, same_bar, fill, open_) in enumerate(ref):
        row = got.iloc[i]
        inside = fill != open_ * unit
        for k, flag in (("liquidation", why == LIQ), ("liquidation after a fill on its bar", inferred),
                        ("market-on-close", why == CLOSE), ("exit at the open", why in (EXIT, REVERSE, REST)),
                        ("stop or target", why in (STOP, TARGET)), ("exit on the fill bar", same_bar),
                        ("fill inside the bar", inside), ("short", side[i] < 0), ("second exit slot", slot == 2),
                        ("ticked", _tick(s) is not None), ("with R", stop_at[i] == stop_at[i])):
            seen[k] = seen.get(k, 0) + bool(flag)
        if inferred and s.capacity is not None:
            seen["skipped"] = seen.get("skipped", 0) + 1
            continue
        d = abs(entry[i] - stop_at[i])
        d = d if d > 0.0 else nan
        want = {"fill_price": fill, "mae": mae, "mfe": mfe, "mae_pct": 100.0 * (side[i] * (mae - fill)) / abs(fill),
                "mfe_pct": 100.0 * (side[i] * (mfe - fill)) / abs(fill), "stop_distance": d,
                "mae_r": (side[i] * (mae - entry[i])) / d, "mfe_r": (side[i] * (mfe - entry[i])) / d,
                "mae_bar": mae_bar, "mfe_bar": mfe_bar}
        for k, v in want.items():
            g = row[k]
            ok = same(g, v) if not inferred else (np.isclose(g, v, rtol=1e-12, atol=0.0) or same(g, v))
            if not ok:
                failures.append((name, i, k, g, v))
    return failures, seen


def single_failures(cases):
    failures, seen = [], {}
    for name, s, df, res in cases:
        got = res.excursions(df)
        b = {k: res.bars[k].to_numpy() for k in res.bars.columns}
        ohlc = [df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close")]
        f, n = reference_failures(name, s, b, ohlc, res.trades, got)
        failures += f
        for k, v in n.items():
            seen[k] = seen.get(k, 0) + v
    return failures, seen


def panel_failures(cases):
    failures, seen = [], {}
    for name, s, df, res in cases:
        got = res.excursions(df)
        for lane in res.instruments:
            rows = res._rows[lane]
            keep = (res.trades["instrument"] == lane).to_numpy()
            b = {k: res.bars[k].to_numpy()[rows] for k in res.bars.columns}
            ohlc = [df[k].to_numpy(dtype=float)[rows] for k in ("open", "high", "low", "close")]
            f, n = reference_failures(f"{name}/{lane}", s, b, ohlc, res.trades[keep], got[keep])
            failures += f
            for k, v in n.items():
                seen[k] = seen.get(k, 0) + v
        seen["panel trades"] = seen.get("panel trades", 0) + len(res.trades)
    return failures, seen


class Reference(unittest.TestCase):
    def test_single(self):
        failures, seen = single_failures(single_cases())
        self.assertEqual(failures[:5], [])
        for k in ("liquidation", "liquidation after a fill on its bar", "market-on-close", "exit at the open",
                  "stop or target", "exit on the fill bar", "fill inside the bar", "short", "second exit slot",
                  "ticked", "with R"):
            with self.subTest(event=k):
                self.assertGreater(seen.get(k, 0), 3, seen)
        self.assertLess(seen.get("skipped", 0), seen["liquidation"] / 4, seen)

    def test_panels_and_sleeves(self):
        failures, seen = panel_failures(panel_cases())
        self.assertEqual(failures[:5], [])
        self.assertGreater(seen["panel trades"], 200, seen)
        for k in ("liquidation", "fill inside the bar", "short", "exit at the open", "market-on-close"):
            with self.subTest(event=k):
                self.assertGreater(seen.get(k, 0), 3, seen)

    def test_the_path_follows_the_replay_matchers_polyline(self):
        """The broker's path functions, which ``excursions`` reads (``engine_py.tv_path``, ``path_segment``,
        ``path_best``), and its own ``_held_until``, against the replay matcher's polyline and this file's cuts."""
        rng = np.random.default_rng(5)
        for _ in range(2000):
            o, c = rng.integers(0, 20, 2)
            h, lo = max(o, c) + rng.integers(0, 6), min(o, c) - rng.integers(0, 6)
            at = float(rng.integers(lo, h + 1))
            for ticked in (False, True):
                self.assertEqual(engine_py.tv_path(float(o), float(h), float(lo), float(c), ticked),
                                 tuple(tv_polyline(o, h, lo, c)))
            path = engine_py.tv_path(float(o), float(h), float(lo), float(c))
            seg = engine_py.path_segment(path, at)
            held = _cut_from(path, at)
            self.assertEqual((engine_py.path_best(1.0, path, seg, at), engine_py.path_best(-1.0, path, seg, at)),
                             (max(held), min(held)))
            self.assertEqual(excursions._held_until(path, at), tuple(_cut_until(path, at)))
        with self.assertRaises(ValueError):
            excursions._held_until((10.0, 11.0, 9.0, 10.0), 8.0)


# --- the guarantees ------------------------------------------------------------------------------
def frame_same(a, b) -> bool:
    if list(a.columns) != list(b.columns) or not a.index.equals(b.index):
        return False
    numeric = pd.api.types.is_numeric_dtype
    return all(same(a[k].to_numpy(dtype=float), b[k].to_numpy(dtype=float)) if numeric(a[k]) and numeric(b[k])
               else list(a[k]) == list(b[k]) for k in a.columns)


class Guarantees(unittest.TestCase):
    def test_both_engines(self):
        for name, s, df, res in single_cases()[::3] + panel_cases()[::2]:
            want = res.excursions(df)
            for engine in ENGINES:
                with self.subTest(name=name, engine=engine):
                    self.assertTrue(frame_same(quiet(s.backtest, df, engine=engine).excursions(df), want))

    def test_backtest_equals_live(self):
        """One instrument live (a single strategy keeps no log: its warmup, fed bar by bar, gives the result)."""
        for name, s, df, res in single_cases()[::4]:
            for engine in ENGINES:
                again = quiet(s.live(engine=engine).warmup, df)
                with self.subTest(name=name, engine=engine):
                    self.assertTrue(frame_same(again.excursions(df), res.excursions(df)))

    def test_backtest_equals_live_panels(self):
        for name, s, df, res in panel_cases()[::3]:
            for engine in ENGINES:
                _, _, live = quiet(feed, s, df, engine)
                again = quiet(s.backtest, live.log, engine=engine)
                with self.subTest(name=name, engine=engine):
                    self.assertTrue(frame_same(again.excursions(live.log), res.excursions(df)))

    def test_a_row_reads_only_the_bars_inside_its_trade(self):
        """The bars outside a trade changed at random (all but the other trades' entry and exit bars, whose
        paths must still reach their fills; the check that the data marks the result's positions is off, since
        these bars no longer do): its row stays as it was."""
        rng = np.random.default_rng(6)
        checked = 0
        for name, s, df, res in single_cases()[::2]:
            if not len(res.trades):
                continue
            layout = quiet(s._prepare_single, df, {})
            inputs = _excursion_inputs(s, layout, res.bars)
            ohlc = inputs["ohlc"]
            b = {k: res.bars[k].to_numpy() for k in res.bars.columns}
            want = excursions.table(b, inputs, s, res.trades)
            ends = np.r_[res.trades["entry_bar"].to_numpy(), res.trades["exit_bar"].to_numpy()]
            for i in rng.choice(len(res.trades), min(4, len(res.trades)), replace=False):
                e, x = int(res.trades["entry_bar"].iat[i]), int(res.trades["exit_bar"].iat[i])
                outside = np.ones(ohlc.shape[1], dtype=bool)
                outside[e:x + 1] = False
                outside[ends] = False
                mid = rng.integers(1, 1000, int(outside.sum())).astype(float)
                noisy = ohlc.copy()
                noisy[:, outside] = [mid, mid + 7.0, mid - 7.0, mid + 1.0]
                with mock.patch.object(excursions._Walker, "check_marks", lambda self: None):
                    got = excursions.table(b, dict(inputs, ohlc=noisy), s, res.trades)
                with self.subTest(name=name, trade=int(i)):
                    self.assertTrue(frame_same(got.iloc[[i]], want.iloc[[i]]))
                checked += 1
        self.assertGreater(checked, 40)

    def test_causality(self):
        """The data after a cut changed: every trade closed by the cut keeps its row."""
        rng = np.random.default_rng(7)
        checked = 0
        for name, s, df, res in single_cases()[::2]:
            cut = int(rng.integers(len(df) // 3, len(df)))
            corpus = eo if name.startswith("eo") else mg
            noisy = corpus.perturb(df, np.arange(len(df)) > cut, np.random.default_rng(3), _float_tick(s))
            other = quiet(s.backtest, noisy, engine="python")
            a, b = res.excursions(df), other.excursions(noisy)
            a, b = a[a["exit_bar"] <= cut], b[b["exit_bar"] <= cut]
            with self.subTest(name=name, cut=cut):
                self.assertTrue(frame_same(a, b))
            checked += len(a)
        self.assertGreater(checked, 200)

    def test_the_data_must_be_the_backtests(self):
        name, s, df, res = single_cases()[0]
        with self.assertRaises(ValueError):
            res.excursions(df.iloc[:-1])
        with self.assertRaises(ValueError):
            res.excursions(df.set_index(df.index + pd.Timedelta("1min")))
        _, ps, pdf, pres = panel_cases()[0]
        with self.assertRaises(TypeError):
            pres.excursions(pdf.xs(pres.instruments[0], level=1))

    def test_other_prices_are_refused(self):
        """The same rows with other prices (adjusted, halved; shifted down by 1) don't mark the result's positions
        at its equity, on every case with a trade."""
        checked = 0
        for name, s, df, res in single_cases()[::3] + panel_cases()[::4]:
            if not len(res.trades):
                continue
            px = ["open", "high", "low", "close"]
            unit = _float_tick(s) or 0.0
            for other in (df.assign(**{k: np.round(df[k] / 2 / (unit or 1)) * (unit or 1) for k in px}),
                          df.assign(**{k: df[k] - 1.0 for k in px})):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "the data doesn't match the result"):
                    res.excursions(other)
            checked += 1
        self.assertGreater(checked, 10)


class AgainstTheBroker(unittest.TestCase):
    """Design 0036 phase 2's broker keeps the trade's best price since the fill (``best_price``, §3.5) for
    strategies with trade management: on its random corpora (fill-bar brackets, trailing stops, breakeven, stop
    and limit entries, ticks, capacity, margin, panels), every trade's MFE is the broker's ``best_price`` at the
    trade's last close before its exit bar, unless the MFE was reached on the exit bar itself, where it can only
    be better. Every excursion is computed with the data checks on."""

    def cases(self):
        return ([(f"tm{sp['seed']}", s, df, r) for sp, s, df, r in tm.single_corpus()[:N_SINGLE]]
                + [(f"tw{seed}", s, df, r) for seed, s, df, r in tm.wide_corpus()[:N_SINGLE // 2]]
                + [(f"tp{seed}", s, df, r) for seed, s, df, r in tm.panel_corpus()[:N_PANEL]])

    def test_mfe_is_the_brokers_best_price(self):
        checked = later = fill_bar_exits = 0
        for name, s, df, res in self.cases():
            x = res.excursions(df)
            lanes = res.instruments if isinstance(res, weir.PanelResult) else [None]
            for lane in lanes:
                bars = res.bars if lane is None else res.bars.iloc[res._rows[lane]]
                best = bars["best_price"].to_numpy()
                rows = x if lane is None else x[x["instrument"] == lane]
                for r in rows.itertuples():
                    if r.exit_bar == r.entry_bar:
                        fill_bar_exits += 1
                        continue
                    b = best[r.exit_bar - 1]
                    with self.subTest(name=name, lane=lane, entry=r.entry_bar):
                        if r.mfe_bar < r.exit_bar:
                            self.assertTrue(same(r.mfe, b))
                            checked += 1
                        else:
                            self.assertGreaterEqual(r.side * (r.mfe - b), 0.0)
                            later += 1
        self.assertGreater(checked, 1000)
        self.assertGreater(later, 100)
        self.assertGreater(fill_bar_exits, 100)


# --- hand cases ----------------------------------------------------------------------------------
def hand(rows, *, entry="market", tick=None, margin=None, moc=False, size=units(100), capital=10_000.0,
         frozen=False, fill_bar=False):
    """A strategy over hand-written bars ``(o, h, l, c, sig, lvl, sl, ex, flag)``: an entry ``sig`` (market, or
    a stop or limit at ``lvl``), an absolute stop ``sl``, a market exit ``ex``, a market-on-close one bar after
    ``flag``; its Python result (Rust's bars checked equal) and its data."""
    P = Price if tick is None else Price(tick=tick)

    def rules(open: P, high: P, low: P, close: P, sig: Ratio, lvl: Price, sl: Price, ex: Bool,
              flag: Bool) -> Orders:
        kw = {}
        if entry == "stop":
            kw["entry_type"] = stop(lvl)
        elif entry == "limit":
            kw["entry_type"] = limit(lvl)
        if moc:
            kw["exit_on_close"] = lag(flag, 1)
        return Orders(entry=sig, exit=ex, stop=sl, frozen=frozen, exits_on_fill_bar=fill_bar, **kw)

    s = Strategy(rules, "hand", size=size, capital=capital, margin=margin, costs=Costs())
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "sig", "lvl", "sl", "ex", "flag"], dtype=float)
    out = [quiet(s.backtest, df, engine=e) for e in ENGINES]
    for r in out[1:]:
        assert same(r.bars.to_numpy(dtype=float), out[0].bars.to_numpy(dtype=float)), "Rust != Python"
    return out[0], df


class Hand(unittest.TestCase):
    def row(self, res, df, i=0):
        return res.excursions(df).iloc[i]

    def test_section_3_4_first_bar(self):
        """§3.4's first bar: a buy stop at 10.00 (stop 9.90) on o 9.95, h 10.20, l 9.85, c 10.10, so the path is
        9.95 -> 9.85 -> 10.20 -> 10.10 and the fill at 10.00 comes after the low; the trade exits at the next
        open, on a bar whose range it never holds. The stop moves up to 9.95 at the fill bar's close: R stays the
        distance to 9.90, the stop known at the decision."""
        res, df = hand([[10, 10, 10, 10, 1, 10.0, 9.9, 0, 0], [9.95, 10.2, 9.85, 10.1, 0, nan, 9.95, 1, 0],
                        [10.05, 10.5, 9.0, 10.3, 0, nan, 9.95, 0, 0]], entry="stop")
        r = self.row(res, df)
        self.assertEqual((r.entry_bar, r.exit_bar, r.entry_price), (1, 2, 10.0))
        self.assertEqual((r.mae, r.mfe, r.mae_bar, r.mfe_bar), (10.0, 10.2, 1, 1))
        path = excursions.tv_path(9.95, 10.2, 9.85, 10.1)
        seg = excursions.path_segment(path, 10.0)
        self.assertEqual((excursions.path_best(1, path, seg, 10.0), excursions.path_best(-1, path, seg, 10.0)),
                         (10.2, 10.0))
        self.assertEqual(r.mae_pct, 0.0)
        self.assertEqual(res.bars["stop"].iat[1], 9.95)
        self.assertEqual(r.stop_distance, 10.0 - 9.9)
        self.assertEqual((r.mae_r, r.mfe_r), (0.0, (10.2 - 10.0) / (10.0 - 9.9)))

    def test_section_3_4_second_bar(self):
        """o 9.95, h 10.05, l 9.80: the path is 9.95 -> 10.05 -> 9.80 -> close and the fill at 10.00 comes before
        the high. Without D6 the stop doesn't act on the fill bar, so the trade holds the low; the next bar gaps
        through the stop and exits at its open. The fill bar's path up to the stop, as D6 will scan it, is
        10.00 -> 10.05 -> 9.90."""
        res, df = hand([[10, 10, 10, 10, 1, 10.0, 9.9, 0, 0], [9.95, 10.05, 9.8, 9.85, 0, nan, 9.9, 0, 0],
                        [9.85, 9.95, 9.7, 9.9, 0, nan, 9.9, 0, 0]], entry="stop")
        r = self.row(res, df)
        self.assertEqual((r.entry_bar, r.exit_bar, res.trades["reason"].iat[0]), (1, 2, "stop"))
        self.assertEqual((r.mae, r.mfe, r.mae_bar, r.mfe_bar), (9.8, 10.05, 1, 1))
        path = excursions.tv_path(9.95, 10.05, 9.8, 9.85)
        seg = excursions.path_segment(path, 10.0)
        self.assertEqual(excursions._held_until((10.0,) + path[seg + 1:], 9.9), (10.0, 10.05, 9.9))

    def test_section_3_4_second_bar_with_its_stop_on_the_fill_bar(self):
        """The same bar with ``exits_on_fill_bar=True`` (D6): the stop at 9.90 acts after the fill, on the way down
        from 10.05, so the trade holds 10.00 -> 10.05 -> 9.90 and ends there, on its fill bar."""
        res, df = hand([[10, 10, 10, 10, 1, 10.0, 9.9, 0, 0], [9.95, 10.05, 9.8, 9.85, 0, nan, 9.9, 0, 0],
                        [9.85, 9.95, 9.7, 9.9, 0, nan, 9.9, 0, 0]], entry="stop", fill_bar=True)
        r = self.row(res, df)
        self.assertEqual((r.entry_bar, r.exit_bar, res.trades["reason"].iat[0]), (1, 1, "stop"))
        self.assertEqual((r.fill_price, r.mae, r.mfe, r.mae_bar, r.mfe_bar), (10.0, 9.9, 10.05, 1, 1))
        self.assertEqual(r.stop_distance, 10.0 - 9.9)

    def test_a_short_stopped_on_a_tied_bar(self):
        """Short 100 at 100 (stop 105). Bar 1 (the fill at the open): 100 -> 98 -> 103 -> 101. Bar 2 ties
        (h - o = o - l = 6), so the low comes first: 101 -> 95 -> 107; the stop at 105 fills on the way up and the
        107 after it isn't held. Best (lowest) 95, worst (highest) 105."""
        res, df = hand([[100, 100, 100, 100, -1, nan, 105, 0, 0], [100, 103, 98, 101, 0, nan, 105, 0, 0],
                        [101, 107, 95, 96, 0, nan, 105, 0, 0], [96, 96, 96, 96, 0, nan, 105, 0, 0]])
        r = self.row(res, df)
        self.assertEqual((r.side, r.entry_bar, r.exit_bar, res.trades["reason"].iat[0]), (-1, 1, 2, "stop"))
        self.assertEqual((r.mae, r.mfe, r.mae_bar, r.mfe_bar), (105.0, 95.0, 2, 2))
        self.assertEqual((r.mae_pct, r.mfe_pct, r.stop_distance, r.mae_r, r.mfe_r), (-5.0, 5.0, 5.0, -1.0, 1.0))

    def test_the_tie_is_in_ticks(self):
        """On a cent grid, o 1.10, h 1.20, l 1.00 is a tie in ticks (10 and 10), though in floats h - o is the
        smaller: the low comes first. A sell stop at 1.05 fills on the way down, then holds the high."""
        self.assertLess(1.2 - 1.1, 1.1 - 1.0)
        res, df = hand([[1.1, 1.1, 1.1, 1.1, -1, 1.05, nan, 0, 0], [1.1, 1.2, 1.0, 1.1, 0, nan, nan, 1, 0],
                        [1.1, 1.1, 1.1, 1.1, 0, nan, nan, 0, 0]], entry="stop", tick=0.01)
        r = self.row(res, df)
        self.assertEqual((r.side, r.entry_price, r.mae, r.mfe, r.mae_bar, r.mfe_bar), (-1, 1.05, 1.2, 1.0, 1, 1))
        self.assertTrue(math.isnan(r.stop_distance) and math.isnan(r.mae_r))

    def test_a_liquidation_on_the_fill_bar(self):
        """Long 400 at 100 on $10,000, maintenance 20%: L = (400 * 100 - 10,000) / (400 * 0.8) = 93.75, rebuilt
        after the fill. The bar goes 100 -> 101 -> 90 -> 95: liquidated at 93.75 on the way down."""
        res, df = hand([[100, 100, 100, 100, 1, nan, nan, 0, 0], [100, 101, 90, 95, 0, nan, nan, 0, 0],
                        [95, 95, 95, 95, 0, nan, nan, 0, 0]],
                       size=units(400), margin=Margin(initial=0.25, maintenance=0.2, liquidation_fee_pct=0.0))
        r = self.row(res, df)
        self.assertEqual((res.trades["reason"].iat[0], r.entry_bar, r.exit_bar), ("liquidation", 1, 1))
        self.assertEqual((r.mae, r.mfe, r.mae_bar, r.mfe_bar), (93.75, 101.0, 1, 1))

    def test_a_limit_closed_at_its_fill_bars_close(self):
        """A buy limit at 9.50 (stop 9.00) on 10.0 -> 10.3 -> 9.2 -> 9.8 fills on the way down, after the high,
        and the market-on-close closes it at 9.8: it held 9.5 -> 9.2 -> 9.8. No stop is left at that close, but R
        is the distance to the decision's stop, 0.5."""
        res, df = self.limit_closed_at_its_fill_bars_close()
        r = self.row(res, df)
        self.assertEqual((res.trades["reason"].iat[0], r.entry_bar, r.exit_bar), ("close", 1, 1))
        self.assertEqual((r.mae, r.mfe), (9.2, 9.8))
        self.assertTrue(math.isnan(res.bars["stop"].iat[1]))
        self.assertEqual((r.stop_distance, r.mae_r, r.mfe_r), (0.5, (9.2 - 9.5) / 0.5, (9.8 - 9.5) / 0.5))

    def limit_closed_at_its_fill_bars_close(self):
        return hand([[10, 10, 10, 10, 1, 9.5, 9.0, 0, 1], [10.0, 10.3, 9.2, 9.8, 0, nan, 9.0, 0, 0],
                     [9.8, 9.8, 9.8, 9.8, 0, nan, 9.0, 0, 0]], entry="limit", moc=True)

    def test_r_of_a_resting_entry_is_the_stop_at_its_fill(self):
        """A buy limit at 97 placed at bar 0, with the stop series 90, 92, 93 at bars 0 to 2, fills at bar 3
        (where the stop reads 94). Without ``frozen``, R is the distance to the stop read at the last close before
        the fill, 93: 4, the same as for the same order placed again at every bar. With ``frozen=True`` it is the
        level the broker froze, the stop read where the order was placed: 90 placed once, 93 placed at bar 2."""
        def rows(repeat):
            sig = [1, repeat, repeat]
            return ([[100, 100, 100, 100, sig[k], 97.0, sl, 0, 0] for k, sl in enumerate((90.0, 92.0, 93.0))]
                    + [[98, 99, 96, 98, 0, nan, 94.0, 1, 0], [98, 98, 98, 98, 0, nan, 94.0, 0, 0]])
        for repeat, frozen, want in ((0, False, 4.0), (1, False, 4.0), (0, True, 7.0), (1, True, 4.0)):
            res, df = hand(rows(repeat), entry="limit", frozen=frozen)
            r = self.row(res, df)
            with self.subTest(repeat=repeat, frozen=frozen):
                self.assertEqual((r.entry_bar, r.entry_price), (3, 97.0))
                self.assertEqual(r.stop_distance, want)
                if frozen:  # the level the broker froze is the stop it applies from the bar after the fill
                    self.assertEqual(res.bars["stop"].iat[3], 97.0 - want)

    def test_a_fill_outside_its_bar_is_refused(self):
        """The same bars with the fill bar's low raised above the limit: the limit couldn't have filled there."""
        res, df = self.limit_closed_at_its_fill_bars_close()
        other = df.copy()
        other.loc[1, "low"] = 9.6
        with self.assertRaisesRegex(ValueError, r"fill at 9.5 outside bar 1's low-high \(9.6-10.3\)"):
            res.excursions(other)

    def test_a_stop_entry_liquidated_on_an_extreme_before_its_fill(self):
        """Design 0036, §3.4's last paragraph: 0022 liquidates on the fill bar against both extremes, so it can
        fire on one from before the fill. Long 400 at a buy stop of 10.00 on $1,000, maintenance 20%: L = (4,000 -
        1,000) / (400 * 0.8) = 9.375. The bar goes 9.95 -> 9.30 -> 10.70 -> 10.50: the fill at 10.00 comes after
        the low, and the liquidation at 9.375 too. The trade held 10.00 -> 10.70 -> 10.50, then lost at 9.375."""
        res, df = hand([[10, 10, 10, 10, 1, 10.0, nan, 0, 0], [9.95, 10.7, 9.3, 10.5, 0, nan, nan, 0, 0],
                        [10.5, 10.5, 10.5, 10.5, 0, nan, nan, 0, 0]], entry="stop", size=units(400),
                       capital=1000.0, margin=Margin(initial=0.25, maintenance=0.2, liquidation_fee_pct=0.0))
        r = self.row(res, df)
        self.assertEqual((res.trades["reason"].iat[0], r.entry_bar, r.exit_bar), ("liquidation", 1, 1))
        self.assertEqual((r.fill_price, r.mae, r.mfe, r.mae_pct), (10.0, 9.375, 10.7, -6.25))

    def test_a_short_stop_entry_liquidated_on_an_extreme_before_its_fill(self):
        """The mirror: short 400 at a sell stop of 10.00 on $1,000, L = (1,000 + 4,000) / (400 * 1.2) = 10.4166...
        The bar goes 10.05 -> 10.70 -> 9.30 -> 9.50: the high before the fill liquidates it."""
        res, df = hand([[10, 10, 10, 10, -1, 10.0, nan, 0, 0], [10.05, 10.7, 9.3, 9.5, 0, nan, nan, 0, 0],
                        [9.5, 9.5, 9.5, 9.5, 0, nan, nan, 0, 0]], entry="stop", size=units(400),
                       capital=1000.0, margin=Margin(initial=0.25, maintenance=0.2, liquidation_fee_pct=0.0))
        r = self.row(res, df)
        level = (1000.0 + 400.0 * 10.0) / (400.0 * 1.2)
        self.assertEqual((res.trades["reason"].iat[0], r.side, r.entry_bar, r.exit_bar), ("liquidation", -1, 1, 1))
        self.assertEqual((r.fill_price, r.mae, r.mfe), (10.0, level, 9.3))

    def test_bars_without_prices_move_nothing_and_the_summary(self):
        res, df = hand([[100, 100, 100, 100, 1, nan, nan, 0, 0], [100, 102, 99, 101, 0, nan, nan, 0, 0],
                        [nan, nan, nan, nan, 0, nan, nan, 0, 0], [101, 104, 100, 103, 0, nan, nan, 1, 0],
                        [103, 103, 103, 103, -1, nan, nan, 0, 0], [103, 104, 102, 102, 0, nan, nan, 0, 0],
                        [102, 102, 102, 102, 0, nan, nan, 1, 0], [105, 105, 105, 105, 0, nan, nan, 0, 0]])
        x = res.excursions(df)
        self.assertEqual(list(x.mae), [99.0, 105.0])
        self.assertEqual(list(x.mfe), [104.0, 102.0])
        summary = res.excursion_summary(df)
        self.assertEqual(list(summary.index), ["all", "winners", "losers"])
        self.assertEqual(list(summary.trades), [2, 1, 1])
        self.assertEqual(summary.at["winners", "median_mae_pct"], -1.0)


# --- planted bugs ----------------------------------------------------------------------------------
def whole_fill_bar(path, level):
    return 0  # every fill on the first segment: the path from it holds both extremes, the whole bar


_trade = excursions._Walker.trade


def unswapped_short(self, tr):
    fill, mae, mfe, stop, mae_bar, mfe_bar = row = _trade(self, tr)
    return (fill, mfe, mae, stop, mfe_bar, mae_bar) if self.qty[tr["entry_bar"]] < 0.0 else row


class PlantedBugs(unittest.TestCase):
    def caught(self, hand_case):
        failures, _ = single_failures(single_cases()[:20])
        self.assertGreater(len(failures), 0)
        with self.assertRaises(AssertionError):
            hand_case()

    def test_the_whole_fill_bar(self):
        with mock.patch.object(excursions, "path_segment", whole_fill_bar):
            self.caught(Hand("test_section_3_4_first_bar").test_section_3_4_first_bar)

    def test_a_shorts_sign_flipped(self):
        with mock.patch.object(excursions._Walker, "trade", unswapped_short):
            self.caught(Hand("test_a_short_stopped_on_a_tied_bar").test_a_short_stopped_on_a_tied_bar)


if __name__ == "__main__":
    unittest.main()
