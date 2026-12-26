"""The portfolio broker (design 0015): the Python reference (phase 1) and
the Rust engine (phase 2).

A ``@portfolio`` returns target weights per instrument; one account with
shared cash trades toward them (``engine_py.Portfolio``, mirrored by
``engine/src/portfolio.rs``). Checked here:

* **The crypto study** (§7.1, the acceptance test): the study's own
  ``momentum`` signal and ``simulate`` against the same portfolios as
  ``@portfolio`` strategies, with the five switches, to relative 1e-10 on
  every equity row and 1e-12 on every turnover; and the defaults' effects,
  one switch at a time, with the W0906 counts at ``cash_buffer=0.01`` and 0.
* **Invariants** on random portfolios and random OHLC panels (listings,
  delistings, gaps, NaN bars), by independent code: the account recomputed in
  ``Fraction``s, cash and units replayed from the fills, costs, long-only,
  the cash floor, the caps, delistings.
* **Schedules and causality:** the batch schedule equals an independent row
  schedule that adds lanes as instruments list, bit for bit; outputs at or
  before *t* don't change when later rows change or a later instrument lists.
* **The cost solve** against an exact piecewise-linear solve in ``Fraction``s,
  the stop rule's two-cycle and its 32-step cap.
* **Single-lane cases, hand cases** (cash shortfalls and the buffer, the
  caps, absent lanes, delisting, liquidation) and **planted bugs**.
* **Rust == Python** (phase 2): every output, bit for bit, on the random
  portfolios and panels, on single frames and on the crypto study's
  portfolios; Rust's live panel (one cross-section per update, lanes added
  as they list) equals the batch schedule; ``engine="auto"`` runs Rust.
"""

import math
import os
import sys
import unittest
import warnings
from fractions import Fraction
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "case-studies", "crypto-momentum"))

import crypto_momentum_oracle as oracle  # noqa: E402
import study as st  # noqa: E402
import weir  # noqa: E402
from test_guarantees import same  # noqa: E402
from test_crypto_momentum import synth  # noqa: E402
from test_panel_strategies import ohlc_panel  # noqa: E402
from weir import (Bool, Costs, Orders, Price, Ratio, Time, WeirError, WeirWarning, Weights,  # noqa: E402
                  cs_count, cs_rank, cs_top, cs_zscore, engine_py, isnan, lag, percent_of_equity,
                  portfolio, strategy, weekday, where)

pf_mod = sys.modules["weir.portfolio"]
NAN = float("nan")
N_RANDOM = int(os.environ.get("WEIR_PORTFOLIOS", "40"))
DAY = pd.Timedelta(days=1)


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kwargs)


def caught_codes(fn, *args, **kwargs):
    """(result, [WeirWarning codes]) of a call."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn(*args, **kwargs)
    return out, [str(x.message)[:5] for x in w if issubclass(x.category, WeirWarning)]


# =============================================================================
# The crypto study (design 0015, §7)
# =============================================================================
PARITY = dict(st.PUBLISHED.params)  # fills="close", cost_basis="pre_trade", absent="last_close", cash_buffer=0
KINDS = (("lo", 7), ("lo", 28), ("ls", 14), ("ls", 28), ("ew", None))


def study_portfolio(kind, L, fee, **kw):
    """The study's portfolio as a `@portfolio`, as the study itself defines it
    (`study.momentum_portfolio`): its own `momentum` signal, its quintiles, its
    schedule (Mondays, once 20 pairs are liquid)."""
    return st.momentum_portfolio(kind, L, fee, **kw)


def parity_panel(seed: int, gapped_opens: bool = False) -> pd.DataFrame:
    """The study's synthetic panel (test_crypto_momentum.synth: momentum,
    delistings while held) plus late listings, missing days (gaps) and a
    crash: one coin loses 95% in a day and delists two days later. Opens are
    the previous close (a 24/7 market), or with ``gapped_opens`` the previous
    close moved by N(0, 1%) (a market that closes overnight)."""
    rng = np.random.default_rng(seed + 100)
    long = synth(N=40, D=600, seed=seed, mom=0.003, delist_below=40.0)
    frames = []
    for j, (name, g) in enumerate(long.groupby(level="instrument", sort=True)):
        g = g.copy()
        if j % 7 == 3:                                        # a late listing
            g = g.iloc[int(rng.integers(40, 250)):]
        if j % 5 == 1 and len(g) > 100:                       # missing days, Mondays included
            keep = np.ones(len(g), dtype=bool)
            keep[1:-1] = rng.random(len(g) - 2) > 0.03
            g = g[keep]
        if j == 11 and len(g) > 300:                           # a crash, then a delisting
            c = g["close"].to_numpy().copy()
            c[250:] *= 0.05
            g = g.iloc[:253].assign(close=c[:253])
        frames.append(g)
    long = pd.concat(frames).sort_index()
    prev = long.groupby(level="instrument")["close"].shift(1).fillna(long["close"])
    long["open"] = prev * (np.exp(rng.normal(0, 0.01, len(long))) if gapped_opens else 1.0)
    return long


def study_reference(long):
    """The study's original pipeline on a panel (`crypto_momentum_oracle`, the
    pandas step it published with): (wide data, rebalance rows)."""
    out = quiet(st.momentum.backtest, long[["close", "quote_volume"]], engine="python")
    w = oracle.to_wide(long, out)
    return w, oracle.rebalance_rows(w["dates"], w["liquid"])


def study_weights(w, reb, kind, L):
    if kind == "ew":
        return oracle.quintile_weights(np.where(w["liquid"][reb], 1.0, np.nan), "ew")
    return oracle.quintile_weights(w["ranks"][L][reb], kind)


class CryptoStudy(unittest.TestCase):
    """§7.1: the study's portfolios reproduced, and §7.2's differences measured."""

    @classmethod
    def setUpClass(cls):
        cls.panels = {seed: parity_panel(seed) for seed in (4, 9)}
        cls.refs = {seed: study_reference(p) for seed, p in cls.panels.items()}

    def test_reproduces_crypto_study(self):
        for seed, long in self.panels.items():
            w, reb = self.refs[seed]
            n_liq = w["liquid"].sum(axis=1)
            mondays = np.flatnonzero(w["dates"].dayofweek == 0)
            self.assertTrue((n_liq[mondays[mondays >= reb[0]]] >= st.MIN_PAIRS).all(),
                            "the schedule needs the liquid count to stay at 20 or more")
            data = long.assign(_delist=0.0)  # switch: hold a delisted coin until the next rebalance
            delisted_held = 0
            for kind, L in KINDS:
                W = study_weights(w, reb, kind, L)
                delisted_held += oracle.delist_events(reb, W, w["last_row"], len(w["dates"]))
                for fee in (st.FEE, 0.0):
                    with self.subTest(seed=seed, kind=kind, L=L, fee=fee):
                        eq, to = oracle.simulate(w["price"], reb, W, fee)
                        res = quiet(study_portfolio(kind, L, fee, **PARITY).backtest, data)
                        got = res.equity.to_numpy()
                        self.assertTrue(np.all(np.isfinite(eq[reb[0]:])) and np.all(eq[reb[0]:] > 0),
                                        "the study's equity must stay positive (Weir liquidates where it clamps)")
                        np.testing.assert_allclose(got[reb[0]:], eq[reb[0]:], rtol=1e-10, atol=0)
                        self.assertTrue(np.all(got[:reb[0]] == 1.0))
                        self.assertEqual(list(res.turnover.index), list(w["dates"][reb]))
                        np.testing.assert_allclose(res.turnover.to_numpy(), to, rtol=0, atol=1e-12)
            self.assertGreater(delisted_held, 0, "the panel must delist coins while they are held")

    def test_defaults_and_cash_buffer_evidence(self):
        """§7.2: each switch's effect alone on final equity, and the W0906
        counts at the default cash buffer and at 0 (D15). Printed with -s."""
        lines = []
        for gapped in (False, True):
            for seed in (4, 9):
                long = parity_panel(seed, gapped_opens=gapped) if gapped else self.panels[seed]
                for kind, L in (("lo", 7), ("ls", 14), ("ew", None)):
                    base = quiet(study_portfolio(kind, L, st.FEE, **PARITY).backtest, long.assign(_delist=0.0))
                    final = base.equity.iloc[-1]
                    effects = {}
                    for name, kw, delist in (("next open", {"fills": "tradingview"}, False),
                                             ("fees on fills", {"cost_basis": "solve"}, False),
                                             ("absent held", {"absent": "hold"}, False),
                                             ("delist at last close", {}, True),
                                             ("cash buffer 1%", {"cash_buffer": 0.01}, False),
                                             ("all defaults", {"fills": "tradingview", "cost_basis": "solve",
                                                               "absent": "hold", "cash_buffer": 0.01}, True)):
                        data = long if delist else long.assign(_delist=0.0)
                        r = quiet(study_portfolio(kind, L, st.FEE, **{**PARITY, **kw}).backtest, data)
                        effects[name] = r.equity.iloc[-1] / final - 1
                    counts = {}
                    for buf in (0.01, 0.0):
                        r = quiet(study_portfolio(kind, L, st.FEE, cash_buffer=buf).backtest, long)
                        counts[buf] = (r.counts["shortfalls"], len(r.turnover))
                        self.assertTrue(np.all(r.bars["cash"] >= -1e-12 * r.bars["equity"]) or kind == "ls")
                    if kind != "ls":  # a cash account: the buffer can only help
                        self.assertLessEqual(counts[0.01][0], counts[0.0][0])
                    lines.append(f"{'gapped opens' if gapped else '24/7 opens'} seed {seed} {kind}{L or ''}: "
                                 + ", ".join(f"{k} {v * 100:+.3f}%" for k, v in effects.items())
                                 + f"; W0906 at buffer 1%: {counts[0.01][0]}/{counts[0.01][1]} rebalances, "
                                 f"at 0: {counts[0.0][0]}/{counts[0.0][1]}")
        print("\n" + "\n".join(lines))


# =============================================================================
# Independent checks
# =============================================================================
def lane_order_sum(values) -> float:
    """Neumaier summation, written again from its definition (not the engine's)."""
    s = c = 0.0
    for v in values:
        t = s + v
        c += ((s - t) + v) if abs(s) >= abs(v) else ((v - t) + s)
        s = t
    return s + c


def invariants(pf, df, res) -> str | None:
    """Every §8 invariant that phase 1 covers, from the outputs and fills
    alone; None if all hold. With ``absent="hold"`` the per-lane state is
    replayed across absent rows too (an absent lane never trades)."""
    b = res.bars
    t, lane = res._t, res._lane
    order = np.lexsort((lane, t))
    T = int(t.max()) + 1 if len(t) else 0
    N = len(res.instruments)
    cols = {c: b[c].to_numpy() for c in b.columns}
    hold = pf.absent == "hold"
    units, marks = [0.0] * N, [NAN] * N
    cash = Fraction(pf.capital)
    fills = res.fills
    fill_at = {}
    for f in fills.itertuples(index=False):
        fill_at.setdefault(f.time, []).append(f)
    times = res._times
    cost_total = 0.0
    last_borrow = 0.0
    eq_scale = pf.capital
    lo, cash_account = pf.long_only, pf.long_only and pf.max_gross <= 1.0
    k = 0
    for row in range(T):
        rows = []
        while k < len(order) and t[order[k]] == row:
            rows.append(order[k])
            k += 1
        for f in fill_at.get(times[row], []):
            j = res.instruments.index(f.instrument)
            units[j] += f.qty
            cash -= Fraction(f.qty) * Fraction(f.price) + Fraction(f.cost)
            cost_total += f.cost
        r0 = rows[0]
        borrow = cols["borrow"][r0]
        cash -= Fraction(borrow) - Fraction(last_borrow)
        last_borrow = borrow
        got_cash = cols["cash"][r0]
        eq = cols["equity"][r0]
        eq_scale = max(eq_scale, abs(eq))
        if hold and abs(float(cash) - got_cash) > 1e-9 * eq_scale:
            return f"row {row}: cash {got_cash} but the fills give {float(cash)}"
        for r in rows:
            j = lane[r]
            if not math.isnan(cols["mark"][r]):
                marks[j] = cols["mark"][r]
            if hold and abs(units[j] - cols["units"][r]) > 1e-12 * max(1.0, abs(units[j])):
                return f"row {row} lane {j}: units {cols['units'][r]} but the fills give {units[j]}"
            units[j] = cols["units"][r]
            if lo and units[j] < 0.0:
                return f"row {row} lane {j}: a long-only portfolio holds {units[j]}"
        exact = Fraction(got_cash) + sum((Fraction(u) * Fraction(m) for u, m in zip(units, marks) if u != 0.0),
                                         Fraction(0))
        if hold and abs(float(exact) - eq) > 1e-12 * max(abs(eq), 1e-300):
            return f"row {row}: equity {eq} but cash + units * mark = {float(exact)}"
        if hold:  # bit for bit: the same terms in lane order, compensated
            oracle = lane_order_sum([got_cash] + [u * m for u, m in zip(units, marks) if u != 0.0])
            if oracle != eq:
                return f"row {row}: equity {eq} but the lane-order sum is {oracle}"
        if cash_account and got_cash < -1e-12 * eq:
            return f"row {row}: a cash account's cash is {got_cash} (equity {eq})"
        if cols["rebalanced"][r0] == 1.0:
            tg = cols["target"][rows]
            if np.nansum(np.abs(tg)) > pf.max_gross * (1 - pf.cash_buffer) * (1 + 1e-12) + 1e-15:
                return f"row {row}: targets {tg} exceed max_gross"
            if lo and np.nanmin(np.append(tg, 0.0)) < 0.0:
                return f"row {row}: a negative target in a long-only portfolio"
    if abs(cost_total - cols["costs"][order[-1]]) > 1e-12 * max(1.0, abs(cost_total)) and hold:
        return f"fill costs sum to {cost_total}, the account's costs are {cols['costs'][order[-1]]}"
    # a delisted instrument holds nothing after its last bar (unless that bar was NaN: it can't trade)
    if "_delist" not in df.columns:
        for r in np.flatnonzero(_derived_delist(res)):
            ok = not (math.isnan(df["open"].iloc[r]) or math.isnan(df["close"].iloc[r]))
            if ok and cols["units"][r] != 0.0:
                return f"{res.instruments[lane[r]]} delisted at row {t[r]} holding {cols['units'][r]}"
    return None


def _derived_delist(res) -> np.ndarray:
    T = int(res._t.max()) + 1
    last = np.full(len(res.instruments), -1)
    np.maximum.at(last, res._lane, res._t)
    return (res._t == last[res._lane]) & (last[res._lane] < T - 1)


# =============================================================================
# Random portfolios
# =============================================================================
def random_panel(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed + 7)
    df = ohlc_panel(seed)
    df["x"] = np.round(rng.normal(0, 1, len(df)), int(rng.integers(0, 3)))
    df["flag"] = (rng.random(len(df)) < rng.choice([0.1, 0.5])).astype(float)
    return df


def random_portfolio(seed: int, **override):
    """A random portfolio; ``override`` replaces decorator parameters after the
    draws (so the rest of the portfolio stays the same)."""
    rng = np.random.default_rng(seed)
    wk = ["top", "z", "const", "rank", "ew"][seed % 5]
    rk = ["always", "flag", "weekday", "up"][int(rng.integers(4))]
    k = int(rng.integers(1, 4))
    scale = float(rng.choice([0.2, 0.7]))
    const = float(rng.choice([0.3, 0.6]))
    day = int(rng.integers(0, 7))
    long_only = bool(rng.random() < 0.6)
    kw = dict(fills=str(rng.choice(["tradingview", "close"])), long_only=long_only,
              max_gross=float(rng.choice([1.0, 1.5, 2.0])), cash_buffer=float(rng.choice([0.0, 0.01, 0.05])),
              borrow_pct=float(rng.choice([0.0, 3.0])), cost_basis=str(rng.choice(["solve", "pre_trade"])),
              absent="hold" if rng.random() < 0.8 else "last_close",
              costs=Costs(commission_pct=float(rng.choice([0.0, 0.1, 1.0])), slippage=float(rng.choice([0.0, 0.05])),
                          commission_per_unit=float(rng.choice([0.0, 0.01])),
                          commission_per_order=float(rng.choice([0.0, 0.5]))),
              capital=float(rng.choice([1_000.0, 100_000.0])))
    kw.update(override)

    @portfolio(name=f"random{seed}", **kw)
    def rand_pf(t: Time, open: Price, close: Price, x: Ratio, flag: Bool) -> Weights:
        if wk == "top":
            w = where(cs_top(close / lag(close, 3), k), 1.0, 0.0) / float(k)
        elif wk == "z":
            w = cs_zscore(x) * scale
        elif wk == "const":
            w = where(isnan(lag(close, 1)), NAN, const)
        elif wk == "rank":
            w = cs_rank(x, pct=True) - 0.5
        else:
            w = 1.0 / cs_count(close)
        reb = {"always": True, "flag": flag, "weekday": weekday(t, "UTC") == day, "up": close > lag(close, 1)}[rk]
        return Weights(w, rebalance=reb)

    return rand_pf


def run_captured(pf, df):
    """A backtest on the Python engine, and the grids its batch schedule ran
    on (the engine runs the present cells; they are laid out on the grid here)."""
    prog = pf._program(None)
    real = prog.batch_panel_long
    cap = {}

    def spy(columns, t, lane, lanes, rows, cells=None, **kw):
        out = real(columns, t, lane, lanes, rows, cells, **kw)
        grids = []
        for c in columns:
            grid = np.full((rows, lanes), np.nan)
            grid[t, lane] = c
            grids.append(grid)
        presence = np.zeros((rows, lanes), dtype=bool)
        presence[t, lane] = True
        dense = np.full((len(out), rows, lanes), np.nan)
        dense[:, t, lane] = out
        cap["grids"], cap["presence"], cap["out"] = grids, presence, dense
        return out

    with mock.patch.object(prog, "batch_panel_long", spy):
        res = quiet(pf.backtest, df, engine="python")
    return res, cap


def row_schedule_mismatch(pf, cap, stream=None) -> str | None:
    """An independent row schedule: one cross-section per update, a lane
    created when its instrument lists (lanes are ordered by first timestamp,
    so the listed lanes are a prefix). ``stream``: a live panel to feed
    (default: the Python engine's)."""
    grids, presence, out = cap["grids"], np.asarray(cap["presence"]), cap["out"]
    T, N = presence.shape
    stream = stream if stream is not None else engine_py.PyPanelStream(pf.ir)
    listed = 0
    for t in range(T):
        present = np.flatnonzero(presence[t])
        listed = max(listed, int(present.max()) + 1 if len(present) else 0)
        values = np.stack([np.asarray(g)[t, :listed] for g in grids], axis=1) if grids else np.zeros((listed, 0))
        got = stream.update(values, presence[t, :listed])
        want = out[:, t, :listed].T
        mask = presence[t, :listed]
        if not same(got[mask], want[mask]):
            j = int(np.flatnonzero(~np.all((got == want) | (np.isnan(got) & np.isnan(want)), axis=1) & mask)[0])
            bad = [pf.output_names[m] for m in range(got.shape[1]) if not same(got[j, m], want[j, m])]
            return f"row {t} lane {j}: {bad}"
    return None


CASES = [(seed, random_portfolio(seed), random_panel(seed)) for seed in range(N_RANDOM)]


HAS_RUST = weir.engine() == "rust"


class RandomPortfolios(unittest.TestCase):
    def test_invariants(self):
        for seed, pf, df in CASES:
            with self.subTest(seed=seed):
                res = quiet(pf.backtest, df, engine="python")
                self.assertIsNone(invariants(pf, df, res))

    def test_batch_equals_row_schedule(self):
        for seed, pf, df in CASES:
            with self.subTest(seed=seed):
                _, cap = run_captured(pf, df)
                self.assertIsNone(row_schedule_mismatch(pf, cap))

    def test_causality(self):
        """Outputs at or before t don't change when later rows are cut, or when
        an instrument whose rows all lie after t is added. The delisting flags
        are the full panel's (they are a fill rule fed as data, 0004 §10)."""
        for seed, pf, df in CASES:
            times = df.index.get_level_values(0)
            if times.nunique() < 3:
                continue
            res = quiet(pf.backtest, df, engine="python")
            full = df.assign(_delist=_derived_delist(res).astype(float))
            ref = quiet(pf.backtest, full, engine="python").bars
            cut_t = np.sort(times.unique())[int(np.random.default_rng(seed).integers(0, times.nunique() - 1))]
            later = full[times > cut_t]
            newcomer = later[~later.index.get_level_values(0).duplicated()].iloc[:3].copy()
            newcomer.index = pd.MultiIndex.from_arrays([newcomer.index.get_level_values(0),
                                                       ["ZZNEW"] * len(newcomer)], names=df.index.names)
            for name, data in (("cut", full[times <= cut_t]),
                               ("listing after t", pd.concat([full[times <= cut_t], newcomer]))):
                with self.subTest(seed=seed, case=name):
                    got = quiet(pf.backtest, data, engine="python").bars
                    keep = got.index.get_level_values(0) <= cut_t
                    self.assertTrue(same(got[keep].to_numpy(), ref.loc[got.index[keep]].to_numpy()))
            self.assertTrue(same(res.bars.to_numpy(), ref.to_numpy()))

    def test_long_and_wide_frames_agree(self):
        for seed, pf, df in CASES[:8]:
            if df.empty:
                continue
            with self.subTest(seed=seed):
                a = quiet(pf.backtest, df, engine="python")
                wide = {c: df[c].unstack() for c in ("open", "close", "x", "flag")}
                b = quiet(pf.backtest, **wide)
                self.assertTrue(np.allclose(a.equity.to_numpy(), b.equity.to_numpy(), rtol=0, atol=0,
                                            equal_nan=True))


# =============================================================================
# The Rust engine (phase 2): Rust == Python, and Rust's live panel == batch
# =============================================================================
@unittest.skipUnless(HAS_RUST, "Rust engine not built")
class RustEngine(unittest.TestCase):
    def test_rust_equals_python_on_random_portfolios(self):
        for seed, pf, df in CASES:
            with self.subTest(seed=seed):
                a = quiet(pf.backtest, df, engine="python")
                b = quiet(pf.backtest, df, engine="rust")
                self.assertTrue(same(a.bars.to_numpy(), b.bars.to_numpy()))
                self.assertEqual(a.counts, b.counts)

    def test_rust_equals_python_on_one_instrument(self):
        for seed, pf, df in CASES[:20]:
            names = df.index.get_level_values(1).unique()
            if not len(names):
                continue
            one = df.xs(names[0], level=1)
            with self.subTest(seed=seed):
                a = quiet(pf.backtest, one, engine="python")
                b = quiet(pf.backtest, one, engine="rust")
                self.assertTrue(same(a.bars.to_numpy(), b.bars.to_numpy()))

    def test_rust_live_panel_equals_the_batch_schedule(self):
        for seed, pf, df in CASES:
            with self.subTest(seed=seed):
                _, cap = run_captured(pf, df)
                stream = pf._program(weir.engine_rust).panel_stream()
                self.assertIsNone(row_schedule_mismatch(pf, cap, stream))

    def test_rust_equals_python_on_the_crypto_study(self):
        long = parity_panel(4, gapped_opens=True)
        for kind, L in KINDS[1:4]:
            for kw in (PARITY, {}):
                pf = study_portfolio(kind, L, 0.001, **kw)
                with self.subTest(kind=kind, L=L, parity=bool(kw)):
                    a = quiet(pf.backtest, long, engine="python")
                    b = quiet(pf.backtest, long, engine="rust")
                    self.assertTrue(same(a.bars.to_numpy(), b.bars.to_numpy()))


# =============================================================================
# The cost solve (§5.3)
# =============================================================================
def kernel(rate=0.0, adv=0.0, unit=0.0, **kw):
    params = dict(capital=1.0, fills=0.0, adv=adv, rate=rate, unit=unit, order=0.0, long_only=0.0, max_gross=3.0,
                  buffer=0.0, borrow=0.0, min_notional=0.0, basis=0.0, absent=0.0)
    params.update(kw)
    return engine_py.Portfolio(tuple(float(v) for v in params.values()))


def exact_solve(T, w, c, px, rate, adv, unit) -> Fraction:
    """The fixed point of f(x) = T - sum cost_i(w_i x - c_i), exactly: g(x) =
    x - f(x) is increasing and piecewise linear with breaks at x = c_i / w_i."""
    T = Fraction(T)
    terms = []
    for wi, ci, pi in zip(w, c, px):
        wi, ci, pi = Fraction(wi), Fraction(ci), Fraction(pi)
        up = (pi + Fraction(adv)) * Fraction(rate) / pi + Fraction(unit) / pi + Fraction(adv) / pi
        down = (pi - Fraction(adv)) * Fraction(rate) / pi + Fraction(unit) / pi + Fraction(adv) / pi
        terms.append((wi, ci, up, down))

    def g(x):
        total = Fraction(0)
        for wi, ci, up, down in terms:
            d = wi * x - ci
            total += d * up if d > 0 else -d * down
        return x - T + total

    pts = sorted({ci / wi for wi, ci, _, _ in terms if wi != 0} | {Fraction(0), 2 * T})
    lo = pts[0]
    for p in pts[1:]:
        if g(p) >= 0:
            a, b = g(lo), g(p)
            return lo + (p - lo) * (-a) / (b - a)
        lo = p
    raise AssertionError("no root")


class CostSolve(unittest.TestCase):
    def test_against_exact_fractions(self):
        rng = np.random.default_rng(1)
        worst = 0.0
        for _ in range(60):
            n = 250
            rate, adv, unit = rng.uniform(0.001, 0.01), float(rng.choice([0.0, 0.01])), float(rng.choice([0, 1e-3]))
            k = kernel(rate=rate, adv=adv, unit=unit)
            k.add_lanes(n)
            px = rng.uniform(1, 200, n)
            w = rng.dirichlet(np.ones(n)) * rng.uniform(1, 3) * rng.choice([-1, 1], n)
            w[rng.random(n) < 0.2] = 0.0
            units = rng.uniform(-1, 1, n) * 1e3 / px
            units[rng.random(n) < 0.3] = 0.0
            c = [float(u * p) for u, p in zip(units, px)]
            T = float(rng.uniform(1e4, 1e6))
            for j in range(n):
                k._px[j] = float(px[j])
            idx = [j for j in range(n) if w[j] != 0 or c[j] != 0]
            got = engine_py.solve_equity(T, list(map(float, w)), c, idx, len(idx), k._cost)
            want = exact_solve(T, [w[j] for j in idx], [c[j] for j in idx], [px[j] for j in idx], rate, adv, unit)
            err = abs(Fraction(got) - want) / Fraction(math.ulp(float(want)))
            worst = max(worst, float(err))
            self.assertLessEqual(err, 1, f"{got} vs {float(want)}")

    def test_two_cycle_takes_the_minimum(self):
        a, b = 0.5, math.nextafter(0.5, 1.0)
        T = 1.0

        def cost(_i, d):  # f(1) = a, f(a) = b, f(b) = a: a two-cycle of adjacent floats
            return T - b if d == a else T - a
        got = engine_py.solve_equity(T, [1.0], [0.0], [0], 1, cost)
        self.assertEqual(got, a)

    def test_cap_after_32_steps(self):
        # f(x) = 1 - 0.9 x contracts slowly: no fixed point in 32 steps
        xs = [1.0]
        for _ in range(engine_py.SOLVE_MAX_STEPS):
            xs.append(1.0 - abs(xs[-1]) * 0.9)
        self.assertNotEqual(xs[-1], xs[-2])
        got = engine_py.solve_equity(1.0, [1.0], [0.0], [0], 1, lambda _i, d: abs(d) * 0.9)
        self.assertEqual(got, min(xs[-1], xs[-2]))
        # the kernel's own cost function, with a 90% commission, reaches the cap too
        k = kernel(rate=0.9)
        k.add_lanes(1)
        k._px[0] = 4.0
        got = engine_py.solve_equity(1.0, [1.0], [0.0], [0], 1, k._cost)
        xs = [1.0]
        for _ in range(engine_py.SOLVE_MAX_STEPS):
            q = abs(xs[-1]) / 4.0
            xs.append(1.0 - ((q * 1.0) * 4.0) * 0.9)
        self.assertEqual(got, min(xs[-1], xs[-2]))

    def test_rebalances_reach_the_fixed_point(self):
        """At fills="close" with the solve, the equity after every rebalance is
        the exact fixed point of its costs (§5.3), to 1e-12."""
        self.assertIsNone(solve_mismatch())


def solve_mismatch() -> str | None:
    rng = np.random.default_rng(5)
    dates = pd.date_range("2024-01-01", periods=12, freq="D")
    n = 6
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.03, (12, n)), axis=0))
    w = rng.dirichlet(np.ones(n), 12) * 0.9
    idx = pd.MultiIndex.from_product([dates, [f"I{j}" for j in range(n)]])
    df = pd.DataFrame({"open": close.ravel(), "close": close.ravel(), "w": w.ravel(), "flag": 1.0}, index=idx)
    rate, adv = 0.005, 0.02
    pf = hand_portfolio(fills="close", cash_buffer=0.0, costs=Costs(commission_pct=rate * 100, slippage=adv))
    res = quiet(pf.backtest, df, engine="python")
    b = res.bars
    units = np.zeros(n)
    cash = pf.capital
    for t in range(12):
        rows = b.iloc[t * n:(t + 1) * n]
        T = Fraction(cash) + sum(Fraction(u) * Fraction(c) for u, c in zip(units, close[t]))
        c = [float(u * p) for u, p in zip(units, close[t])]
        want = exact_solve(T, rows["target"].to_numpy(), c, close[t], rate, adv, 0.0)
        got = rows["equity"].iloc[0]
        if abs(got - float(want)) > 1e-12 * got:
            return f"row {t}: equity after the rebalance {got}, the fixed point {float(want)}"
        units, cash = rows["units"].to_numpy(), rows["cash"].iloc[0]
    return None


# =============================================================================
# Single-lane and hand cases
# =============================================================================
def hand_portfolio(**kw):
    kw.setdefault("capital", 1000.0)

    @portfolio(**kw)
    def hand(open: Price, close: Price, w: Ratio, flag: Bool) -> Weights:
        return Weights(w, rebalance=flag)

    return hand


def hand_panel(rows) -> pd.DataFrame:
    """rows: (day, instrument, open, close, w, flag)."""
    d0 = pd.Timestamp("2024-01-01", tz="UTC")
    idx = pd.MultiIndex.from_tuples([(d0 + r[0] * DAY, r[1]) for r in rows], names=["t", "inst"])
    return pd.DataFrame([r[2:] for r in rows], index=idx, columns=["open", "close", "w", "flag"])


def lane(res, name, col):
    return res[name][col].to_numpy()


class SingleLane(unittest.TestCase):
    def frame(self, T=40, seed=0):
        rng = np.random.default_rng(seed)
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, T)))
        o = np.concatenate([[c[0]], c[:-1]])  # each open is the previous close
        idx = pd.date_range("2024-01-01", periods=T, freq="D")
        return pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c,
                             "first": np.r_[1.0, np.zeros(T - 1)]}, index=idx)

    def test_weight_one_equals_the_broker(self):
        """Weight 1, no buffer, entered once: the #14 broker with
        percent_of_equity(100) and the same slippage, to 1e-12 (the accounting
        differs, §5.1). With opens at the previous close both size the same
        quantity: the broker at the fill's open, the portfolio at the close."""
        df = self.frame()
        costs = Costs(slippage=0.05, half_spread=0.02)

        @strategy(size=percent_of_equity(100), costs=costs, capital=1000.0)
        def hold(open: Price, high: Price, low: Price, close: Price, first: Bool) -> Orders:
            return Orders(entry=where(first, 1.0, 0.0))

        @portfolio(capital=1000.0, costs=costs, cash_buffer=0.0)
        def one(open: Price, close: Price, first: Bool) -> Weights:
            return Weights(1.0, rebalance=first)

        a = quiet(hold.backtest, df, engine="python").equity.to_numpy()
        b = quiet(one.backtest, df)
        np.testing.assert_allclose(b.equity.to_numpy(), a, rtol=1e-12, atol=0)
        self.assertEqual(len(b.fills), 1)

    def test_weight_zero_never_trades(self):
        df = self.frame()

        @portfolio(capital=1000.0, costs=Costs(commission_pct=0.1))
        def flat(open: Price, close: Price) -> Weights:
            return Weights(0.0)

        res = quiet(flat.backtest, df)
        self.assertEqual(len(res.fills), 0)
        self.assertTrue(np.all(res.equity.to_numpy() == 1000.0))

    def test_rebalance_once_is_buy_and_hold(self):
        df = self.frame(seed=3)

        @portfolio(capital=1000.0, cash_buffer=0.0)
        def once(open: Price, close: Price) -> Weights:
            return Weights(0.6, rebalance=isnan(lag(close, 1)))

        res = quiet(once.backtest, df)
        c, o = df["close"].to_numpy(), df["open"].to_numpy()
        u = 0.6 * 1000.0 / c[0]
        cash = 1000.0 - u * o[1]
        want = np.r_[1000.0, cash + u * c[1:]]
        np.testing.assert_allclose(res.equity.to_numpy(), want, rtol=1e-13)
        np.testing.assert_allclose(res.bars["units"].to_numpy()[1:], u, rtol=0)

    def test_one_lane_panel_equals_the_frame(self):
        df = self.frame(seed=4)
        pf = hand_portfolio(costs=Costs(commission_pct=0.2, slippage=0.01))
        data = df.assign(w=0.5 + 0.4 * np.sin(np.arange(len(df))), flag=(np.arange(len(df)) % 3 == 0) * 1.0)
        a = quiet(pf.backtest, data[["open", "close", "w", "flag"]])
        long = data[["open", "close", "w", "flag"]].copy()
        long.index = pd.MultiIndex.from_arrays([long.index, ["A"] * len(long)])
        b = quiet(pf.backtest, long)
        self.assertTrue(same(a.bars.to_numpy(), b.bars.to_numpy()))


class HandCases(unittest.TestCase):
    def shortfall_case(self, buffer, gap):
        """A and B at half each, decided on day 0; A opens `gap` higher on day 1."""
        df = hand_panel([(0, "A", 10.0, 10.0, 0.5, 1.0), (0, "B", 20.0, 20.0, 0.5, 1.0),
                         (1, "A", 10.0 * (1 + gap), 10.0, 0.5, 0.0), (1, "B", 20.0, 20.0, 0.5, 0.0)])
        return caught_codes(hand_portfolio(cash_buffer=buffer).backtest, df)

    def test_cash_shortfall_after_an_opening_gap(self):
        res, codes = self.shortfall_case(0.0, 0.04)
        need = 50.0 * 10.4 + 25.0 * 20.0
        k = 1000.0 / need
        self.assertEqual(list(res.fills["qty"]), [50.0 * k, 25.0 * k])
        self.assertEqual(res.counts["shortfalls"], 1)
        self.assertIn("W0906", codes)
        self.assertGreaterEqual(res.cash.iloc[-1], -1e-12 * 1000)

    def test_gap_larger_than_the_buffer(self):
        res, codes = self.shortfall_case(0.01, 0.04)
        self.assertEqual(res.counts["shortfalls"], 1)
        self.assertIn("W0906", codes)
        need = 49.5 * 10.4 + 24.75 * 20.0
        np.testing.assert_allclose(res.fills["qty"], [49.5 * 1000 / need, 24.75 * 1000 / need], rtol=1e-15)

    def test_gap_smaller_than_the_buffer_needs_no_scaling(self):
        res, codes = self.shortfall_case(0.01, 0.005)
        self.assertEqual(res.counts["shortfalls"], 0)
        self.assertNotIn("W0906", codes)
        self.assertEqual(list(res.fills["qty"]), [49.5, 24.75])
        self.assertAlmostEqual(res.cash.iloc[-1], 1000 - 49.5 * 10.05 - 24.75 * 20, places=9)

    def test_sells_fill_before_buys(self):
        """Fully invested in A, then all into B: the sale pays for the purchase."""
        df = hand_panel([(0, "A", 10.0, 10.0, 1.0, 1.0), (0, "B", 20.0, 20.0, 0.0, 1.0),
                         (1, "A", 10.0, 11.0, 0.0, 1.0), (1, "B", 20.0, 20.0, 1.0, 1.0),
                         (2, "A", 11.0, 11.0, 0.0, 0.0), (2, "B", 20.0, 20.0, 1.0, 0.0)])
        res, codes = caught_codes(hand_portfolio(cash_buffer=0.0).backtest, df)
        self.assertEqual(res.counts["shortfalls"], 0)
        self.assertNotIn("W0906", codes)
        self.assertEqual(list(res.fills["instrument"]), ["A", "A", "B"])
        self.assertAlmostEqual(lane(res, "B", "units")[-1], 1100.0 / 20.0, places=12)
        self.assertEqual(lane(res, "A", "units")[-1], 0.0)

    def test_weights_above_max_gross_are_scaled(self):
        df = hand_panel([(0, "A", 10.0, 10.0, 0.8, 1.0), (0, "B", 20.0, 20.0, 0.5, 1.0),
                         (1, "A", 10.0, 10.0, 0.8, 0.0), (1, "B", 20.0, 20.0, 0.5, 0.0)])
        res, codes = caught_codes(hand_portfolio().backtest, df)
        self.assertIn("W0904", codes)
        self.assertEqual(res.counts["scaled"], 1)
        tg = res.bars["target"].to_numpy()[:2]
        np.testing.assert_allclose(tg, [0.8 * (1 / 1.3) * 0.99, 0.5 * (1 / 1.3) * 0.99], rtol=1e-15)
        self.assertIn("2024-01-01", str([str(w) for w in [res._first_rows["scaled"]]]))

    def test_negative_weight_in_a_long_only_portfolio(self):
        df = hand_panel([(0, "A", 10.0, 10.0, -0.3, 1.0), (0, "B", 20.0, 20.0, 0.5, 1.0),
                         (1, "A", 10.0, 10.0, 0.0, 0.0), (1, "B", 20.0, 20.0, 0.0, 0.0)])
        res, codes = caught_codes(hand_portfolio().backtest, df)
        self.assertIn("W0905", codes)
        self.assertEqual(res.bars["target"].iloc[0], 0.0)
        self.assertEqual(list(res.fills["instrument"]), ["B"])
        # with shorts allowed, the same weights short A
        res = quiet(hand_portfolio(long_only=False).backtest, df)
        self.assertLess(lane(res, "A", "units")[-1], 0.0)

    def test_lane_absent_at_the_decision(self):
        """C is held but has no bar at the second decision: it keeps its units,
        and A and B are sized on the equity without C's value."""
        df = hand_panel([(0, "A", 10.0, 10.0, 0.3, 1.0), (0, "B", 10.0, 10.0, 0.3, 1.0),
                         (0, "C", 10.0, 10.0, 0.3, 1.0),
                         (1, "A", 10.0, 10.0, 0.5, 0.0), (1, "B", 10.0, 10.0, 0.5, 0.0),
                         (1, "C", 10.0, 12.0, 0.3, 0.0),
                         (2, "A", 10.0, 11.0, 0.5, 1.0), (2, "B", 10.0, 9.0, 0.5, 1.0),
                         (3, "A", 11.0, 11.0, 0.0, 0.0), (3, "B", 9.0, 9.0, 0.0, 0.0),
                         (3, "C", 12.0, 12.0, 0.0, 0.0)])
        res = quiet(hand_portfolio(cash_buffer=0.0).backtest, df)
        uC = 30.0
        self.assertEqual(lane(res, "C", "units")[-1], uC)
        eq2 = res.equity.iloc[2]
        T = eq2 - uC * 12.0
        self.assertAlmostEqual(lane(res, "A", "units")[-1], 0.5 * T / 11.0, places=12)
        self.assertAlmostEqual(lane(res, "B", "units")[-1], 0.5 * T / 9.0, places=12)
        self.assertTrue(np.isnan(lane(res, "C", "target")[1]))

    def test_lane_absent_at_the_fill(self):
        df = hand_panel([(0, "A", 10.0, 10.0, 0.5, 1.0), (0, "B", 10.0, 10.0, 0.5, 1.0),
                         (1, "A", 10.0, 10.0, 0.5, 0.0),
                         (2, "A", 10.0, 10.0, 0.5, 0.0), (2, "B", 10.0, 10.0, 0.5, 0.0)])
        res = quiet(hand_portfolio().backtest, df)
        self.assertEqual(list(res.fills["instrument"]), ["A"])
        self.assertEqual(list(lane(res, "B", "missed")), [0.0, 1.0])
        self.assertEqual(lane(res, "B", "units")[-1], 0.0)
        self.assertIsNone(absent_fill_mismatch())

    def test_delisting_with_an_order_pending(self):
        """B's last bar is day 1, when its order from day 0 fills at the open:
        it fills, then closes at the close (a round trip)."""
        df = hand_panel([(0, "A", 10.0, 10.0, 0.5, 1.0), (0, "B", 20.0, 20.0, 0.5, 1.0),
                         (1, "A", 10.0, 10.0, 0.5, 0.0), (1, "B", 20.0, 18.0, 0.5, 0.0),
                         (2, "A", 10.0, 10.0, 0.5, 0.0)])
        res = quiet(hand_portfolio(costs=Costs(commission_pct=0.1)).backtest, df)
        f = res.fills
        self.assertEqual(list(zip(f["instrument"], f["reason"])),
                         [("A", "rebalance"), ("B", "rebalance"), ("B", "delist")])
        self.assertEqual(f["qty"].iloc[2], -f["qty"].iloc[1])
        self.assertEqual(f["price"].iloc[2], 18.0)
        self.assertEqual(lane(res, "B", "units")[-1], 0.0)
        self.assertEqual(len(res.trades), 1)
        self.assertAlmostEqual(res.trades["pnl"].iloc[0], f["qty"].iloc[1] * -2.0 - f["cost"].iloc[1:].sum())

    def test_liquidation_of_a_busted_long_short_book(self):
        df = hand_panel([(0, "A", 10.0, 10.0, 1.0, 1.0), (0, "B", 10.0, 10.0, -1.0, 1.0),
                         (1, "A", 10.0, 10.0, 1.0, 0.0), (1, "B", 10.0, 10.0, -1.0, 0.0),
                         (2, "A", 10.0, 9.0, 1.0, 1.0), (2, "B", 10.0, 22.0, -1.0, 1.0),
                         (3, "A", 9.0, 9.0, 1.0, 1.0), (3, "B", 22.0, 22.0, -1.0, 1.0),
                         (4, "A", 9.0, 9.0, 1.0, 1.0), (4, "B", 22.0, 22.0, -1.0, 1.0)])
        res = quiet(hand_portfolio(long_only=False, max_gross=2.0, cash_buffer=0.0).backtest, df)
        self.assertLessEqual(res.equity.iloc[2], 0.0)
        self.assertEqual(list(res.bars["stopped"].to_numpy()[::2]), [0.0, 0.0, 1.0, 1.0, 1.0])
        f = res.fills
        self.assertEqual(list(f["reason"]), ["rebalance", "rebalance", "liquidation", "liquidation"])
        self.assertEqual(list(f["time"].iloc[2:].dt.day), [4, 4])
        self.assertTrue(np.all(res.bars["units"].to_numpy()[-2:] == 0.0))

    def test_rebalance_flag_in_any_present_lane(self):
        self.assertIsNone(any_lane_mismatch())


def absent_fill_mismatch() -> str | None:
    """B misses its fill (no bar); its units and the cash must not move."""
    df = hand_panel([(0, "A", 10.0, 10.0, 0.5, 1.0), (0, "B", 10.0, 10.0, 0.5, 1.0),
                     (1, "A", 10.0, 10.0, 0.5, 0.0),
                     (2, "A", 10.0, 10.0, 0.5, 0.0), (2, "B", 10.0, 10.0, 0.5, 0.0)])
    res = quiet(hand_portfolio().backtest, df, engine="python")
    if lane(res, "B", "units")[-1] != 0.0 or lane(res, "B", "missed")[-1] != 1.0:
        return f"B holds {lane(res, 'B', 'units')[-1]} after missing its fill"
    return invariants(hand_portfolio(), df, res)


def any_lane_mismatch() -> str | None:
    """The rebalance flag is true in B only (lane 1); on day 1 lane 0 (A) has no bar."""
    df = hand_panel([(0, "A", 10.0, 10.0, 0.5, 0.0), (0, "B", 20.0, 20.0, 0.5, 1.0),
                     (1, "B", 20.0, 20.0, 0.25, 1.0),
                     (2, "A", 10.0, 10.0, 0.5, 0.0), (2, "B", 20.0, 20.0, 0.5, 0.0)])
    res = quiet(hand_portfolio().backtest, df, engine="python")
    if list(res.turnover.index.day) != [1, 2] or lane(res, "B", "units")[-1] == 0.0:
        return f"rebalanced on days {list(res.turnover.index.day)}"
    return None


def buy_and_hold_mismatch() -> str | None:
    t = SingleLane()
    df = t.frame(seed=3)

    @portfolio(capital=1000.0, cash_buffer=0.0)
    def once(open: Price, close: Price) -> Weights:
        return Weights(0.6, rebalance=isnan(lag(close, 1)))

    res = quiet(once.backtest, df, engine="python")
    u = res.bars["units"].to_numpy()[1:]
    return None if np.all(u == u[0]) else f"units drift back to target: {u[:4]}"


# =============================================================================
# The API
# =============================================================================
class Api(unittest.TestCase):
    def test_fills_close_warns_every_time(self):
        df = hand_panel([(0, "A", 10.0, 10.0, 0.5, 1.0), (1, "A", 10.0, 10.0, 0.5, 0.0)])
        pf = hand_portfolio(fills="close")
        for _ in range(2):
            _, codes = caught_codes(pf.backtest, df)
            self.assertIn("W0907", codes)
        _, codes = caught_codes(hand_portfolio().backtest, df)
        self.assertNotIn("W0907", codes)
        for code in ("W0904", "W0905", "W0906", "W0907"):
            self.assertNotIn("no explanation", weir.explain_error(code))

    def test_engines(self):
        df = hand_panel([(0, "A", 10.0, 10.0, 0.5, 1.0), (1, "A", 10.0, 10.0, 0.5, 0.0)])
        pf = hand_portfolio()
        a = quiet(pf.backtest, df, engine="auto")
        b = quiet(pf.backtest, df, engine="python")
        self.assertTrue(same(a.bars.to_numpy(), b.bars.to_numpy()))
        if HAS_RUST:  # phase 2: "auto" runs portfolios on the Rust engine
            self.assertIn("weir.engine_rust", pf._programs)
            c = quiet(pf.backtest, df, engine="rust")
            self.assertTrue(same(c.bars.to_numpy(), b.bars.to_numpy()))
        self.assertEqual(type(pf.live(universe=["A"])).__name__, "LivePortfolio")  # phase 4 (test_portfolio_live.py)
        text = pf.saved_ir()  # IR 9 (phase 2), and IR 27 with `absent="hold"` (LUC-176)
        self.assertTrue(text.startswith("weir-ir 27\n"))
        self.assertTrue(pf.ir.to_text().startswith("weir-ir 27\n"))
        other = hand_portfolio(absent="last_close")
        self.assertTrue(other.saved_ir().startswith("weir-ir 9\n"))
        self.assertTrue(other.ir.to_text().startswith("weir-ir 9\n"))

    def test_compile_errors(self):
        def needs(fn, code, **kw):
            with self.assertRaises(WeirError) as e:
                portfolio(**kw)(fn)
            self.assertIn(code, e.exception.codes)

        def no_open(close: Price) -> Weights:
            return Weights(1.0)

        def price_weight(open: Price, close: Price) -> Weights:
            return Weights(close)

        def not_weights(open: Price, close: Price) -> Weights:
            return close / open

        def bad_rebalance(open: Price, close: Price, w: Ratio) -> Weights:
            return Weights(w, rebalance=w)

        def lots(open: Price, close: Price, lot: Ratio) -> Weights:
            return Weights(1.0, lot=lot)  # a lot is a Volume

        def bad_lot(open: Price, close: Price) -> Weights:
            return Weights(1.0, lot=-0.5)

        def mixed_ticks(open: Price(tick=0.01), close: Price) -> Weights:
            return Weights(1.0)

        def lookahead(open: Price, close: Price) -> Weights:
            return Weights(where(weir.lead(close, 1) > close, 1.0, 0.0))

        needs(no_open, "W0405")
        needs(price_weight, "W0403")
        needs(not_weights, "W0405")
        needs(bad_rebalance, "W0403")
        needs(lots, "W0403")
        needs(bad_lot, "W0405")
        needs(mixed_ticks, "W0405")
        needs(price_weight, "W0405", costs=weir.Costs(slippage_ticks=1))  # ticks need ticked prices
        needs(lookahead, "W0101")
        for kw in (dict(fills="vwap"), dict(cost_basis="x"), dict(absent="ffill"), dict(max_gross=0),
                   dict(cash_buffer=1.0), dict(borrow_pct=-1), dict(capital=0), dict(long_only=1),
                   dict(min_notional=-1.0), dict(min_notional=math.inf)):
            with self.assertRaises(ValueError):
                portfolio(**kw)(price_weight)

    def test_borrow_accrues_on_shorts(self):
        df = hand_panel([(d, i, 10.0, 10.0, w, 1.0 if d == 0 else 0.0)
                         for d in range(6) for i, w in (("A", 0.5), ("B", -0.5))])
        a = quiet(hand_portfolio(long_only=False, max_gross=2.0, cash_buffer=0.0).backtest, df)
        b = quiet(hand_portfolio(long_only=False, max_gross=2.0, cash_buffer=0.0, borrow_pct=10.0).backtest, df)
        self.assertEqual(a.bars["borrow"].iloc[-1], 0.0)
        short = 500.0  # B's short notional from day 1 on
        # charged at each close on what is held there, for the time since the previous row: days 1 to 5
        want = 0.10 * short * 5 / 365.25
        self.assertAlmostEqual(b.bars["borrow"].iloc[-1], want, places=9)
        self.assertAlmostEqual(a.equity.iloc[-1] - b.equity.iloc[-1], want, places=9)

    def test_results(self):
        df = hand_panel([(0, "A", 10.0, 10.0, 0.5, 1.0), (0, "B", 20.0, 20.0, 0.5, 1.0),
                         (1, "A", 10.0, 11.0, 0.0, 1.0), (1, "B", 20.0, 21.0, 1.0, 1.0),
                         (2, "A", 11.0, 12.0, 0.0, 0.0), (2, "B", 21.0, 22.0, 1.0, 0.0)])
        res = quiet(hand_portfolio(costs=Costs(commission_pct=0.1)).backtest, df)
        self.assertEqual(list(res.instruments), ["A", "B"])
        self.assertEqual(len(res.equity), 3)
        self.assertEqual(res.weights.index.nlevels, 2)
        self.assertEqual(len(res.turnover), 2)
        self.assertEqual(len(res.trades), 1)           # A: bought on day 1, sold on day 2
        self.assertIn("B", res.open_trades)
        s = res.stats(periods=365, freq="D")
        self.assertEqual(s["trades"], 1)
        self.assertIn("instruments", repr(res))
        # episode P&L: cash in minus cash out, costs included
        fa = res.fills[res.fills["instrument"] == "A"]
        self.assertAlmostEqual(res.trades["pnl"].iloc[0], float(-(fa["qty"] * fa["price"]).sum() - fa["cost"].sum()))


# =============================================================================
# Planted bugs (design 0015, §8), each caught and then reverted
# =============================================================================
ORDER_SENSITIVE = [2.0 ** 106, 2.0 ** 53, 2.0 ** -55, 2.0 ** -60, 0.5, 1.0]


def account_order_mismatch() -> str | None:
    """The account over holdings whose compensated sum depends on the order
    of the terms, against a lane-order oracle."""
    k = kernel()
    n = len(ORDER_SENSITIVE)
    k.add_lanes(n)
    k.cash = 0.0
    for j, v in enumerate(ORDER_SENSITIVE):
        k.units[j], k.mark[j] = v, 1.0
    out = [[NAN] * len(engine_py.PORTFOLIO_OUTPUTS) for _ in range(n)]
    ones, zeros = [1.0] * n, [0.0] * n
    k.row([True] * n, ones, ones, zeros, zeros, zeros, zeros, [NAN] * n, out)
    got = out[0][len(engine_py.PORTFOLIO_LANE_OUTPUTS)]
    want = lane_order_sum([0.0] + ORDER_SENSITIVE)
    return None if got == want else f"{got} != {want}"


def _value_order_account(self):
    acc = engine_py._Neumaier()
    acc.add(self.cash)
    for v in sorted(self.units[j] * self.mark[j] for j in range(self.n) if self.units[j] != 0.0):
        acc.add(v)
    return acc.value()


def _buys_first(self, q, comm, reason, out, lot):
    self._fill_buys(q, comm, reason, out, lot)
    self._fill_sells(q, comm, reason, out)


def _pre_trade_solve(T, w, c, idx, k, cost):
    acc = engine_py._Neumaier()
    for m in range(k):
        acc.add(cost(idx[m], w[idx[m]] * T - c[idx[m]]))
    return T - acc.value()


def _stale_price(self, j, present, o, c):
    if present[j] and not math.isnan(o[j]) and not math.isnan(c[j]):
        return c[j] if self.at_close else o[j]
    return self.mark[j]  # an absent lane trades at its stale mark, whatever `absent` says


def _lane_zero(self, present, reb):
    return not math.isnan(reb[0]) and reb[0] != 0.0


def _every_bar(self, present, reb):
    return any(present)


_real_add_lanes = engine_py.Portfolio.add_lanes


def _stale_new_lane(self, n):
    first = self.n
    _real_add_lanes(self, n)
    for j in range(max(first, 1), n):
        if self.n:  # a copy of lane 0's holdings
            self.units[j], self.mark[j] = self.units[0], self.mark[0]


def random_mismatch(check, cases=None) -> str | None:
    for seed, pf, df in (cases or CASES):
        m = check(pf, df)
        if m:
            return f"seed {seed}: {m}"
    return None


class EmptyTables(unittest.TestCase):
    def test_the_types_of_a_table_with_rows(self):
        """A portfolio that never trades has the columns of one that does, type for type: times are times."""
        @portfolio(capital=1000.0)
        def pf(open: Price, close: Price, w: Ratio) -> Weights:
            return Weights(w)
        for names in (["A", "B"], [1, 2], None):
            for tz in (None, "UTC", "America/New_York"):
                days = pd.date_range("2024-01-01", periods=6, tz=tz)
                index = days if names is None else pd.MultiIndex.from_product([days, names])
                df = pd.DataFrame({"open": 10.0, "close": 10.0, "w": 0.0}, index=index)
                some = df.assign(w=np.where(np.arange(len(df)) < len(df) // 2, 0.4, 0.0))
                none, some = (pf.backtest(x, engine="python") for x in (df, some))
                for table in ("fills", "trades"):
                    a, b = getattr(none, table), getattr(some, table)
                    self.assertEqual((len(a), len(b) > 0), (0, True))
                    pd.testing.assert_series_equal(a.dtypes, b.dtypes)


class PlantedBugs(unittest.TestCase):
    """Each bug of §8 that phase 1 covers (lots are phase 3's) is planted in
    the Python engine, caught, and reverted."""

    def assert_caught(self, patch, check):
        self.assertIsNone(check(), "fails before planting")
        with patch:
            caught = check()
        self.assertIsNotNone(caught, "the planted bug went unnoticed")
        self.assertIsNone(check(), "still failing after reverting")

    def test_account_summed_in_value_order(self):
        self.assert_caught(mock.patch.object(engine_py.Portfolio, "_account", _value_order_account),
                           account_order_mismatch)

    def test_buys_filled_before_sells(self):
        def check():
            df = hand_panel([(0, "A", 10.0, 10.0, 1.0, 1.0), (0, "B", 20.0, 20.0, 0.0, 1.0),
                             (1, "A", 10.0, 11.0, 0.0, 1.0), (1, "B", 20.0, 20.0, 1.0, 1.0),
                             (2, "A", 11.0, 11.0, 0.0, 0.0), (2, "B", 20.0, 20.0, 1.0, 0.0)])
            res = quiet(hand_portfolio(cash_buffer=0.0).backtest, df, engine="python")
            return f"{res.counts['shortfalls']} shortfalls" if res.counts["shortfalls"] else None
        self.assert_caught(mock.patch.object(engine_py.Portfolio, "_fill_orders", _buys_first), check)

    def test_fees_on_the_pre_trade_equity_in_solve_mode(self):
        self.assert_caught(mock.patch.object(engine_py, "solve_equity", _pre_trade_solve), solve_mismatch)

    def test_two_cycle_resolved_to_the_max(self):
        def check():
            a, b = 0.5, math.nextafter(0.5, 1.0)
            got = engine_py.solve_equity(1.0, [1.0], [0.0], [0], 1, lambda _i, d: 1.0 - b if d == a else 1.0 - a)
            return None if got == a else f"took {got}"
        self.assert_caught(mock.patch.object(engine_py, "two_cycle", lambda a, b: max(a, b)), check)

    def test_absent_lane_traded_at_its_stale_mark(self):
        self.assert_caught(mock.patch.object(engine_py.Portfolio, "_price", _stale_price), absent_fill_mismatch)

    def test_delisting_position_left_open(self):
        def check():
            return random_mismatch(lambda pf, df: invariants(pf, df, quiet(pf.backtest, df, engine="python")))
        self.assert_caught(mock.patch.object(pf_mod, "delist_flags", lambda g: np.zeros(len(g.t))), check)

    def test_rebalance_flag_read_from_lane_zero(self):
        self.assert_caught(mock.patch.object(engine_py.Portfolio, "_rebalancing", _lane_zero), any_lane_mismatch)

    def test_new_lane_with_non_fresh_state(self):
        def check():
            return random_mismatch(lambda pf, df: row_schedule_mismatch(pf, run_captured(pf, df)[1]))
        self.assert_caught(mock.patch.object(engine_py.Portfolio, "add_lanes", _stale_new_lane), check)

    def test_drifted_weights_reset_to_target(self):
        self.assert_caught(mock.patch.object(engine_py.Portfolio, "_rebalancing", _every_bar),
                           buy_and_hold_mismatch)


if __name__ == "__main__":
    unittest.main()
