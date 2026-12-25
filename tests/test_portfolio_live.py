"""Live portfolios (design 0015, phase 4: D13 and §6).

``@portfolio(...).live(universe=[...])`` runs a portfolio one closed
cross-section at a time. Each step returns the intents (the orders to send for
the next open), the fills the backtest expects for the previous step's
intents, and the delisting closes. Checked here, on both engines:

* **backtest(live.log) == live**, bit for bit, every output and the intents,
  expected fills, delisting closes and missed intents, read independently
  from the backtest's bars, with the Assembler under random arrivals and
  late ticks (a late instrument is absent: no target at a decision, its order
  dropped at a fill); without late ticks, live also equals the backtest of
  the full panel.
* **Rust == Python**: the two engines' live panels give the same steps and
  the same snapshot bytes.
* **Snapshots**: a live portfolio saved at a random step and restored (on the
  same engine, Python -> Rust and Rust -> Python) continues bit for bit, the
  fills of the intents sent before the restart included, and ends in the
  same state; a snapshot of another portfolio is refused.
* **Replay**: a naive matcher written from §4.1 alone takes each step's
  intents and the next cross-section's opens and reproduces the expected
  fills exactly, cash shortfalls included.
* **Refusals**: ``fills="close"`` and ``absent="last_close"``.
* **Hand cases**: a bust account's liquidation intents (an absent holding
  included), a delisting close, a late tick at a decision and at a fill.
* **Planted bugs**, each caught and then reverted: intents computed from the
  post-fill positions, and the portfolio node missing from the snapshot.
"""

import math
import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from lost_ids import restarted  # noqa: E402
from test_live_panel import FakeClock, arrivals  # noqa: E402
from test_guarantees import same  # noqa: E402
from test_portfolio import hand_panel, hand_portfolio, random_panel, random_portfolio  # noqa: E402
from weir import Bool, Price, Ratio, Weights, WeirWarning, engine_py  # noqa: E402
from weir.engine_py import FILL_REASONS, PORTFOLIO_ACCOUNT_OUTPUTS, PORTFOLIO_LANE_OUTPUTS  # noqa: E402
from weir.live import Intent, LivePortfolio  # noqa: E402
from weir.run import order_id  # noqa: E402
from weir.run.program import fingerprint  # noqa: E402
from weir.snapshot import WrongProgramError  # noqa: E402

NAN = float("nan")
HAS_RUST = weir.engine() == "rust"
ENGINES = ["python", "rust"] if HAS_RUST else ["python"]
N_SEEDS = int(os.environ.get("WEIR_LIVE_PORTFOLIOS", "24"))
LIVE = dict(fills="tradingview", absent="hold")


def quiet(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", WeirWarning)
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        return fn(*args, **kwargs)


def bits(x) -> int:
    return int(np.float64(x).view(np.uint64))


# --- cases ---------------------------------------------------------------------------
def live_cases(seeds):
    """Random live-eligible portfolios (fills at the next open, absent lanes held)
    on random OHLC panels: (seed, portfolio, panel)."""
    return [(seed, random_portfolio(seed, **LIVE), random_panel(seed)) for seed in seeds]


def sections(df) -> list:
    """The panel's cross-sections in time order: (t, {instrument: row}), with
    ``_delist`` true on an instrument's last row before the panel ends (the
    flag a backtest derives, which live gets from the caller)."""
    insts = df.index.get_level_values(1)
    times = df.index.get_level_values(0)
    last = pd.Series(times, index=insts).groupby(level=0).max()
    end = times.max()
    out, cols = {}, list(df.columns)
    vals = df.to_numpy(dtype=float)
    for r, (t, inst) in enumerate(zip(times, insts)):
        row = dict(zip(cols, vals[r]))
        row["_delist"] = 1.0 if (t == last[inst] and t < end) else 0.0
        out.setdefault(t, {})[inst] = row
    return sorted(out.items(), key=lambda kv: kv[0])


def first_universe(secs) -> list:
    return list(secs[0][1]) if secs else []


def feed(live, secs) -> list:
    """Every cross-section through ``live.update``, listing new instruments first."""
    steps = []
    for t, rows in secs:
        for inst in rows:
            if inst not in live.universe and inst not in live.instruments:
                live.add(inst)
        steps.append(live.update(t, rows))
    return steps


def assemble(pf, df, seed, engine, *, jitter, late_p, deadline, poll_every=0.25):
    """The panel tick by tick through an Assembler on a fake clock: (steps, live, assembler)."""
    secs = sections(df)
    clock = FakeClock()
    live = pf.live(universe=first_universe(secs), engine=engine)
    asm = live.assembler(expect="universe", deadline=deadline, clock=clock)
    steps, next_poll = [], poll_every

    def take(closed):
        steps.extend(c.values for c in closed)

    for at, t, inst, row in arrivals(secs, seed, jitter, late_p):
        while next_poll <= at:
            clock.now = next_poll
            take(asm.poll())
            next_poll += poll_every
        clock.now = at
        if row is None:
            live.add(inst)
        else:
            take(asm.push(inst, t, row))
    take(asm.flush())
    return steps, live, asm


ON_TIME = dict(jitter=0.3, late_p=0.0, deadline="500ms")
LATE = dict(jitter=0.6, late_p=0.08, deadline="800ms")


# --- the independent reading of a backtest's bars -----------------------------------------
def expected_steps(res) -> list:
    """What each step must return, read from a backtest's bars alone: per
    timestamp, (t, values, account, intents, fills, delists, missed)."""
    b = res.bars
    names = list(b.columns)
    nl = len(PORTFOLIO_LANE_OUTPUTS)
    arr = b.to_numpy(dtype=float)
    idx = list(b.index)
    by_t: dict = {}
    for r, (t, inst) in enumerate(idx):
        by_t.setdefault(t, []).append((inst, arr[r]))
    lane_of = {inst: j for j, inst in enumerate(res.instruments)}
    held: dict = {}
    sent: dict = {}
    out = []
    for t in sorted(by_t):
        cells = sorted(by_t[t], key=lambda c: lane_of[c[0]])
        values = {inst: dict(zip(names[:nl], v[:nl])) for inst, v in cells}
        account = dict(zip(names[nl:], cells[-1][1][nl:]))
        fills = {inst: (v["fill_qty"], v["fill_price"], v["fill_cost"], FILL_REASONS[v["fill_reason"]])
                 for inst, v in values.items() if not math.isnan(v["fill_qty"])}
        delists = {inst: (v["delist_qty"], v["delist_price"], v["delist_cost"], "delist")
                   for inst, v in values.items() if not math.isnan(v["delist_qty"])}
        for inst, v in values.items():
            held[inst] = v["units"]
        if account["stopped"] == 1.0:  # D6: every holding closes at the next open
            intents = {inst: (-u, 0.0, "liquidation") for inst, u in sorted(held.items(), key=lambda h: lane_of[h[0]])
                       if u != 0.0}
        else:
            intents = {inst: (v["order"], v["target"], "rebalance") for inst, v in values.items() if v["order"] != 0.0}
        missed = [inst for inst in sent if inst not in fills]
        sent = intents
        out.append((t, values, account, intents, fills, delists, missed))
    return out


def step_mismatch(steps, res) -> str | None:
    """The live steps against ``expected_steps(res)``, bit for bit."""
    want = expected_steps(res)
    if len(steps) != len(want):
        return f"{len(steps)} steps, but the backtest has {len(want)} timestamps"
    for s, (t, values, account, intents, fills, delists, missed) in zip(steps, want):
        if pd.Timestamp(s.t) != pd.Timestamp(t):
            return f"step at {s.t}, backtest at {t}"
        if list(s.values) != list(values):
            return f"{t}: instruments {list(s.values)} != {list(values)}"
        for inst, v in values.items():
            for k, x in v.items():
                if not same(s.values[inst][k], x):
                    return f"{t} {inst}: {k} {s.values[inst][k]!r} != {x!r}"
        for k in PORTFOLIO_ACCOUNT_OUTPUTS:
            if not same(s.account[k], account[k]):
                return f"{t}: account {k} {s.account[k]!r} != {account[k]!r}"
        got = {inst: (i.qty, i.weight, i.reason) for inst, i in s.intents.items()}
        if list(got) != list(intents) or any(not all(same(a, b) if isinstance(a, float) else a == b
                                                     for a, b in zip(got[i], intents[i])) for i in intents):
            return f"{t}: intents {got} != {intents}"
        for name, a, b in (("expected fills", s.expected_fills, fills), ("delist closes", s.delist_closes, delists)):
            g = {inst: (f.qty, f.price, f.cost, f.reason) for inst, f in a.items()}
            if list(g) != list(b) or any(not all(same(x, y) if isinstance(x, float) else x == y
                                                 for x, y in zip(g[i], b[i])) for i in b):
                return f"{t}: {name} {g} != {b}"
        if s.missed != missed:
            return f"{t}: missed {s.missed} != {missed}"
    return None


def check_live(cases, engine, *, late) -> list:
    """Random arrivals through the Assembler: backtest(log) == every live step."""
    failures = []
    for seed, pf, df in cases:
        try:
            steps, live, asm = quiet(assemble, pf, df, seed, engine, **(LATE if late else ON_TIME))
            res = quiet(pf.backtest, live.log, engine=engine)
        except Exception as e:  # a planted bug may break the feed itself
            failures.append((seed, engine, f"raised {type(e).__name__}: {e}"))
            continue
        problem = step_mismatch(steps, res)
        if problem:
            failures.append((seed, engine, problem))
        if not late and asm.late:
            failures.append((seed, engine, f"{len(asm.late)} late ticks"))
    return failures


# --- the replay matcher (§8): §4.1 written again ------------------------------------------
class _Sum:
    """Neumaier's compensated sum, in the order terms are added."""

    def __init__(self):
        self.s = self.c = 0.0

    def add(self, x):
        t = self.s + x
        self.c += (self.s - t) + x if abs(self.s) >= abs(x) else (x - t) + self.s
        self.s = t

    def value(self):
        return self.s + self.c


def replay(pf, step, rows, lanes) -> dict:
    """The fills of ``step``'s intents at ``nxt``'s open, from §4.1 alone: a
    lane trades if it is present with a non-NaN open and close, at the open
    moved by the slippage and half spread against the trader; every sell in
    lane order, then every buy; in a cash account the buys are scaled by one
    factor when the cash after the sells can't pay for them, the per-order
    commissions left whole. ``rows`` is the next cross-section ({instrument:
    row}); ``lanes`` the instruments in lane order."""
    c = pf.costs
    adv, rate, unit, per_order = c.slippage + c.half_spread, c.commission_pct / 100.0, c.commission_per_unit, \
        c.commission_per_order
    cash = step.account["cash"]
    order = sorted(step.intents, key=lambda i: lanes.index(i))
    fills = {}

    def tradable(inst):
        r = rows.get(inst)
        return r is not None and not math.isnan(r["open"]) and not math.isnan(r["close"])

    def comm(q, px):
        return (abs(q) * px) * rate + abs(q) * unit + per_order

    for inst in order:  # sells
        q = step.intents[inst].qty
        if q < 0.0 and tradable(inst):
            px = rows[inst]["open"] - adv
            cm = comm(q, px)
            cash = (cash - q * px) - cm
            fills[inst] = (q, px, cm, step.intents[inst].reason)
    buys = [i for i in order if step.intents[i].qty > 0.0 and tradable(i)]
    k = 1.0
    if buys and pf.long_only and pf.max_gross <= 1.0 and all(step.intents[i].reason == "rebalance" for i in buys):
        need, fixed = _Sum(), _Sum()
        for inst in buys:
            q, px = step.intents[inst].qty, rows[inst]["open"] + adv
            need.add(q * px + comm(q, px))
            fixed.add(per_order)
        n, f = need.value(), fixed.value()
        if n - cash > 1e-12 * n:
            k = (cash - f) / (n - f) if cash > f else 0.0
    for inst in buys:
        q, px = step.intents[inst].qty, rows[inst]["open"] + adv
        if k != 1.0:
            q = q * k
        if q > 0.0:
            fills[inst] = (q, px, comm(q, px), step.intents[inst].reason)
    return {i: fills[i] for i in sorted(fills, key=lambda i: lanes.index(i))}


# --- tests ------------------------------------------------------------------------------
class LiveEqualsBacktest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = live_cases(range(N_SEEDS))

    def test_backtest_of_the_log_reproduces_every_step(self):
        """On time and with random late ticks, on both engines: every output,
        intent, expected fill, delisting close and missed intent."""
        for engine in ENGINES:
            for late in (False, True):
                with self.subTest(engine=engine, late=late):
                    self.assertEqual(check_live(self.cases, engine, late=late), [])

    def test_the_cases_trade_and_ticks_arrive_late(self):
        n_intents = n_fills = n_missed = n_late = n_delist = 0
        for seed, pf, df in self.cases:
            steps, live, asm = quiet(assemble, pf, df, seed, "python", **LATE)
            n_late += len(asm.late)
            for s in steps:
                n_intents += len(s.intents)
                n_fills += len(s.expected_fills)
                n_missed += len(s.missed)
                n_delist += len(s.delist_closes)
        self.assertGreater(n_late, 20)
        self.assertGreater(n_intents, 200)
        self.assertGreater(n_fills, 200)
        self.assertGreater(n_missed, 5)
        self.assertGreater(n_delist, 2)

    def test_on_time_live_equals_the_backtest_of_the_panel(self):
        """No late ticks: the log is the panel, and live equals its backtest
        (whose delisting flags are derived, where live's came from the caller)."""
        for seed, pf, df in self.cases:
            for engine in ENGINES:
                with self.subTest(seed=seed, engine=engine):
                    live = pf.live(universe=first_universe(sections(df)), engine=engine)
                    steps = quiet(feed, live, sections(df))
                    self.assertIsNone(step_mismatch(steps, quiet(pf.backtest, df, engine=engine)))

    def test_warmup_returns_the_backtest(self):
        for seed, pf, df in self.cases[:6]:
            live = pf.live(universe=[], engine=ENGINES[-1])
            res = quiet(live.warmup, df.assign(_delist=0.0))
            ref = quiet(pf.backtest, df.assign(_delist=0.0), engine=ENGINES[-1])
            self.assertTrue(same(res.bars.sort_index().to_numpy(), ref.bars.sort_index().to_numpy()), seed)
            pd.testing.assert_frame_equal(res.fills, ref.fills)


@unittest.skipUnless(HAS_RUST, "the Rust engine isn't built")
class RustEqualsPython(unittest.TestCase):
    def test_same_steps_and_snapshot_bytes(self):
        """Rust's PanelStream and the Python reference, fed the same arrivals:
        the same steps, bit for bit, and the same snapshot bytes after each."""
        for seed, pf, df in live_cases(range(N_SEEDS)):
            with self.subTest(seed=seed):
                secs = sections(df)
                lives = {e: pf.live(universe=first_universe(secs), engine=e) for e in ENGINES}
                for t, rows in secs:
                    steps = {}
                    for e, live in lives.items():
                        for inst in rows:
                            if inst not in live.universe and inst not in live.instruments:
                                live.add(inst)
                        steps[e] = quiet(live.update, t, rows)
                    a, b = steps["python"], steps["rust"]
                    self.assertEqual(list(a.values), list(b.values))
                    for inst in a.values:
                        self.assertTrue(all(same(a.values[inst][k], b.values[inst][k]) for k in a.values[inst]))
                    self.assertTrue(all(same(a.account[k], b.account[k]) for k in a.account))
                    self.assertEqual({i: (bits(x.qty), x.reason) for i, x in a.intents.items()},
                                     {i: (bits(x.qty), x.reason) for i, x in b.intents.items()})
                    self.assertEqual(a.missed, b.missed)
                    self.assertEqual(lives["python"].state_bytes(), lives["rust"].state_bytes(), f"{t}")


def snapshot_mismatch(cases, pairs, splits=3) -> list:
    """A live portfolio A runs every cross-section; B runs k of them, saves,
    and is restored into C (on ``cont``'s engine), which runs the rest. A's
    and B-then-C's steps agree bit for bit, the fills of the intents B sent
    included, and A and C end in the same state."""
    failures = []
    for seed, pf, df in cases:
        secs = sections(df)
        rng = np.random.default_rng(seed + 31)
        for engine, cont in pairs:
            a = pf.live(universe=first_universe(secs), engine=engine)
            all_steps = quiet(feed, a, secs)
            for k in [int(x) for x in rng.integers(1, len(secs) + 1, splits)]:
                b = pf.live(universe=first_universe(secs), engine=engine)
                before = quiet(feed, b, secs[:k])
                try:
                    c = weir.load_state(pf, b.state_bytes(), universe=b.universe, instruments=b.instruments,
                                        t=secs[k - 1][0], engine=cont)
                    after = quiet(feed, c, secs[k:])
                except Exception as e:
                    failures.append((seed, engine, cont, k, f"raised {type(e).__name__}: {e}"))
                    continue
                res = quiet(pf.backtest, a.log, engine=engine)
                problem = step_mismatch(before + after, res)
                if problem:
                    failures.append((seed, engine, cont, k, problem))
                elif c.state_bytes() != a.state_bytes():
                    failures.append((seed, engine, cont, k, "the final states differ"))
    return failures


class Snapshots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = live_cases(range(N_SEEDS))

    def test_restored_on_the_same_engine(self):
        self.assertEqual(snapshot_mismatch(self.cases, [(e, e) for e in ENGINES]), [])

    @unittest.skipUnless(HAS_RUST, "the Rust engine isn't built")
    def test_each_engine_restores_the_others(self):
        self.assertEqual(snapshot_mismatch(self.cases, [("python", "rust"), ("rust", "python")]), [])

    def test_splits_cut_through_pending_intents(self):
        """At a split after a rebalancing close, the restored portfolio reports
        the fills of the intents its predecessor sent."""
        n = 0
        for seed, pf, df in self.cases:
            secs = sections(df)
            for k in range(1, len(secs)):
                b = pf.live(universe=first_universe(secs), engine=ENGINES[-1])
                steps = quiet(feed, b, secs[:k])
                if not steps[-1].intents:
                    continue
                c = weir.load_state(pf, b.state_bytes(), universe=b.universe, instruments=b.instruments,
                                    t=secs[k - 1][0], engine=ENGINES[0])
                self.assertEqual(c._sent.keys(), steps[-1].intents.keys())
                nxt = quiet(feed, c, secs[k:k + 1])[0]
                self.assertEqual(set(nxt.expected_fills) | set(nxt.missed), set(steps[-1].intents))
                n += 1
                break
        self.assertGreater(n, 5)

    def test_snapshot_state_reads_what_portfolio_save_writes(self):
        """``snapshot_state`` reads §12's layout from the end of a snapshot: the
        bytes there are exactly ``Portfolio.save``'s, Rust's are the same, and
        the values it reads are the kernel's state. A layout change breaks this
        test instead of being misread."""
        from weir.portfolio import snapshot_state
        from weir.snapshot import Writer
        n = 0
        for seed, pf, df in self.cases[:8]:
            secs = sections(df)
            live = pf.live(universe=first_universe(secs), engine="python")
            for t, rows in secs[:max(1, len(secs) // 2)]:
                quiet(feed, live, [(t, rows)])
            data = live.state_bytes()
            (kernel,) = live._stream._portfolios.values()
            w = Writer()
            kernel.save(w)
            self.assertEqual(data[len(data) - 8 - len(w.out):len(data) - 8], bytes(w.out))
            st = snapshot_state(data, kernel.n)
            self.assertEqual([bits(x) for x in st["units"]], [bits(x) for x in kernel.units])
            self.assertEqual([bits(x) for x in st["pending"]], [bits(x) for x in kernel.pending])
            self.assertEqual((st["stopped"], st["liquidating"]), (kernel.stopped, kernel.liquidating))
            if HAS_RUST:
                rust = pf.live(universe=first_universe(secs), engine="rust")
                quiet(feed, rust, secs[:max(1, len(secs) // 2)])
                self.assertEqual(rust.state_bytes(), data)
            n += any(kernel.pending)
            with self.assertRaises(ValueError):
                snapshot_state(data, kernel.n + 1)  # another lane count: not at the end
        self.assertGreater(n, 0)

    def test_a_snapshot_of_another_portfolio_is_refused(self):
        seed, pf, df = live_cases([1])[0]
        other = random_portfolio(1, cash_buffer=0.5, **LIVE)
        secs = sections(df)
        for engine in ENGINES:
            live = pf.live(universe=first_universe(secs), engine=engine)
            quiet(feed, live, secs[:10])
            with self.assertRaises(WrongProgramError):
                weir.load_state(other, live.state_bytes(), universe=live.universe, instruments=live.instruments,
                                engine=engine)


class Replay(unittest.TestCase):
    def test_a_naive_matcher_reproduces_the_expected_fills(self):
        """§8's replay: each step's intents and the next cross-section's opens
        give exactly the fills the next step expects (the sizing basis
        `"solve"`; with `"pre_trade"` each order carries the commission its
        decision estimated, which the intents don't)."""
        checked = shortfalls = 0
        for seed, pf, df in live_cases(range(N_SEEDS)):
            if pf.cost_basis != "solve":
                continue
            secs = sections(df)
            live = pf.live(universe=first_universe(secs), engine=ENGINES[-1])
            steps = quiet(feed, live, secs)
            for (s, nxt), (_, rows) in zip(zip(steps, steps[1:]), secs[1:]):
                want = {i: (f.qty, f.price, f.cost, f.reason) for i, f in nxt.expected_fills.items()}
                got = replay(pf, s, rows, live.instruments)
                self.assertEqual({i: tuple(bits(x) if isinstance(x, float) else x for x in v) for i, v in got.items()},
                                 {i: tuple(bits(x) if isinstance(x, float) else x for x in v) for i, v in want.items()},
                                 f"seed {seed} at {nxt.t}")
                checked += bool(s.intents)
                shortfalls += nxt.account["shortfalls"] > s.account["shortfalls"]
        self.assertGreater(checked, 0)
        if N_SEEDS >= 24:  # the default cases include cash shortfalls; fewer seeds may not
            self.assertGreater(checked, 50)
            self.assertGreater(shortfalls, 0)


class Refusals(unittest.TestCase):
    def test_fills_close_and_absent_last_close(self):
        for kw, name in ((dict(fills="close"), "fills"), (dict(absent="last_close"), "absent")):
            pf = random_portfolio(0, **{**LIVE, **kw})
            for engine in ENGINES:
                with self.assertRaises(ValueError) as cm:
                    pf.live(universe=["A"], engine=engine)
                self.assertIn(f"{name}=", str(cm.exception))
                self.assertIn("live", str(cm.exception))

    def test_a_universe_is_needed(self):
        with self.assertRaises(ValueError) as cm:
            random_portfolio(0, **LIVE).live()
        self.assertIn("universe=", str(cm.exception))

    def test_load_state_refuses_a_restart_without_a_universe(self):
        pf = random_portfolio(0, **LIVE)
        live = pf.live(universe=["A"])
        with self.assertRaises(ValueError):
            weir.load_state(pf, live.state_bytes())


def T(day):
    return pd.Timestamp("2024-01-01", tz="UTC") + pd.Timedelta(days=day)


def bar(o, c, w, flag, delist=0.0):
    return {"open": o, "close": c, "w": w, "flag": flag, "_delist": delist}


class HandCases(unittest.TestCase):
    def test_liquidation_intents_include_an_absent_holding(self):
        """A long/short book busts at day 2's close: every holding is an
        intent to close at the next open (D6). B has no bar at day 3: its
        liquidation is missed and sent again, and fills at day 4."""
        pf = hand_portfolio(long_only=False, max_gross=2.0, cash_buffer=0.0)
        for engine in ENGINES:
            live = pf.live(universe=["A", "B"], engine=engine)
            s0 = quiet(live.update, T(0), {"A": bar(10, 10, 1, 1), "B": bar(10, 10, -1, 1)})
            self.assertEqual({i: x.reason for i, x in s0.intents.items()}, {"A": "rebalance", "B": "rebalance"})
            s1 = quiet(live.update, T(1), {"A": bar(10, 10, 1, 0), "B": bar(10, 10, -1, 0)})
            self.assertEqual(set(s1.expected_fills), {"A", "B"})
            self.assertEqual(s1.intents, {})
            held = {i: s1[i]["units"] for i in ("A", "B")}
            s2 = quiet(live.update, T(2), {"A": bar(10, 9, 1, 1), "B": bar(10, 22, -1, 1)})
            self.assertTrue(s2.stopped)
            oid = lambda i, n: order_id(fingerprint(pf), T(2).value // 1000, i, "liquidation", n)  # noqa: E731
            self.assertEqual(s2.intents, {"A": Intent(-held["A"], 0.0, "liquidation", oid("A", 0)),
                                          "B": Intent(-held["B"], 0.0, "liquidation", oid("B", 0))})
            s3 = quiet(live.update, T(3), {"A": bar(9, 9, 1, 1)})
            self.assertEqual(list(s3.expected_fills), ["A"])
            self.assertEqual(s3.expected_fills["A"].reason, "liquidation")
            self.assertEqual(s3.missed, ["B"])
            self.assertEqual(s3.intents, {"B": Intent(-held["B"], 0.0, "liquidation", oid("B", 1))})  # absent, still held
            s4 = quiet(live.update, T(4), {"A": bar(9, 9, 1, 1), "B": bar(22, 22, -1, 1)})
            self.assertEqual(list(s4.expected_fills), ["B"])
            self.assertEqual(s4.intents, {})
            res = quiet(pf.backtest, live.log, engine=engine)
            self.assertIsNone(step_mismatch([s0, s1, s2, s3, s4], res))

    def test_a_delisting_close(self):
        pf = hand_portfolio(cash_buffer=0.0)
        live = pf.live(universe=["A", "B"], engine=ENGINES[-1])
        quiet(live.update, T(0), {"A": bar(10, 10, 0.5, 1), "B": bar(10, 10, 0.5, 1)})
        s1 = quiet(live.update, T(1), {"A": bar(10, 11, 0.5, 0), "B": bar(10, 8, 0.5, 0, delist=1.0)})
        self.assertEqual(list(s1.delist_closes), ["B"])
        d = s1.delist_closes["B"]
        self.assertEqual((d.qty, d.price, d.reason), (-s1.expected_fills["B"].qty, 8.0, "delist"))
        self.assertEqual(s1["B"]["units"], 0.0)
        self.assertNotIn("B", live.universe)

    def test_a_late_tick_at_a_decision_and_at_a_fill(self):
        """B's tick at day 0's close arrives late: B is absent at the decision
        and gets no intent. A's tick at day 2 (the fill of day 1's intent)
        arrives late: its intent is missed."""
        pf = hand_portfolio(cash_buffer=0.0)
        clock = FakeClock()
        live = pf.live(universe=["A", "B"], engine=ENGINES[-1])
        asm = live.assembler(deadline="1s", clock=clock)
        out = []
        out += asm.push("A", T(0), bar(10, 10, 0.5, 1))
        clock.now = 1.5
        out += asm.poll()                                   # day 0 closes without B
        out += quiet(asm.push, "B", T(0), bar(10, 10, 0.5, 1))  # late: dropped
        out += asm.push("A", T(1), bar(10, 10, 0.4, 1))
        out += asm.push("B", T(1), bar(10, 10, 0.4, 1))     # complete
        out += asm.push("B", T(2), bar(10, 10, 0.5, 0))
        clock.now = 3.0
        out += asm.poll()                                   # day 2 closes without A
        out += quiet(asm.push, "A", T(2), bar(10, 10, 0.5, 0))  # late
        steps = [c.values for c in out]
        self.assertEqual([len(asm.late)], [2])
        self.assertEqual(list(steps[0].intents), ["A"])       # B absent at the decision
        self.assertEqual(set(steps[1].intents), {"A", "B"})
        self.assertEqual(list(steps[2].expected_fills), ["B"])
        self.assertEqual(steps[2].missed, ["A"])
        self.assertIsNone(step_mismatch(steps, quiet(pf.backtest, live.log, engine=ENGINES[-1])))


# --- planted bugs -------------------------------------------------------------------------
def margin_cases(seeds):
    """Leveraged long/short portfolios on short panels with missing rows and jumps: accounts go bust while an
    instrument has no row."""
    for seed in seeds:
        rng = np.random.default_rng(7000 + seed)

        @weir.portfolio(name=f"margin{seed}", capital=1000.0, long_only=False, max_gross=3.0, cash_buffer=0.0,
                        splits=bool(seed % 2))
        def pf(open: Price, close: Price, w: Ratio, flag: Bool) -> Weights:
            return Weights(w, rebalance=flag)
        rows = []
        for j in range(4):
            px = 100.0
            for t in pd.date_range("2024-01-01", periods=22):
                move = rng.choice([1.0, 0.9, 1.1, 0.5, 2.0], p=[.5, .2, .2, .05, .05])
                px = float(max(np.round(px * move, 6), 1.0))
                if rng.random() < .75:
                    rows.append((t, f"I{j}", px, px, float(rng.integers(-3, 4)) / 3.0, float(rng.random() < .3)))
        df = pd.DataFrame(rows, columns=["t", "i", "open", "close", "w", "flag"]).set_index(["t", "i"]).sort_index()
        if seed % 2:
            df["_split"] = np.where(rng.random(len(df)) < .05, 2.0, 1.0)
        yield seed, pf, df


def _as_given(open: Price, close: Price, w: Ratio, flag: Bool) -> Weights:
    return Weights(w, rebalance=flag)


def _half_each(open: Price, close: Price) -> Weights:
    return Weights(weir.where(open > 0.0, 0.5, 0.0))


class AfterAWarmup(unittest.TestCase):
    """The first steps after a ``warmup``, or a restart, are those of a live object that got every row through
    ``update``: every order to send, a liquidation of an instrument without a row included, and what was missed."""

    def steps_match(self, prog, df, engine, count=None):
        secs = sections(df)
        names = sorted(set(df.index.get_level_values(1)))

        def live():
            return prog.live(universe=names, engine=engine)
        whole = live()
        want, states = [], []
        for t, rows in secs:
            want.append(repr(quiet(whole.update, t, rows)))
            states.append((whole.state_bytes(), whole.instruments, sorted(whole.universe)))
        times = df.index.get_level_values(0)
        flags = {(t, inst): row["_delist"] for t, rows in secs for inst, row in rows.items()}
        given = df.assign(_delist=[flags[key] for key in df.index])
        for k in range(1, len(secs)):
            warm, parts = live(), live()
            quiet(warm.warmup, given[times <= secs[k - 1][0]])
            for a in range(k):  # rows fed one way and the other
                if a % 3 == 1:
                    quiet(parts.update, *secs[a])
                else:
                    quiet(parts.warmup, given[times == secs[a][0]])
            data, lanes, members = states[k - 1]
            again = weir.load_state(prog, data, universe=members, instruments=lanes, engine=engine)
            for how, obj in (("warmup", warm), ("parts", parts), ("restart", again)):
                for j in range(k, min(k + 3, len(secs))):
                    got = repr(quiet(obj.update, *secs[j]))
                    self.assertEqual(restarted(got, want[j]) if how == "restart" else got, want[j],
                                     (how, engine, secs[k][0], secs[j][0]))
            if count is not None:
                count(whole, want[k], secs[k][1])

    def test_portfolios(self):
        seen = {"absent liquidation": 0, "missed": 0}

        def count(live, step, rows):
            seen["missed"] += "missed=[]" not in step
            sent = step.partition("intents=")[2].partition(", expected_fills")[0]
            seen["absent liquidation"] += "liquidation" in sent and any(
                f"'{n}': Intent" in sent for n in live.instruments if n not in rows)
        for _, pf, df in margin_cases(range(12)):
            for engine in ENGINES:
                self.steps_match(pf, df, engine, count)
        self.assertGreater(min(seen.values()), 5, seen)

    def bust_without_b(self, engine, held_first):
        """The step on which A's rise ruins the account while B has no row. B is bought on day 1 by ``update`` and sold
        in the warmup that follows (``held_first``), or bought in the warmup."""
        @weir.portfolio(capital=1000.0, long_only=False, max_gross=3.0, cash_buffer=0.0)
        def pf(open: Price, close: Price, w: Ratio, flag: Bool) -> Weights:
            return Weights(w, rebalance=flag)
        days = pd.date_range("2024-01-01", periods=6)

        def day(i, a, b, flag, px=10.0):
            rows = {"A": dict(open=px, close=px, w=a, flag=flag, _delist=0.0)}
            if b is not None:
                rows["B"] = dict(open=10.0, close=10.0, w=b, flag=flag, _delist=0.0)
            return days[i], rows
        first, then = (.19, 0.0) if held_first else (0.0, .19)
        secs = [day(0, -.9, first, 1.0), day(1, 0.0, 0.0, 0.0), day(2, -.9, then, 1.0), day(3, 0.0, 0.0, 0.0),
                day(4, 0.0, None, 0.0, px=40.0)]
        live, twin = (pf.live(universe=["A", "B"], engine=engine) for _ in range(2))
        for t, rows in secs[:4]:
            twin.update(t, rows)
        for t, rows in secs[:2]:
            live.update(t, rows)
        live.warmup(pd.DataFrame({(t, n): r for t, rows in secs[2:4] for n, r in rows.items()}).T)
        got, want = live.update(*secs[4]), twin.update(*secs[4])
        self.assertTrue(got.stopped)
        self.assertEqual(repr(got), repr(want))
        return got.intents

    def test_no_order_for_a_position_the_warmup_sold(self):
        # the review's case: 19 of B bought before the warmup and sold in it, then a phantom order to sell 19 again
        for engine in ENGINES:
            self.assertEqual({n: (i.qty, i.reason) for n, i in self.bust_without_b(engine, True).items()},
                             {"A": (90.0, "liquidation")})

    def test_the_order_for_a_position_the_warmup_bought(self):
        for engine in ENGINES:
            self.assertEqual({n: (i.qty, i.reason) for n, i in self.bust_without_b(engine, False).items()},
                             {"A": (90.0, "liquidation"), "B": (-19.0, "liquidation")})

    def later_busts(self, engine, warm):
        """The intents of each step after the first ``warm`` days went through ``warmup``, checked against a live object
        that got every day through ``update``. B is bought on day 1, then has no row; A's rise ruins the account on
        day 3."""
        pf = weir.portfolio(capital=1000.0, long_only=False, max_gross=3.0, cash_buffer=0.0)(_as_given)
        days = pd.date_range("2024-01-01", periods=5)
        secs = [(days[i], {n: dict(open=px, close=px, w=w if i == 0 else 0.0, flag=float(i == 0), _delist=0.0)
                           for n, px, w in (("A", a, -.9), ("B", 10.0, .19)) if n == "A" or i < 2})
                for i, a in enumerate((10.0, 10.0, 10.0, 40.0, 40.0))]
        live, twin = (pf.live(universe=["A", "B"], engine=engine) for _ in range(2))
        live.warmup(pd.DataFrame({(t, n): r for t, rows in secs[:warm] for n, r in rows.items()}).T)
        want = [twin.update(*sec) for sec in secs][warm:]
        got = [live.update(*sec) for sec in secs[warm:]]
        self.assertEqual([repr(x) for x in got], [repr(x) for x in want])
        return [{n: (i.qty, i.reason) for n, i in step.intents.items()} for step in got]

    def test_a_bust_on_a_later_update_while_b_is_still_absent(self):
        for engine in ENGINES:
            self.assertEqual(self.later_busts(engine, 2),
                             [{}, {"A": (90.0, "liquidation"), "B": (-19.0, "liquidation")},
                              {"B": (-19.0, "liquidation")}])

    def test_a_bust_inside_the_warmup(self):
        for engine in ENGINES:
            self.assertEqual(self.later_busts(engine, 4), [{"B": (-19.0, "liquidation")}])

    def test_an_ordinary_order_missed_after_a_warmup(self):
        # B's order, decided at the warmup's last close, has no bar to fill on
        for engine in ENGINES:
            pf = weir.portfolio(capital=1000.0, cash_buffer=0.0)(_half_each)
            days = pd.date_range("2024-01-01", periods=2)
            live = pf.live(universe=["A", "B"], engine=engine)
            live.warmup(pd.DataFrame(dict(open=10.0, close=10.0),
                                     index=pd.MultiIndex.from_product([days[:1], ["A", "B"]])))
            step = live.update(days[1], {"A": dict(open=10.0, close=10.0)})
            self.assertEqual((list(step.expected_fills), step.missed), (["A"], ["B"]))

    def test_random_portfolios(self):
        for seed, pf, df in live_cases(range(30))[:6]:
            t = df.index.get_level_values(0)
            df = df[t <= t.unique().sort_values()[:20][-1]]
            self.steps_match(pf, df, ENGINES[seed % len(ENGINES)])

    def test_panel_strategies(self):
        @weir.strategy(capital=1000.0, size=weir.units(1), sleeves=4)
        def s(open: Price, high: Price, low: Price, close: Price, w: Ratio, flag: Bool) -> weir.Orders:
            return weir.Orders(entry=w, exit=flag, stop=weir.from_entry(0.1), entry_type=weir.limit(close))
        for _, _, df in margin_cases(range(0, 6, 2)):
            for engine in ENGINES:
                self.steps_match(s, df.assign(high=df["close"] + 1.0, low=df["close"] - 1.0), engine)

    def test_a_strategy(self):
        @weir.strategy(capital=1000.0, size=weir.units(1))
        def s(open: Price, high: Price, low: Price, close: Price, w: Ratio, flag: Bool) -> weir.Orders:
            return weir.Orders(entry=w, exit=flag, stop=weir.from_entry(0.1), entry_type=weir.limit(close))
        for _, _, df in margin_cases(range(4)):
            one = df.xs("I0", level=1).drop(columns="_split", errors="ignore")
            one = one.assign(high=one["close"] + 1.0, low=one["close"] - 1.0)
            rows = one.to_dict("records")
            for engine in ENGINES:
                whole, want, states = s.live(engine=engine), [], []
                for r in rows:
                    want.append(repr(whole.update(**r)))
                    states.append(whole.state_bytes())
                for k in range(1, len(rows)):
                    warm = s.live(engine=engine)
                    warm.warmup(one.iloc[:k])
                    for obj in (warm, weir.load_state(s, states[k - 1], engine=engine)):
                        self.assertEqual([repr(obj.update(**r)) for r in rows[k:]], want[k:])

    def test_a_warmup_that_is_refused_changes_nothing(self):
        for _, pf, df in margin_cases([1, 3]):
            secs, live = sections(df), pf.live(universe=["I0", "I1", "I2", "I3"])
            twin = pf.live(universe=["I0", "I1", "I2", "I3"])
            for t, rows in secs[:8]:
                quiet(live.update, t, rows), quiet(twin.update, t, rows)
            bad = df[df.index.get_level_values(0) > secs[7][0]].copy()
            bad.iloc[-1, bad.columns.get_loc("_split")] = -1.0
            with self.assertRaises(ValueError):
                quiet(live.warmup, bad)
            for t, rows in secs[8:]:
                self.assertEqual(repr(quiet(live.update, t, rows)), repr(quiet(twin.update, t, rows)))

    def test_an_update_that_raises_after_the_bar_was_taken(self):
        # an error raised once the engine has the bar: the next step still knows what is held and waiting
        for _, pf, df in margin_cases([0, 1, 2]):
            secs, names = sections(df), ["I0", "I1", "I2", "I3"]
            for k in range(1, len(secs)):
                live, twin = pf.live(universe=names), pf.live(universe=names)
                for t, rows in secs[:k - 1]:
                    quiet(live.update, t, rows), quiet(twin.update, t, rows)
                quiet(twin.update, *secs[k - 1])
                real = live._checked_update

                def late(t, rows):
                    real(t, rows)
                    raise WeirWarning("made an error")
                with mock.patch.object(live, "_checked_update", late), self.assertRaises(WeirWarning):
                    quiet(live.update, *secs[k - 1])
                self.assertEqual(repr(quiet(live.update, *secs[k])), repr(quiet(twin.update, *secs[k])))


def _intents_from_post_fill_positions(self, values):
    """Planted: the order taken against the positions after this row's fills
    were applied again (the units output already holds them)."""
    if self._stopped:
        return _intents_from_post_fill_positions.__wrapped__(self, values)
    return {inst: Intent(v["order"] - (0.0 if math.isnan(v["fill_qty"]) else v["fill_qty"]), v["target"])
            for inst, v in values.items() if v["order"] != 0.0}


_real_save, _real_load = engine_py.Portfolio.save, engine_py.Portfolio.load


def _save_without_the_portfolio(self, w):
    """Planted: a live panel's snapshot leaves the portfolio's state out (its lanes' empty copies stay)."""
    if self.n == 0:
        _real_save(self, w)


def _load_without_the_portfolio(self, r, lanes):
    if lanes == 0:
        _real_load(self, r, lanes)


class PlantedBugs(unittest.TestCase):
    """Each bug is planted, must be caught, and is reverted when the patch ends."""

    def test_intents_computed_from_post_fill_positions(self):
        cases = live_cases(range(8))
        _intents_from_post_fill_positions.__wrapped__ = LivePortfolio._intents
        with mock.patch.object(LivePortfolio, "_intents", _intents_from_post_fill_positions):
            failures = check_live(cases, ENGINES[-1], late=True)
        self.assertTrue(any("intents" in f[2] for f in failures), failures)
        self.assertEqual(check_live(cases, ENGINES[-1], late=True), [])

    def test_portfolio_missing_from_the_snapshot(self):
        """Caught twice: a live portfolio's restart refuses the snapshot (its
        pending intents aren't at the end), and on the bare panel stream, the
        restored portfolio starts afresh and its outputs differ."""
        from test_snapshots import portfolio_mismatch
        cases = live_cases(range(8))
        with mock.patch.object(engine_py.Portfolio, "save", _save_without_the_portfolio), \
                mock.patch.object(engine_py.Portfolio, "load", _load_without_the_portfolio):
            failures = snapshot_mismatch(cases, [("python", "python")])
            bare = portfolio_mismatch([("python", "python")], n=8)
        self.assertNotEqual(failures, [])
        self.assertIn("differs", bare or "")
        self.assertEqual(snapshot_mismatch(cases, [("python", "python")]), [])
        self.assertIsNone(portfolio_mismatch([("python", "python")], n=8))


if __name__ == "__main__":
    unittest.main()
