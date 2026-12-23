"""The programs and data of ``tests/golden/v26_futures_*`` (design 0038, phase 3). Imported by the tests
(``tests/test_futures_rust.py``, ``Goldens``), which check that the golden files still describe them; the files
themselves were written once by the Python engine (``write``) and are never regenerated.

- ``v26_futures_legs``: NQ on hourly bars of a CME-like session calendar, NQZ26 into NQH27 around Z26's default roll
  (decided 10 December 2026 on the bar ending at or after 08:30 Chicago), a few bars missing and the fill carried a
  bar (W0969); a long strategy with a stop as ``as_traded`` of the adjusted lows (stopped and entered again), its
  roll in two legs at the strategy's costs.
- ``v26_futures_spread``: the same chain; a long strategy with ``from_entry`` brackets, sized at a percentage of
  equity in whole contracts, ``Margin.per_contract`` and ``roll_fill="spread"`` with ``roll_costs``.
- ``v26_futures_calendar``: the same chain; a strategy with six calendar fields (``hour``, ``weekday``,
  ``session_open`` and ``session_close`` on the calendar), ``Margin.per_contract`` and ``adjusted()``. The saved file's
  engine computes the fields, so the ``.golden`` has the other inputs alone.

Each has three files: ``NAME.weir-ir`` (the saved program, IR 26, on the chain's contract table), ``NAME.golden``
(the program's inputs, the chain stage's outputs, and its outputs, with the rolls in ``NAME.events``) and
``NAME.chain-golden`` (the contract bars, then each row's stage columns and outputs: what ``Program::backtest_chain``
and ``Stream::update_chain`` must give from the bars alone).

Prices are integer walks in ticks (exact), every draw an integer: the same bits on every platform.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir.futures as wf  # noqa: E402
from weir import (Calendar, Costs, Margin, Orders, Price, Time, WeirWarning, adjusted, as_traded, contracts,  # noqa: E402
                  ema, from_entry, hour, percent_of_equity, rolling_min, session_close, session_open, strategy, weekday,
                  where)

from margin_golden_program import HEADER, _hex  # noqa: E402

P = Price(tick=0.25)
CHI = "America/Chicago"
CME = Calendar.session(CHI, "17:00", "16:00", holidays=["2026-11-26", "2026-12-25", "2027-01-01"],
                       start="2026-06-01", end="2027-06-30", name="CME golden")
HOUR = 3_600_000_000
FUT = wf.Futures(wf.NQ, roll=wf.Roll.before_expiry(), bar="1h", calendar=CME)


def chain() -> wf.Chain:
    """NQZ26 and NQH27 hourly from 7 to 11 December 2026 (Chicago sessions), a few bars missing on either side,
    H27's 09:00 bar on the 10th missing so the fill is carried a bar."""
    rng = np.random.default_rng(2600)
    tb = wf.NQ.listing("2026-12", "2027-03", calendar=CME)
    times = []
    for o, c, _, _, _ in CME.sessions(pd.Timestamp("2026-12-07").date(), pd.Timestamp("2026-12-11").date()):
        times += list(range(int(o), int(c), HOUR))
    n = len(times)
    base = 84_000 + np.cumsum(rng.integers(-24, 25, n))
    rows = []
    for j, name in enumerate(tb["contract"]):
        c = base + j * 1_140 + rng.integers(-3, 4, n)
        o = np.r_[c[:1], c[:-1]] + rng.integers(-2, 3, n)
        h = np.maximum(o, c) + rng.integers(0, 7, n)
        lo = np.minimum(o, c) - rng.integers(0, 7, n)
        v = rng.integers(200, 4_000, n)
        gone = rng.integers(0, 40, n) == 0
        for i in range(n):
            t = pd.Timestamp(times[i], unit="us", tz="UTC")
            if gone[i] or (name == "NQH27" and t == pd.Timestamp("2026-12-10 15:00", tz="UTC")):
                continue
            rows.append((t, name, o[i] * 0.25, h[i] * 0.25, lo[i] * 0.25, c[i] * 0.25, float(v[i])))
    df = pd.DataFrame(rows, columns=["t", "contract", "open", "high", "low", "close", "volume"])
    return wf.Chain(df, tb)


def legs():
    @strategy(futures=FUT, size=contracts(2), capital=1_000_000, costs=Costs(commission_per_unit=2.5, slippage_ticks=1))
    def v26_futures_legs(t: Time, open: P, high: P, low: P, close: P) -> Orders:
        a = adjusted(close)
        return Orders(entry=where(a > ema(a, 30), 1.0, 1.0), stop=as_traded(rolling_min(adjusted(low), 12)))
    return v26_futures_legs


def spread():
    @strategy(futures=FUT, size=percent_of_equity(60), capital=900_000,
              costs=Costs(commission_per_unit=2.5, slippage_ticks=1),
              roll_costs=Costs(commission_per_unit=1.0, slippage_ticks=2), roll_fill="spread",
              margin=Margin.per_contract(initial=60_000, maintenance=50_000))
    def v26_futures_spread(t: Time, open: P, high: P, low: P, close: P) -> Orders:
        return Orders(entry=1.0, stop=from_entry(-0.01), target=from_entry(0.012))
    return v26_futures_spread


# covers 2024 too, where the robustness tests' rows run (``engine/tests/no_alloc.rs``)
CLOSES = Calendar.session(CHI, "17:00", "16:00", holidays=["2026-11-26", "2026-12-25", "2027-01-01"],
                          start="2023-06-01", end="2027-06-30", name="CME golden closes")


def calendar():
    @strategy(futures=FUT, size=contracts(1), capital=60_000, costs=Costs(commission_per_unit=2.5, slippage_ticks=1),
              margin=Margin.per_contract(initial=20_000.0, maintenance=18_000.0))
    def v26_futures_calendar(t: Time, open: P, high: P, low: P, close: P) -> Orders:
        a = adjusted(close)
        long = (a > ema(a, 12)) | (weekday(t, CHI) == 3)
        return Orders(entry=where(long & ~session_open(t, "08:30", CHI), 1.0, -1.0), stop=from_entry(-0.002),
                      exit=session_close(t, bar="1h", calendar=CLOSES) | (hour(t, CHI) % 7 == 5))
    return v26_futures_calendar


GOLDENS = {"v26_futures_legs": legs, "v26_futures_spread": spread, "v26_futures_calendar": calendar}


def write(golden_dir, names=tuple(GOLDENS)):  # pragma: no cover - run once per program, by hand
    """Write the files with the Python engine."""
    ch = chain()
    tb = pd.DataFrame({"contract": ch.contracts, "last_trade": ch.last_trade.astype(np.int64),
                       "first_notice": ch.first_notice})
    for name in names:
        s = GOLDENS[name]()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", WeirWarning)
            res = s.backtest(ch, engine="python")
        run = res.futures
        layout = wf.sweep_layout(s, ch, {}, "python")
        cols = [np.asarray(c, dtype=np.float64) for c in layout.arrays[:len(s.ir.inputs) - len(s.ir.derived)]]
        text = s.saved_ir(contracts=tb)
        path = os.path.join(golden_dir, name)
        with open(path + ".weir-ir", "w", newline="\n") as f:
            f.write(f"# design 0038, phase 3: {name} (tests/futures_golden_program.py)\n")
            f.write(text)
        events = [[run.actions["known_at"].to_numpy(dtype=np.float64),
                   [run.actions[c].to_numpy(dtype=np.float64) for c in ("effective", "split", "cash", "roll")]]]
        out = np.asarray(s._run(layout, None))
        with open(path + ".golden", "w", newline="\n") as f:
            f.write(f"# Expected output of {name}.weir-ir, written once by Weir's Python reference engine (the Rust "
                    "engine agreed): the program's inputs are the chain stage's outputs.\n" + HEADER +
                    "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits).\n")
            for i in range(len(cols[0])):
                f.write(" ".join(_hex(c[i]) for c in cols) + " -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
        with open(path + ".events", "w", newline="\n") as f:
            f.write(f"# The rolls of {name}.golden as the `actions` input's events: `input lane:`, then known_at, "
                    "effective, split, cash and roll, as f64 bits.\n" + HEADER)
            known, fields = events[0]
            for j in range(len(known)):
                f.write("0 -: " + " ".join(_hex(v) for v in [known[j], *[c[j] for c in fields]]) + "\n")
        frame = run.frame
        us = np.asarray(frame.index.as_unit("us").asi8, dtype=np.float64)
        stage = [us, *[frame[c].to_numpy(dtype=np.float64) for c in
                       ("open", "high", "low", "close", "volume", "chain_volume", "_roll", "_roll_old_open",
                        "_contract", "_margin_close", "_expire")]]
        known_at = np.full(len(frame), np.nan)
        for _, r in run.rolls.iterrows():
            known_at[int(r["filled_row"])] = float(run.actions["known_at"].iloc[_])
        stage.append(known_at)
        with open(path + ".chain-golden", "w", newline="\n") as f:
            f.write(f"# The chain of {name}.weir-ir and what it gives, written once by Weir's Python reference engine "
                    "(the Rust engine agreed).\n" + HEADER +
                    "# `bar t contract open high low close volume`: the contract bars, sorted by t (the contract an "
                    "index into the program's table, the rest f64 bits). Then `row` per row that reaches the program: "
                    "the stage's 13 columns, `->`, each output's f64 bits.\n")
            for j in range(len(ch.t)):
                f.write("bar " + " ".join([_hex(ch.t[j]), str(int(ch.k[j]))] +
                                          [_hex(ch.values[c][j]) for c in wf.RAW]) + "\n")
            for i in range(len(frame)):
                f.write("row " + " ".join(_hex(c[i]) for c in stage) + " -> " +
                        " ".join(_hex(v) for v in out[:, i]) + "\n")


if __name__ == "__main__":  # pragma: no cover
    write(os.path.join(HERE, "golden"), sys.argv[1:])
