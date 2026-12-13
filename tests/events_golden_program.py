"""The programs and data of ``tests/golden/v17_events*`` (design 0023, phase 3).
Imported by the tests (``tests/test_events_rust.py``, ``Goldens``), which check
that the golden files still describe them; the files themselves were written
once by the Python engine (``write``) and are never regenerated.

``v17_events`` (one instrument, ``.golden``): two event inputs on hourly bars
with gaps. ``eps`` is a point-in-time table with periods and revisions, a
5-minute delay and two price fields; ``fund`` a rate and a mark on a quarter
tick. The outputs read every accessor: a field held, ``lag`` and
``rolling_mean`` stepping per event, a ``scan`` and ``ffill`` on the event
clock, ``age``, ``count`` (all and in a 3-hour window), ``arrived``,
``new_count``, ``new_sum``, ``known_at``, ``period``, ``first``, ``latest``,
``period_ago`` both ways, and ``at_open`` values. The tables have ties,
events exactly on bar ends and starts, bursts of events in one bar, events
before the first row and after the last, NaN fields, and a revision of the
previous quarter after the next one is out.

``v17_events_panel`` (``.panel-golden``): a per-instrument input and a global
one on four instruments, one listing late with four past events, one
delisting early, gaps in every lane; a cross-sectional rank of each lane's
surprise among the instruments with recent reports.

Each golden has a ``.events`` file with the tables, one line per event in the
table's order: ``k lane: known_at, each field, then period and revision when
declared`` (``-`` for no lane), as f64 bits.
"""

import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))

from weir import Events, Price, Ratio, Time, cs_rank, ffill, hours, lag, rolling_mean, scan, signal, where  # noqa: E402

H = 3_600_000_000.0
MIN = 60_000_000.0
T0 = 1_704_067_200_000_000.0  # 2024-01-01 00:00 UTC
ROWS = 120
QUARTER = Price(tick=0.25)


def _num(c):
    return where(c, 1.0, 0.0)


@signal
def v17_events(t: Time, x: Ratio,
               eps: Events(actual=Price, estimate=Price, bar="1h", delay="5min", period=True, revision=True,
                           vintage="pit"),
               fund: Events(rate=Ratio, mark=QUARTER, bar="1h")):
    s = eps.actual - eps.estimate
    acc = scan(0.0, lambda st: st * 0.5 + s, unit=Price)
    return {
        "actual": eps.actual,
        "lag2": lag(eps.actual, 2),
        "mean3": rolling_mean(s, 3),
        "scan": acc,
        "ffill": ffill(eps.estimate),
        "age": eps.age / hours(1),
        "count": eps.count(),
        "count3h": eps.count("3h"),
        "arrived": _num(eps.arrived),
        "new_count": eps.new_count,
        "new_sum": eps.new_sum(s),
        "known_h": (eps.known_at - t) / hours(1),
        "period_h": (eps.period - t) / hours(1),
        "first": eps.first(eps.actual),
        "latest": eps.latest(eps.actual),
        "ago1": eps.period_ago(eps.actual, 1, revisions="latest"),
        "ago1_first": eps.period_ago(eps.actual, 1),
        "open_actual": eps.at_open.actual * x,
        "open_new": eps.at_open.new_count,
        "fund_sum": fund.new_sum(fund.rate * fund.mark),
        "fund_lag": lag(fund.rate, 1),
        "mix": eps.actual * x + fund.mark,
    }


@signal
def v17_events_panel(t: Time, x: Ratio, eps: Events(actual=Ratio, estimate=Ratio, bar="1h"),
                     cpi: Events(v=Ratio, bar="1h", scope="global")):
    surprise = eps.actual - eps.estimate
    return {
        "surprise": surprise,
        "lag1": lag(eps.actual, 1),
        "new": eps.new_count,
        "cpi": cpi.v,
        "cpi_new": cpi.new_sum(cpi.v),
        "cpi_age": cpi.age / hours(1),
        "rank": cs_rank(surprise + x * 0.0, among=eps.age < hours(10)),
    }


def rows(rng, n):
    """Hourly rows with gaps from T0, and a bar-clock `x` on a quarter grid."""
    t = T0 + H * np.arange(n)
    keep = rng.random(n) > 0.15
    keep[0] = True
    t = t[keep]
    x = np.round(rng.normal(0, 2, len(t)) * 4) / 4
    x[rng.random(len(t)) < 0.05] = np.nan
    return t, x


def single():
    """``(t, x, eps, fund)``: the rows and the two tables."""
    rng = np.random.default_rng(1723)
    t, x = rows(rng, ROWS)
    lo, hi = t[0] - 5 * H, t[-1] + 3 * H
    n = 70
    known = np.sort(rng.uniform(lo, hi, n)).round()
    # exactly on bar ends and starts (less the delay), ties, a burst in one bar
    known[5] = t[3] + H - 5 * MIN
    known[6] = known[5]
    known[12] = t[10] - 5 * MIN
    known[20:25] = t[18] + np.arange(5) * 7 * MIN
    known = np.sort(known)
    quarter = np.repeat(np.arange(n // 3 + 1), 3)[:n]
    period = T0 - 30 * 24 * H + quarter * 10 * H
    revision = np.zeros(n)
    for i in range(1, n):
        if quarter[i] == quarter[i - 1]:
            revision[i] = revision[i - 1] + 1
    # a revision of the previous quarter after the next one is out
    period[40], revision[40] = period[37], 3.0
    actual = np.round(rng.normal(1, 0.5, n) * 64) / 64
    estimate = np.round(rng.normal(1, 0.5, n) * 64) / 64
    actual[rng.random(n) < 0.08] = np.nan
    estimate[rng.random(n) < 0.08] = np.nan
    eps = pd.DataFrame({"known_at": known, "actual": actual, "estimate": estimate, "period": period,
                        "revision": revision.astype(np.int64)})
    fk = np.sort(np.concatenate([T0 + 8 * H * np.arange(ROWS // 8 + 1), [T0 + 8 * H + 3 * MIN]]))
    fund = pd.DataFrame({"known_at": fk, "rate": np.round(rng.normal(0, 1e-4, len(fk)) * 2 ** 20) / 2 ** 20,
                         "mark": 100.0 + np.round(rng.normal(0, 3, len(fk)) * 4) / 4})
    fund.loc[3, "rate"] = np.nan
    return t, x, eps, fund


NAMES = ["L0", "L1", "L2", "L3"]


def panel():
    """``(df, eps, cpi)``: a long panel of four instruments (L2 delists early, L3 lists late) and the tables."""
    rng = np.random.default_rng(2317)
    T = 60
    keys, xs = [], []
    for j, name in enumerate(NAMES):
        a, b = {0: (0, T), 1: (0, T), 2: (0, T // 2), 3: (T // 3, T)}[j]
        for i in range(a, b):
            if i != a and rng.random() < 0.2:
                continue
            keys.append((T0 + i * H, name))
            xs.append(float(np.round(rng.normal() * 4) / 4))
    order = sorted(range(len(keys)), key=lambda k: (keys[k][0], keys[k][1]))
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp(int(keys[k][0]), unit="us"), keys[k][1]) for k in order],
                                    names=["t", "inst"])
    df = pd.DataFrame({"x": [xs[k] for k in order]}, index=idx)
    n = 60
    known = np.sort(rng.uniform(T0 - 6 * H, T0 + (T + 2) * H, n)).round()
    known[10] = known[11]
    inst = rng.choice(NAMES, n)
    inst[:4] = "L3"   # L3 lists with four past reports
    eps = pd.DataFrame({"known_at": known, "instrument": inst,
                        "actual": np.round(rng.normal(1, 0.5, n) * 64) / 64,
                        "estimate": np.round(rng.normal(1, 0.5, n) * 64) / 64})
    eps.loc[7, "estimate"] = np.nan
    ck = np.sort(np.concatenate([T0 + 6 * H * np.arange(T // 6 + 1), [T0 - 2 * H, T0 + 13 * H + 30 * MIN]]))
    cpi = pd.DataFrame({"known_at": ck, "v": np.round(rng.normal(3, 0.3, len(ck)) * 100) / 100})
    return df, eps, cpi


def _hex(v) -> str:
    return f"{np.float64(v).view(np.uint64):016x}"


HEADER = "# Never regenerate it: a change to these bits is a change to what saved programs compute.\n"


def event_lines(sig, tables, lanes=None) -> list:
    """The `.events` lines: per input, its validated table in its own order (``lanes`` maps an instrument to its
    lane for a per-instrument input on a panel)."""
    out = []
    for k, ((name, decl), table) in enumerate(zip(sig.event_inputs, tables)):
        for _, r in table.iterrows():
            lane = "-" if lanes is None or decl.scope == "global" else str(lanes[r["instrument"]])
            vals = [r["known_at"]] + [r[f] for f, _ in decl.fields]
            if decl.period:
                vals.append(r["period"])
            if decl.revision:
                vals.append(r["revision"])
            out.append(f"{k} {lane}: " + " ".join(_hex(float(v)) for v in vals) + "\n")
    return out


def engine_tick(sig, field, values):
    """A ticked field as the engine takes it: whole tick counts."""
    return values


def write(golden_dir):  # pragma: no cover - run once, by hand
    """Write the files with the Python engine."""
    import warnings
    from weir import WeirWarning
    warnings.simplefilter("ignore", WeirWarning)
    t, x, eps, fund = single()
    path = os.path.join(golden_dir, "v17_events")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0023's event inputs (IR 17): every accessor of a point-in-time table with periods, "
                "revisions and a delay, and a funding table on a quarter tick\n")
        f.write(v17_events.saved_ir())
    res = v17_events.backtest(t=t, x=x, eps=eps, fund=fund, engine="python")
    out = res.to_numpy(dtype=np.float64).T
    with open(path + ".golden", "w") as f:
        f.write("# Expected output of v17_events.weir-ir, written once by Weir's Python reference engine "
                "(the Rust engine agreed), with the event tables in v17_events.events.\n" + HEADER +
                "# One row per tick: each input's f64 bits, `->`, each output's f64 bits (16 hex digits). "
                "Outputs match bit for bit, NaNs included.\n")
        for i in range(len(t)):
            f.write(f"{_hex(t[i])} {_hex(x[i])} -> " + " ".join(_hex(v) for v in out[:, i]) + "\n")
    fund_engine = fund.assign(mark=fund["mark"] * 4.0)  # the ticked mark as the engine takes it: quarter ticks
    with open(path + ".events", "w") as f:
        f.write("# The event tables of v17_events.golden, one line per event in its table's order: `input lane:` "
                "(`-`: none), then known_at, each field, and period and revision when declared, as f64 bits "
                "(a ticked field in whole ticks).\n" + HEADER)
        f.writelines(event_lines(v17_events, [eps, fund_engine]))
    df, peps, cpi = panel()
    path = os.path.join(golden_dir, "v17_events_panel")
    with open(path + ".weir-ir", "w") as f:
        f.write("# design 0023's event inputs (IR 17) on a panel: a per-instrument input with a late listing and "
                "a global one\n")
        f.write(v17_events_panel.saved_ir())
    res = v17_events_panel.backtest(df, eps=peps, cpi=cpi, engine="python")
    grid = sorted({int(ts.value // 1000) for ts in df.index.get_level_values(0)})
    row_of = {g: r for r, g in enumerate(grid)}
    lanes = {name: j for j, name in enumerate(NAMES)}
    with open(path + ".panel-golden", "w") as f:
        f.write("# Expected output of v17_events_panel.weir-ir on a panel, written once by Weir's Python reference "
                "engine (the Rust engine agreed), with the event tables in v17_events_panel.events.\n# Four "
                "instruments with gaps, the third delisting early, the fourth listing late with four past "
                "reports.\n" + HEADER +
                "# `lanes N rows T`, then one line per present cell, by row then lane:\n"
                "# `row lane: each input's f64 bits -> each output's f64 bits` (16 hex digits). Outputs match bit for bit, "
                "NaNs included.\n")
        f.write(f"lanes {len(NAMES)} rows {len(grid)}\n")
        cells = []
        for (ts, name), xv, outs in zip(df.index, df["x"], res.to_numpy(dtype=np.float64)):
            us = int(ts.value // 1000)
            cells.append((row_of[us], lanes[name], float(us), xv, outs))
        for r, lane, us, xv, outs in sorted(cells, key=lambda c: (c[0], c[1])):
            f.write(f"{r} {lane}: {_hex(us)} {_hex(xv)} -> " + " ".join(_hex(v) for v in outs) + "\n")
    with open(path + ".events", "w") as f:
        f.write("# The event tables of v17_events_panel.panel-golden, one line per event in its table's order: "
                "`input lane:` (`-` for the global input), then known_at and each field, as f64 bits.\n" + HEADER)
        f.writelines(event_lines(v17_events_panel, [peps, cpi], lanes))


if __name__ == "__main__":  # pragma: no cover
    write(os.path.join(HERE, "golden"))
