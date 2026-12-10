"""The fixed series behind `weir.ta`'s references (design 0019, §6.3), and the
Pine script that plots TradingView's values on it.

    python tests/ta_fixture.py --write-series   # once: wrote tests/fixtures/ta/series.csv (refuses to overwrite)
    python tests/ta_fixture.py --write-pine     # writes tests/fixtures/ta/tradingview_reference.pine

`series.csv` is 600 synthetic bars, no market data: a seeded random walk on a
0.01 grid that starts with 16 equal closes (a flat start for RSI), with runs of
equal closes, 40 bars where open, high, low and close are all equal (bars 200 to
239), a gap up at bar 300 and a gap down at bar 400. It is committed, so the
values never depend on numpy's generators.

`tradingview_reference.pine` embeds those bars as `array.from(...)` literals,
turns them into series bar by bar on any chart with at least 600 bars, and plots
every `ta.*` output in `COLUMNS` (its plot titles are the CSV's column names),
some of them on a copy of the close with bars missing (the `gap_*` columns, for
the NaN rules), plus one check of Pine's chart-bound built-ins (`ta.atr`, `ta.tr`, `ta.kc`,
`ta.dmi`, which read the chart's own high, low and close and can't be given our
series) against their reference-manual definitions on the chart's own bars.
`tests/test_ta.py` checks the committed script is exactly what this file renders.
"""

import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURES = os.path.join(HERE, "fixtures", "ta")
SERIES = os.path.join(FIXTURES, "series.csv")
PINE = os.path.join(FIXTURES, "tradingview_reference.pine")
N_BARS = 600
FLAT_START, FLAT = 16, (200, 240)
GAP_UP, GAP_DOWN = 300, 400


def generate():
    """The series as first generated (kept to document it; the CSV is the source of truth)."""
    rng = np.random.default_rng(20261210)
    o, h, l, c, v = (np.zeros(N_BARS) for _ in range(5))
    runs = {60: 4, 121: 5, 333: 3, 452: 4, 521: 3}
    run_left = 0
    prev = 100.0
    for i in range(N_BARS):
        if i < FLAT_START:
            op = cl = 100.0
        elif FLAT[0] <= i < FLAT[1]:
            op = cl = prev
        else:
            op = prev
            if i == GAP_UP:
                op = round(prev * 1.08, 2)
            elif i == GAP_DOWN:
                op = round(prev * 0.92, 2)
            elif rng.random() < 0.1:
                op = round(prev + rng.normal(0, 0.2), 2)
            if i in runs:
                run_left = runs[i]
            if run_left > 0:
                cl, run_left = prev, run_left - 1
            else:
                cl = round(op * math.exp(rng.normal(0, 0.012)), 2)
        if FLAT[0] <= i < FLAT[1]:
            hi = lo = cl
        else:
            hi = round(max(op, cl) + abs(rng.normal(0, 0.35)), 2)
            lo = round(min(op, cl) - abs(rng.normal(0, 0.35)), 2)
        o[i], h[i], l[i], c[i] = op, hi, lo, cl
        v[i] = float(int(rng.integers(1_000, 50_000)))
        prev = cl
    return o, h, l, c, v


def write_series():
    if os.path.exists(SERIES):
        raise SystemExit(f"{SERIES} exists: the fixture is generated once and never regenerated")
    os.makedirs(FIXTURES, exist_ok=True)
    o, h, l, c, v = generate()
    with open(SERIES, "w", newline="\n", encoding="utf-8") as f:
        f.write("bar,open,high,low,close,volume\n")
        for i in range(N_BARS):
            f.write(f"{i},{o[i]:.2f},{h[i]:.2f},{l[i]:.2f},{c[i]:.2f},{v[i]:.1f}\n")


def load_series():
    """``{"open": ..., "high": ..., "low": ..., "close": ..., "volume": ...}``, float64 arrays."""
    with open(SERIES, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in ("open", "high", "low", "close", "volume")}


def series_text():
    """The series' values as written in the CSV (and so in the Pine literals)."""
    with open(SERIES, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return {k: [r[k] for r in rows] for k in ("open", "high", "low", "close", "volume")}


# The plotted columns: CSV title -> the Pine expression plotted. Weir's side of each is
# `tests/test_ta.py`'s `weir_column`. `pli_*` and `median_*` settle D3's open question.
COLUMNS = [
    ("bar", "bar_index"),
    ("in_open", "o"), ("in_high", "h"), ("in_low", "l"), ("in_close", "c"),
    ("sma_14", "ta.sma(c, 14)"), ("sma_5", "ta.sma(c, 5)"),
    ("ema_14", "ta.ema(c, 14)"), ("ema_5", "ta.ema(c, 5)"),
    ("rma_14", "ta.rma(c, 14)"), ("rma_5", "ta.rma(c, 5)"),
    ("tr_true", "tr_true"), ("tr_false", "tr_false"),
    ("atr_14", "atr_14"), ("atr_5", "atr_5"),
    ("rsi_14", "ta.rsi(c, 14)"), ("rsi_5", "ta.rsi(c, 5)"),
    ("macd_12_26_9_macd", "m1"), ("macd_12_26_9_signal", "s1"), ("macd_12_26_9_hist", "h1"),
    ("macd_5_13_4_macd", "m2"), ("macd_5_13_4_signal", "s2"), ("macd_5_13_4_hist", "h2"),
    ("stdev_20", "ta.stdev(c, 20)"), ("stdev_20_unbiased", "ta.stdev(c, 20, false)"),
    ("bb_20_2_mid", "bm1"), ("bb_20_2_upper", "bu1"), ("bb_20_2_lower", "bl1"),
    ("bb_10_1p5_mid", "bm2"), ("bb_10_1p5_upper", "bu2"), ("bb_10_1p5_lower", "bl2"),
    ("kc_20_2_tr_mid", "km1"), ("kc_20_2_tr_upper", "ku1"), ("kc_20_2_tr_lower", "kl1"),
    ("kc_10_1p5_range_mid", "km2"), ("kc_10_1p5_range_upper", "ku2"), ("kc_10_1p5_range_lower", "kl2"),
    ("stoch_14", "ta.stoch(c, h, l, 14)"), ("stoch_5", "ta.stoch(c, h, l, 5)"),
    ("stochkd_14_3_3_k", "sk"), ("stochkd_14_3_3_d", "sd"),
    ("cci_20", "ta.cci(c, 20)"), ("cci_10", "ta.cci(c, 10)"),
    ("wma_9", "ta.wma(c, 9)"), ("wma_20", "ta.wma(c, 20)"),
    ("dmi_14_14_plus", "dp1"), ("dmi_14_14_minus", "dn1"), ("dmi_14_14_adx", "da1"),
    ("dmi_5_10_plus", "dp2"), ("dmi_5_10_minus", "dn2"), ("dmi_5_10_adx", "da2"),
    ("pnr_10_19", "ta.percentile_nearest_rank(c, 10, 19)"), ("pnr_20_7", "ta.percentile_nearest_rank(c, 20, 7)"),
    ("pli_10_19", "ta.percentile_linear_interpolation(c, 10, 19)"),
    ("pli_20_25", "ta.percentile_linear_interpolation(c, 20, 25)"),
    ("median_10", "ta.median(c, 10)"), ("median_9", "ta.median(c, 9)"),
    ("gap_sma_14", "ta.sma(cg, 14)"), ("gap_ema_14", "ta.ema(cg, 14)"), ("gap_rma_14", "ta.rma(cg, 14)"),
    ("gap_rsi_14", "ta.rsi(cg, 14)"), ("gap_wma_9", "ta.wma(cg, 9)"), ("gap_stdev_20", "ta.stdev(cg, 20)"),
    ("chk", "chk"),
]
CHECKS = ("chk",)

PINE_HEAD = """\
// This Pine Script code is subject to the terms of the MIT License (the license of Weir).
// Weir's TradingView reference for `weir.ta` (design 0019, section 6.3).
// Generated by tests/ta_fixture.py from tests/fixtures/ta/series.csv: don't edit it by hand.
//
// It replaces the chart's bars by Weir's fixed synthetic series ({n} bars, no market data)
// and plots every ta.* output that tests/test_ta.py compares with weir.ta. Add it to any
// chart with at least {n} bars, then use "Export chart data".
// The chk column checks the chart-bound built-ins (ta.atr, ta.tr, ta.kc, ta.dmi)
// against their reference-manual definitions on the chart's own bars: the largest
// relative difference, 0 where they agree (1 where only one of the two is na).
// The gap_* columns run a copy of the close with bars missing, for the NaN rules.
//@version=6
indicator("Weir ta reference", shorttitle = "weir-ta", overlay = false, precision = 10)

N = {n}
var array<float> O = array.new<float>()
var array<float> H = array.new<float>()
var array<float> L = array.new<float>()
var array<float> C = array.new<float>()
var array<float> V = array.new<float>()
if barstate.isfirst
"""

PINE_BODY = """
float o = na
float h = na
float l = na
float c = na
float v = na
if bar_index < N
    o := array.get(O, bar_index)
    h := array.get(H, bar_index)
    l := array.get(L, bar_index)
    c := array.get(C, bar_index)
    v := array.get(V, bar_index)

// The reference manual's definitions of the chart-bound built-ins, on any series.
f_tr(hh, ll, cc, handle_na) =>
    pc = cc[1]
    na(pc) ? (handle_na ? hh - ll : na) : math.max(hh - ll, math.abs(hh - pc), math.abs(ll - pc))

f_atr(hh, ll, cc, len) =>
    ta.rma(f_tr(hh, ll, cc, true), len)

f_kc(src, hh, ll, cc, len, mult, use_tr) =>
    basis = ta.ema(src, len)
    tru = f_tr(hh, ll, cc, false)
    span = use_tr ? tru : hh - ll
    range_ema = ta.ema(span, len)
    [basis, basis + range_ema * mult, basis - range_ema * mult]

f_dmi(hh, ll, cc, di_len, adx_len) =>
    up = ta.change(hh)
    down = -ta.change(ll)
    plus_dm = na(up) ? na : (up > down and up > 0 ? up : 0)
    minus_dm = na(down) ? na : (down > up and down > 0 ? down : 0)
    trur = ta.rma(f_tr(hh, ll, cc, false), di_len)
    plus = fixnan(100 * ta.rma(plus_dm, di_len) / trur)
    minus = fixnan(100 * ta.rma(minus_dm, di_len) / trur)
    sum = plus + minus
    adx = 100 * ta.rma(math.abs(plus - minus) / (sum == 0 ? 1 : sum), adx_len)
    [plus, minus, adx]

f_rel(a, b) =>
    na(a) != na(b) ? 1.0 : na(a) ? 0.0 : math.abs(a - b) / math.max(math.abs(b), 1e-300)

// Our close with bars missing (bar_index % 97 == 50), for the NaN rules.
float cg = c
if bar_index % 97 == 50
    cg := na

// Our series.
tr_true = f_tr(h, l, c, true)
tr_false = f_tr(h, l, c, false)
atr_14 = f_atr(h, l, c, 14)
atr_5 = f_atr(h, l, c, 5)
[m1, s1, h1] = ta.macd(c, 12, 26, 9)
[m2, s2, h2] = ta.macd(c, 5, 13, 4)
[bm1, bu1, bl1] = ta.bb(c, 20, 2)
[bm2, bu2, bl2] = ta.bb(c, 10, 1.5)
[km1, ku1, kl1] = f_kc(c, h, l, c, 20, 2, true)
[km2, ku2, kl2] = f_kc(c, h, l, c, 10, 1.5, false)
sk = ta.sma(ta.stoch(c, h, l, 14), 3)
sd = ta.sma(sk, 3)
[dp1, dn1, da1] = f_dmi(h, l, c, 14, 14)
[dp2, dn2, da2] = f_dmi(h, l, c, 5, 10)

// The chart's own bars: the built-ins against the definitions above.
[cp1, cn1, ca1] = ta.dmi(14, 14)
[cp2, cn2, ca2] = f_dmi(high, low, close, 14, 14)
[ck1, cu1, cl1] = ta.kc(close, 20, 2, true)
[ck2, cu2, cl2] = f_kc(close, high, low, close, 20, 2, true)
[ck3, cu3, cl3] = ta.kc(close, 10, 1.5, false)
[ck4, cu4, cl4] = f_kc(close, high, low, close, 10, 1.5, false)
float chk = math.max(f_rel(ta.atr(14), f_atr(high, low, close, 14)), f_rel(ta.atr(5), f_atr(high, low, close, 5)), f_rel(ta.tr(true), f_tr(high, low, close, true)), f_rel(ta.tr(false), f_tr(high, low, close, false)), f_rel(ta.tr, f_tr(high, low, close, false)))
chk := math.max(chk, f_rel(cp1, cp2), f_rel(cn1, cn2), f_rel(ca1, ca2))
chk := math.max(chk, f_rel(ck1, ck2), f_rel(cu1, cu2), f_rel(cl1, cl2), f_rel(ck3, ck4), f_rel(cu3, cu4), f_rel(cl3, cl4))

"""


def render_pine():
    text = series_text()
    out = [PINE_HEAD.format(n=N_BARS)]
    for name, key in (("O", "open"), ("H", "high"), ("L", "low"), ("C", "close"), ("V", "volume")):
        vals = text[key]
        for k in range(0, len(vals), 100):
            out.append(f"    array.concat({name}, array.from({', '.join(vals[k:k + 100])}))\n")
    out.append(PINE_BODY)
    for title, expr in COLUMNS:
        out.append(f'plot({expr}, title = "{title}")\n')
    return "".join(out)


def write_pine():
    with open(PINE, "w", newline="\n", encoding="utf-8") as f:
        f.write(render_pine())


if __name__ == "__main__":
    if "--write-series" in sys.argv:
        write_series()
    if "--write-pine" in sys.argv:
        write_pine()
