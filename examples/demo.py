"""Why Weir exists, in three charts.

    python examples/demo.py                 # ~10 seconds; writes three SVG charts to a temporary
                                            # directory, prints where, and prints a summary
    python examples/demo.py --out charts/   # writes them to charts/ instead

The charts in the README are committed as docs/demo_*.svg. To regenerate them,
run ``python examples/demo.py --out docs``. Timings differ between runs, so
docs/demo_speed.svg changes every time: commit it only when you mean to.

1. The backtest that lies. On a pure random walk, which no strategy can
   predict, one common pandas bug makes a strategy look like a money machine.
   Weir refuses to compile the same bug.
2. Backtest vs live. A typical hand-written live loop trades differently from
   the research backtest. Weir's live positions equal its backtest, bit for bit.
3. Speed. The cost of updating the signal when one new tick arrives.
"""

import argparse
import os
import sys
import tempfile
import time
from collections import deque

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

import weir  # noqa: E402
from weir import Price, Ratio, WeirError, clip, ema, rolling_std, sign, signal, zscore  # noqa: E402
from svgplot import hbar_chart, line_chart  # noqa: E402

parser = argparse.ArgumentParser(description="Why Weir exists, in three charts.")
parser.add_argument("--out", metavar="DIR",
                    help="where to write the SVG charts (default: a new temporary directory; "
                         "--out docs regenerates the README's charts)")
OUT = parser.parse_args().out or tempfile.mkdtemp(prefix="weir-demo-")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # µ and × on Windows consoles
os.makedirs(OUT, exist_ok=True)
CHARTS = ("demo_lookahead.svg", "demo_parity.svg", "demo_speed.svg")


def sharpe(pnl, periods_per_year):
    pnl = pnl[np.isfinite(pnl)]
    return pnl.mean() / pnl.std() * np.sqrt(periods_per_year)


# =============================================================================
# 1. The backtest that lies
# =============================================================================
# Ten years of daily closes from a pure random walk: tomorrow's return is
# independent of everything before it, so the only honest Sharpe ratio is ~0.
rng = np.random.default_rng(11)
T = 2520
close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, T)))
next_ret = np.append(close[1:] / close[:-1] - 1, np.nan)  # used ONLY to score P&L

# The research version: mean reversion against a *smoothed* price. The
# centred window (a common way to smooth) quietly uses the next 10 days.
s = pd.Series(close)
z_pd = (s - s.rolling(20, center=True).mean()) / s.rolling(20, center=True).std()
pos_pd = (-z_pd).clip(-2, 2).fillna(0).to_numpy()
pnl_pd = pos_pd * next_ret

# The same idea in Weir: it does not compile.
try:
    @signal
    def smoothed_mean_rev(close: Price) -> Ratio:
        z = (close - close.rolling(20, center=True).mean()) / close.rolling(20, center=True).std()
        return -clip(z, -2.0, 2.0)
    compile_error = None
except WeirError as e:
    compile_error = e

# The honest version the compiler steers you to: a trailing window.
@signal
def mean_rev(close: Price) -> Ratio:
    return -clip(zscore(close, 20), -2.0, 2.0)


pos_w = np.nan_to_num(mean_rev.backtest(close=close))
pnl_w = pos_w * next_ret
sr_pd, sr_w = sharpe(pnl_pd, 252), sharpe(pnl_w, 252)
eq_pd, eq_w = np.nancumsum(pnl_pd) * 100, np.nancumsum(pnl_w) * 100

line_chart(
    os.path.join(OUT, "demo_lookahead.svg"),
    "1 · The backtest that lies",
    "The same mean-reversion idea on a pure random walk, where no strategy can have a real edge",
    np.arange(T) / 252,
    [("pandas, centred smoothing window", eq_pd, 2, f"pandas: Sharpe {sr_pd:.2f}\nfake: it peeks 10 days ahead"),
     ("Weir, trailing window", eq_w, 1, f"Weir: Sharpe {sr_w:.2f}\nthe truth: no edge")],
    "Cumulative return (%)", "Years", f"pandas Sharpe {sr_pd:.2f}, Weir Sharpe {sr_w:.2f}",
)

# =============================================================================
# 2. Backtest vs live
# =============================================================================
# 20 trading days of 1-minute bars with a few missing ticks (data gaps).
rng = np.random.default_rng(5)
N = 20 * 390
px = 50 * np.exp(np.cumsum(rng.normal(0, 4e-4, N)))
px[rng.random(N) < 0.003] = np.nan
SPAN = 30

# Research backtest in pandas (default settings, as most notebooks have them).
p = pd.Series(px)
z = (p - p.ewm(span=SPAN).mean()) / p.rolling(SPAN).std()
research_pos = np.nan_to_num(-np.sign(z.to_numpy()))


# The live loop an engineer writes to "do the same thing" tick by tick.
def hand_written_live(prices):
    alpha, e, window, pos, out = 2 / (SPAN + 1), None, deque(maxlen=SPAN), 0.0, []
    for price in prices:
        if np.isnan(price):  # data gap: keep the current position
            out.append(pos)
            continue
        e = price if e is None else alpha * price + (1 - alpha) * e
        window.append(price)
        if len(window) == SPAN:
            pos = -np.sign((price - e) / np.std(window, ddof=1))
        out.append(pos)
    return np.array(out)


live_pos = hand_written_live(px)
diff_hand = int(np.sum(research_pos != live_pos))


# Weir: one definition, run both ways.
@signal
def intraday(close: Price) -> Ratio:
    return -sign((close - ema(close, SPAN)) / rolling_std(close, SPAN))


w_back = intraday.backtest(close=px)
live = intraday.live()
w_live = np.array([live.update(v) for v in px])
assert np.array_equal(w_back, w_live, equal_nan=True), "Weir backtest and live differ"
diff_weir = int(np.sum(np.nan_to_num(w_back) != np.nan_to_num(w_live)))

ret1 = np.append(px[1:] / px[:-1] - 1, np.nan)
pnl_research, pnl_live = np.nansum(research_pos * ret1) * 100, np.nansum(live_pos * ret1) * 100

hbar_chart(
    os.path.join(OUT, "demo_parity.svg"),
    "2 · Backtest vs live",
    f"Minutes (of {N:,}) where the live position differs from the backtest, same signal and same data",
    [("pandas backtest + hand-written live loop", diff_hand, f"{diff_hand:,} minutes ({diff_hand / N:.0%})", 2),
     ("Weir backtest + Weir live", diff_weir, "0, identical bit for bit", 1)],
    "Minutes with a different position (more is worse)",
    f"{diff_hand} differing minutes for the hand-written loop, {diff_weir} for Weir",
)

# =============================================================================
# 3. Speed: one new tick -> one signal value
# =============================================================================
# pandas has no incremental mode, so live code recomputes on a trailing buffer.
buf = deque(px[:400], maxlen=400)
t0 = time.perf_counter()
M = 300
for v in px[400:400 + M]:
    buf.append(v)
    b = pd.Series(buf)
    _ = ((b - b.ewm(span=SPAN).mean()) / b.rolling(SPAN).std()).iat[-1]
t_pandas = (time.perf_counter() - t0) / M

live = intraday.live()
t0 = time.perf_counter()
for v in px:
    live.update(v)
t_weir_py = (time.perf_counter() - t0) / N

long = np.tile(px, 25)
t0 = time.perf_counter()
intraday.live().warmup(close=long)
t_weir_core = (time.perf_counter() - t0) / len(long)

us = lambda t: f"{t * 1e6:,.0f} µs" if t >= 1e-5 else (f"{t * 1e6:.1f} µs" if t >= 1e-6 else f"{t * 1e9:.0f} ns")  # noqa: E731
hbar_chart(
    os.path.join(OUT, "demo_speed.svg"),
    "3 · Updating the signal when one new tick arrives",
    f"Time per tick (lower is better). Weir is {t_pandas / t_weir_py:,.0f}× faster from Python, "
    f"{t_pandas / t_weir_core:,.0f}× inside the engine",
    [("pandas (recompute on a trailing buffer)", t_pandas * 1e6, us(t_pandas), 2),
     ("Weir, called from Python", t_weir_py * 1e6, us(t_weir_py), 1),
     ("Weir, engine only (Rust)", t_weir_core * 1e6, us(t_weir_core), 1)],
    "Microseconds per tick",
    f"pandas {us(t_pandas)}, Weir {us(t_weir_py)} via Python, {us(t_weir_core)} in the engine",
)

# =============================================================================
print("1. THE BACKTEST THAT LIES (random walk: the true Sharpe is ~0)")
print(f"   pandas, centred window : Sharpe {sr_pd:5.2f}   total {eq_pd[-1]:7.1f}%   <- fake")
print(f"   Weir, trailing window  : Sharpe {sr_w:5.2f}   total {eq_w[-1]:7.1f}%")
print("   Weir's compiler on the pandas version:")
print("   " + str(compile_error).strip().split("\n\n")[0].replace("\n", "\n   "))
print()
print("2. BACKTEST VS LIVE (same signal, same data)")
print(f"   pandas backtest vs hand-written live loop: {diff_hand:,} of {N:,} minutes differ "
      f"({diff_hand / N:.1%}); P&L {pnl_research:+.2f}% backtest vs {pnl_live:+.2f}% live")
print(f"   Weir backtest vs Weir live:                {diff_weir} minutes differ (bit-identical)")
print()
print("3. ONE NEW TICK -> ONE SIGNAL VALUE")
print(f"   pandas recompute: {us(t_pandas)}   Weir via Python: {us(t_weir_py)}   Weir engine: {us(t_weir_core)}")
print(f"\nwrote {', '.join(CHARTS)} to {OUT}  (engine: {weir.engine()})")
