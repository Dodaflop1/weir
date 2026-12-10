"""Pine's reference-manual definitions of the `ta.*` functions, transcribed line for
line into plain Python loops (design 0019, D11, reference 3), as `pine_reference`
in case-studies/tradingview-strategies/ut_bot.py does for UT Bot.

NaN is Pine's `na`: arithmetic with it is `na`, a comparison with it is false,
`nz(x)` is 0 for `na`, and `x[i]` before the first bar is `na`.

One deliberate switch, `weir_na=True`, changes what `ta.ema` and `ta.rma` do with
an `na` input after they have started: the manual's recursion turns the state to
`na` and restarts (from the next value for the EMA, after `length` clean bars for
the RMA); Weir's output is NaN on that bar and the average carries on unchanged
(design 0019, §3.5). TradingView's own bars have no `na`, so its values can't
show the difference; the tests pin Weir's choice with `weir_na=True`.
"""

import math
from fractions import Fraction

import numpy as np

NA = math.nan


def na(x):
    return isinstance(x, float) and math.isnan(x)


def nz(x):
    return 0.0 if na(x) else x


def hist(x, i, k):
    """`x[k]` on bar `i`."""
    return x[i - k] if i - k >= 0 else NA


def pmax(*xs):
    """`math.max`: `na` if any argument is."""
    return NA if any(na(v) for v in xs) else max(xs)


def div(a, b):
    """Pine's `/`: IEEE division (x / 0 is ±inf and 0 / 0 is na, as in numpy)."""
    if na(a) or na(b):
        return NA
    if b == 0.0:
        return NA if a == 0.0 else math.copysign(math.inf, a) * math.copysign(1.0, b)
    return a / b


def change(x):
    return np.array([x[i] - hist(x, i, 1) for i in range(len(x))])


# --- ta.sma -------------------------------------------------------------------
def sma(x, n):
    """pine_sma: `sum := sum + x[i] / y` for i = 0 to y - 1."""
    out = np.full(len(x), NA)
    for i in range(len(x)):
        s = 0.0
        for k in range(n):
            s = s + hist(x, i, k) / n
        out[i] = s
    return out


# --- ta.ema -------------------------------------------------------------------
def ema(x, n, weir_na=False):
    """pine_ema: `sum := na(sum[1]) ? src : alpha * src + (1 - alpha) * nz(sum[1])`."""
    alpha = 2.0 / (n + 1)
    out, prev = np.full(len(x), NA), NA
    for i, src in enumerate(x):
        if weir_na and na(src):
            out[i] = NA          # Weir: NaN this bar, the state carries on
            continue
        s = src if na(prev) else alpha * src + (1 - alpha) * nz(prev)
        out[i], prev = s, s
    return out


# --- ta.rma -------------------------------------------------------------------
def rma(x, n, weir_na=False):
    """pine_rma: `sum := na(sum[1]) ? ta.sma(src, length) : alpha * src + (1 - alpha) * nz(sum[1])`."""
    alpha = 1.0 / n
    seed = sma(x, n)
    out, prev = np.full(len(x), NA), NA
    for i, src in enumerate(x):
        if weir_na and not na(prev) and na(src):
            out[i] = NA
            continue
        s = seed[i] if na(prev) else alpha * src + (1 - alpha) * nz(prev)
        out[i], prev = s, s
    return out


# --- ta.tr, ta.atr ------------------------------------------------------------
def tr(h, l, c, handle_na):
    """ta.tr(handle_na): `high - low` when the previous close is na and handle_na is true."""
    out = np.full(len(c), NA)
    for i in range(len(c)):
        pc = hist(c, i, 1)
        if na(pc):
            out[i] = h[i] - l[i] if handle_na else NA
        else:
            out[i] = pmax(h[i] - l[i], abs(h[i] - pc), abs(l[i] - pc))
    return out


def atr(h, l, c, n, weir_na=False):
    """ta.atr(length) = ta.rma(ta.tr(true), length)."""
    return rma(tr(h, l, c, True), n, weir_na)


# --- ta.rsi -------------------------------------------------------------------
def rsi(x, n, weir_na=False, guard=True):
    """ta.rsi: `u = math.max(x - x[1], 0)`, `d = math.max(x[1] - x, 0)`, up = rma(u), down = rma(d).

    With `guard=True`: `down == 0 ? 100 : up == 0 ? 0 : 100 - (100 / (1 + up / down))`, the
    guard of TradingView's "Relative Strength Index" indicator script, which `weir.ta`
    follows. With `guard=False`: the reference manual's `pine_rsi`,
    `rs = ta.rma(u, y) / ta.rma(d, y)`, `res = 100 - 100 / (1 + rs)`, which is na where
    both averages are 0 (a flat start) and 100 where only `down` is (rs = +inf)."""
    u = np.array([pmax(x[i] - hist(x, i, 1), 0.0) for i in range(len(x))])
    d = np.array([pmax(hist(x, i, 1) - x[i], 0.0) for i in range(len(x))])
    up, down = rma(u, n, weir_na), rma(d, n, weir_na)
    out = np.full(len(x), NA)
    for i in range(len(x)):
        if na(up[i]) or na(down[i]):
            continue
        if guard:
            out[i] = 100.0 if down[i] == 0 else 0.0 if up[i] == 0 else 100 - (100 / (1 + up[i] / down[i]))
        else:
            out[i] = 100 - 100 / (1 + div(up[i], down[i]))
    return out


# --- ta.macd ------------------------------------------------------------------
def macd(x, fast, slow, signal, weir_na=False):
    """ta.macd: `macdLine = ta.ema(src, fast) - ta.ema(src, slow)`, `signalLine = ta.ema(macdLine, sig)`."""
    line = ema(x, fast, weir_na) - ema(x, slow, weir_na)
    sig = ema(line, signal, weir_na)
    return line, sig, line - sig


# --- ta.stdev, ta.bb ----------------------------------------------------------
def _sum(fst, snd):
    """The manual's SUM: `fst + snd`, snapped to 0 within 1e-10."""
    res = fst + snd
    return 0.0 if abs(res) <= 1e-10 else res


def stdev(x, n, biased=True):
    """pine_stdev: the root of the mean squared deviation from ta.sma (biased); unbiased divides by n - 1."""
    avg = sma(x, n)
    out = np.full(len(x), NA)
    for i in range(len(x)):
        ss = 0.0
        for k in range(n):
            s = _sum(hist(x, i, k), -avg[i])
            ss = ss + s * s
        out[i] = math.sqrt(ss / (n if biased else n - 1)) if not na(ss) else NA
    return out


def bb(x, n, mult):
    """ta.bb: `basis = ta.sma(series, length)`, `dev = mult * ta.stdev(series, length)`."""
    basis = sma(x, n)
    dev = mult * stdev(x, n)
    return basis, basis + dev, basis - dev


# --- ta.kc --------------------------------------------------------------------
def kc(src, h, l, c, n, mult, use_true_range, weir_na=False):
    """ta.kc: `basis = ta.ema(series, length)`, `span = useTrueRange ? ta.tr : high - low`,
    `rangeEma = ta.ema(span, length)`."""
    basis = ema(src, n, weir_na)
    span = tr(h, l, c, False) if use_true_range else h - l
    range_ema = ema(span, n, weir_na)
    return basis, basis + range_ema * mult, basis - range_ema * mult


# --- ta.stoch -----------------------------------------------------------------
def lowest(x, n):
    return np.array([NA if i < n - 1 or any(na(v) for v in x[i - n + 1:i + 1]) else min(x[i - n + 1:i + 1])
                     for i in range(len(x))])


def highest(x, n):
    return np.array([NA if i < n - 1 or any(na(v) for v in x[i - n + 1:i + 1]) else max(x[i - n + 1:i + 1])
                     for i in range(len(x))])


def stoch(src, h, l, n):
    """ta.stoch: `100 * (close - lowest(low, length)) / (highest(high, length) - lowest(low, length))`."""
    lo, hi = lowest(l, n), highest(h, n)
    return np.array([div(100 * (src[i] - lo[i]), hi[i] - lo[i]) for i in range(len(src))])


def stoch_kd(src, h, l, n, smooth_k, d):
    """The Stochastic indicator: `k = ta.sma(ta.stoch(close, high, low, periodK), smoothK)`, `d = ta.sma(k, periodD)`."""
    k = sma(stoch(src, h, l, n), smooth_k)
    return k, sma(k, d)


# --- ta.cci -------------------------------------------------------------------
def dev(x, n):
    """pine_dev: `mean = ta.sma(source, length)`, `sum := sum + math.abs(source[i] - mean)`, `sum / length`."""
    mean = sma(x, n)
    out = np.full(len(x), NA)
    for i in range(len(x)):
        s = 0.0
        for k in range(n):
            s = s + abs(hist(x, i, k) - mean[i])
        out[i] = s / n
    return out


def cci(x, n):
    """ta.cci: `(src - ta.sma(src, length)) / (0.015 * ta.dev(src, length))`."""
    ma, d = sma(x, n), dev(x, n)
    return np.array([div(x[i] - ma[i], 0.015 * d[i]) for i in range(len(x))])


# --- ta.wma -------------------------------------------------------------------
def wma(x, n):
    """pine_wma: `weight = (y - i) * y`, `norm := norm + weight`, `sum := sum + x[i] * weight`, `sum / norm`."""
    out = np.full(len(x), NA)
    for i in range(len(x)):
        norm = s = 0.0
        for k in range(n):
            weight = (n - k) * n
            norm = norm + weight
            s = s + hist(x, i, k) * weight
        out[i] = s / norm
    return out


# --- ta.dmi -------------------------------------------------------------------
def dmi(h, l, c, di_len, adx_len, weir_na=False):
    """ta.dmi, as the manual's example of the DMI indicator writes it (Wilder's definitions)."""
    up, down = change(h), -change(l)
    plus_dm = np.array([NA if na(u) else (u if (u > dn and u > 0) else 0.0) for u, dn in zip(up, down)])
    minus_dm = np.array([NA if na(dn) else (dn if (dn > u and dn > 0) else 0.0) for u, dn in zip(up, down)])
    trur = rma(tr(h, l, c, False), di_len, weir_na)
    plus = fixnan(np.array([div(100 * a, b) for a, b in zip(rma(plus_dm, di_len, weir_na), trur)]))
    minus = fixnan(np.array([div(100 * a, b) for a, b in zip(rma(minus_dm, di_len, weir_na), trur)]))
    total = plus + minus
    ratio = np.array([div(abs(p - m), 1.0 if s == 0 else s) for p, m, s in zip(plus, minus, total)])
    return plus, minus, 100 * rma(ratio, adx_len, weir_na)


def fixnan(x):
    out, last = np.full(len(x), NA), NA
    for i, v in enumerate(x):
        if not na(v):
            last = v
        out[i] = last
    return out


# --- ta.percentile_nearest_rank ----------------------------------------------
def percentile_nearest_rank(x, n, percentage):
    """The nearest rank: the value at sorted position ceil(percentage / 100 * n), 1-based (the
    smallest for 0), with the percentage read as the decimal written (exact rationals)."""
    out = np.full(len(x), NA)
    p = Fraction(str(percentage)) / 100
    for i in range(n - 1, len(x)):
        w = x[i - n + 1:i + 1]
        if any(na(v) for v in w):
            continue
        rank = math.ceil(p * n)
        out[i] = sorted(w)[max(rank, 1) - 1]
    return out
