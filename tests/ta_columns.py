"""Weir's side and the Pine transcription's side of each column the TradingView
fixture plots (`ta_fixture.COLUMNS`), for `tests/test_ta.py`."""

import numpy as np

import ta_pine_reference as pine
from weir import Price, Volume, signal, ta

# title -> (Weir expression builder over (o, h, l, c, v), Pine transcription over the same arrays).
# Multi-output indicators index their NamedTuple.
COLUMNS = {
    "in_open": (lambda o, h, l, c, v: o, lambda o, h, l, c, v: o),
    "in_high": (lambda o, h, l, c, v: h, lambda o, h, l, c, v: h),
    "in_low": (lambda o, h, l, c, v: l, lambda o, h, l, c, v: l),
    "in_close": (lambda o, h, l, c, v: c, lambda o, h, l, c, v: c),
    "sma_14": (lambda o, h, l, c, v: ta.sma(c, 14), lambda o, h, l, c, v: pine.sma(c, 14)),
    "sma_5": (lambda o, h, l, c, v: ta.sma(c, 5), lambda o, h, l, c, v: pine.sma(c, 5)),
    "ema_14": (lambda o, h, l, c, v: ta.ema(c, 14), lambda o, h, l, c, v: pine.ema(c, 14)),
    "ema_5": (lambda o, h, l, c, v: ta.ema(c, 5), lambda o, h, l, c, v: pine.ema(c, 5)),
    "rma_14": (lambda o, h, l, c, v: ta.rma(c, 14), lambda o, h, l, c, v: pine.rma(c, 14)),
    "rma_5": (lambda o, h, l, c, v: ta.rma(c, 5), lambda o, h, l, c, v: pine.rma(c, 5)),
    "tr_true": (lambda o, h, l, c, v: ta.tr(h, l, c, True), lambda o, h, l, c, v: pine.tr(h, l, c, True)),
    "tr_false": (lambda o, h, l, c, v: ta.tr(h, l, c), lambda o, h, l, c, v: pine.tr(h, l, c, False)),
    "atr_14": (lambda o, h, l, c, v: ta.atr(h, l, c, 14), lambda o, h, l, c, v: pine.atr(h, l, c, 14)),
    "atr_5": (lambda o, h, l, c, v: ta.atr(h, l, c, 5), lambda o, h, l, c, v: pine.atr(h, l, c, 5)),
    "rsi_14": (lambda o, h, l, c, v: ta.rsi(c, 14), lambda o, h, l, c, v: pine.rsi(c, 14)),
    "rsi_5": (lambda o, h, l, c, v: ta.rsi(c, 5), lambda o, h, l, c, v: pine.rsi(c, 5)),
    "stdev_20": (lambda o, h, l, c, v: ta.stdev(c, 20), lambda o, h, l, c, v: pine.stdev(c, 20)),
    "stdev_20_unbiased": (lambda o, h, l, c, v: ta.stdev(c, 20, False),
                          lambda o, h, l, c, v: pine.stdev(c, 20, False)),
    "stoch_14": (lambda o, h, l, c, v: ta.stoch(c, h, l, 14), lambda o, h, l, c, v: pine.stoch(c, h, l, 14)),
    "stoch_5": (lambda o, h, l, c, v: ta.stoch(c, h, l, 5), lambda o, h, l, c, v: pine.stoch(c, h, l, 5)),
    "cci_20": (lambda o, h, l, c, v: ta.cci(c, 20), lambda o, h, l, c, v: pine.cci(c, 20)),
    "cci_10": (lambda o, h, l, c, v: ta.cci(c, 10), lambda o, h, l, c, v: pine.cci(c, 10)),
    "wma_9": (lambda o, h, l, c, v: ta.wma(c, 9), lambda o, h, l, c, v: pine.wma(c, 9)),
    "wma_20": (lambda o, h, l, c, v: ta.wma(c, 20), lambda o, h, l, c, v: pine.wma(c, 20)),
    "pnr_10_19": (lambda o, h, l, c, v: ta.percentile_nearest_rank(c, 10, 19),
                  lambda o, h, l, c, v: pine.percentile_nearest_rank(c, 10, 19)),
    "pnr_20_7": (lambda o, h, l, c, v: ta.percentile_nearest_rank(c, 20, 7),
                 lambda o, h, l, c, v: pine.percentile_nearest_rank(c, 20, 7)),
}


def _multi(prefix, names, weir_fn, pine_fn):
    for j, name in enumerate(names):
        COLUMNS[f"{prefix}_{name}"] = ((lambda j: lambda *a: weir_fn(*a)[j])(j),
                                       (lambda j: lambda *a: pine_fn(*a)[j])(j))


_multi("macd_12_26_9", ("macd", "signal", "hist"), lambda o, h, l, c, v: ta.macd(c, 12, 26, 9),
       lambda o, h, l, c, v: pine.macd(c, 12, 26, 9))
_multi("macd_5_13_4", ("macd", "signal", "hist"), lambda o, h, l, c, v: ta.macd(c, 5, 13, 4),
       lambda o, h, l, c, v: pine.macd(c, 5, 13, 4))
_multi("bb_20_2", ("mid", "upper", "lower"), lambda o, h, l, c, v: ta.bb(c, 20, 2),
       lambda o, h, l, c, v: pine.bb(c, 20, 2))
_multi("bb_10_1p5", ("mid", "upper", "lower"), lambda o, h, l, c, v: ta.bb(c, 10, 1.5),
       lambda o, h, l, c, v: pine.bb(c, 10, 1.5))
_multi("kc_20_2_tr", ("mid", "upper", "lower"), lambda o, h, l, c, v: ta.kc(h, l, c, 20, 2),
       lambda o, h, l, c, v: pine.kc(c, h, l, c, 20, 2, True))
_multi("kc_10_1p5_range", ("mid", "upper", "lower"), lambda o, h, l, c, v: ta.kc(h, l, c, 10, 1.5, False),
       lambda o, h, l, c, v: pine.kc(c, h, l, c, 10, 1.5, False))
_multi("stochkd_14_3_3", ("k", "d"), lambda o, h, l, c, v: ta.stoch_kd(c, h, l, 14, 3, 3),
       lambda o, h, l, c, v: pine.stoch_kd(c, h, l, 14, 3, 3))
_multi("dmi_14_14", ("plus", "minus", "adx"), lambda o, h, l, c, v: ta.dmi(h, l, c, 14, 14),
       lambda o, h, l, c, v: pine.dmi(h, l, c, 14, 14))
_multi("dmi_5_10", ("plus", "minus", "adx"), lambda o, h, l, c, v: ta.dmi(h, l, c, 5, 10),
       lambda o, h, l, c, v: pine.dmi(h, l, c, 5, 10))



def _bb_ma(c, length, mult, ma):
    """ta.bb with another basis, as TradingView's Bollinger Bands indicator: the basis is
    `ma(c, length)` and the deviation stays `mult * ta.stdev(c, length)`."""
    basis = {"ema": pine.ema, "rma": pine.rma, "wma": pine.wma}[ma](c, length)
    dev = mult * pine.stdev(c, length)
    return basis, basis + dev, basis - dev


for _ma in ("ema", "rma", "wma"):
    _multi(f"bb_20_2_{_ma}", ("mid", "upper", "lower"), (lambda m: lambda o, h, l, c, v: ta.bb(c, 20, 2, ma=m))(_ma),
           (lambda m: lambda o, h, l, c, v: _bb_ma(c, 20, 2, m))(_ma))
_multi("stochkd_defaults", ("k", "d"), lambda o, h, l, c, v: ta.stoch_kd(c, h, l),
       lambda o, h, l, c, v: pine.stoch_kd(c, h, l, 14, 1, 3))


def gapped(close):
    """The close with bars `bar_index % 97 == 50` missing, as the Pine script's `cg`."""
    g = np.array(close, dtype=float)
    g[np.arange(len(g)) % 97 == 50] = np.nan
    return g


# Indicators of the gapped close (`cg` in the Pine script): title -> (Weir builder over `g`,
# the transcription with Weir's NaN rule, the transcription by Pine's manual, the indicator
# of the series with its NaN bars left out). Which of the last three TradingView reproduces
# is its NaN rule (`tests/test_ta.py`, `TradingView.test_nan_rule`).
GAP = {
    "gap_sma_14": (lambda g: ta.sma(g, 14), lambda g: pine.sma(g, 14), lambda g: pine.sma(g, 14), lambda g: pine.sma(g, 14)),
    "gap_ema_14": (lambda g: ta.ema(g, 14), lambda g: pine.ema(g, 14, True), lambda g: pine.ema(g, 14),
                   lambda g: pine.ema(g, 14)),
    "gap_rma_14": (lambda g: ta.rma(g, 14), lambda g: pine.rma(g, 14, True), lambda g: pine.rma(g, 14),
                   lambda g: pine.rma(g, 14)),
    "gap_rsi_14": (lambda g: ta.rsi(g, 14), lambda g: pine.rsi(g, 14, True), lambda g: pine.rsi(g, 14),
                   lambda g: pine.rsi(g, 14)),
    "gap_wma_9": (lambda g: ta.wma(g, 9), lambda g: pine.wma(g, 9), lambda g: pine.wma(g, 9), lambda g: pine.wma(g, 9)),
    "gap_stdev_20": (lambda g: ta.stdev(g, 20), lambda g: pine.stdev(g, 20), lambda g: pine.stdev(g, 20),
                     lambda g: pine.stdev(g, 20)),
}

NAMES = sorted(COLUMNS) + sorted(GAP)


def _build():
    @signal
    def all_columns(open: Price, high: Price, low: Price, close: Price, volume: Volume, cgap: Price):
        out = {name: COLUMNS[name][0](open, high, low, close, volume) for name in sorted(COLUMNS)}
        out.update({name: GAP[name][0](cgap) for name in sorted(GAP)})
        return out
    return all_columns


ALL = None


def _with_gap(data):
    return {**data, "cgap": gapped(data["close"])}


def weir_columns(data, engine="python"):
    """Every column's Weir values on ``data`` (a dict of open/high/low/close/volume arrays)."""
    global ALL
    if ALL is None:
        ALL = _build()
    out = ALL.backtest(**_with_gap(data), engine=engine)
    return {name: out[name].to_numpy() for name in NAMES}


def pine_columns(data):
    """The transcription of every column; the gapped ones with Weir's documented NaN rule."""
    args = (data["open"], data["high"], data["low"], data["close"], data["volume"])
    out = {name: np.asarray(COLUMNS[name][1](*args), dtype=float) for name in COLUMNS}
    g = gapped(data["close"])
    out.update({name: np.asarray(GAP[name][1](g), dtype=float) for name in GAP})
    return out


def skipping(fn, x):
    """``fn`` on ``x`` with its NaN values left out, put back on their bars, NaN on the NaN bars:
    Pine's documented rule for several built-ins ("na values in source are ignored")."""
    keep = ~np.isnan(x)
    out = np.full(len(x), np.nan)
    out[keep] = fn(x[keep])
    return out


def nan_rules(data):
    """For each gapped column, the candidate NaN rules: {title: {rule: values}}."""
    g = gapped(data["close"])
    rules = {}
    for name, (_, weir_rule, manual, plain) in GAP.items():
        skip = skipping(plain, g)
        hold = skip.copy()
        for i in range(1, len(hold)):  # the skipping rule, holding the last value on a NaN bar
            if np.isnan(g[i]) and not np.isnan(hold[i - 1]):
                hold[i] = hold[i - 1]
        rules[name] = {"weir": np.asarray(weir_rule(g), dtype=float), "manual": np.asarray(manual(g), dtype=float),
                       "skip": skip, "skip_hold": hold}
    return rules
