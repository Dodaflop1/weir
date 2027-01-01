"""What each Pine built-in becomes (design 0033, §3.3 and §3.4): data, so that coverage can be listed and tested.

**Private** (design 0042, D2): this path, and what is here, may change in any release. Use ``from weir import pine``.
"""

from __future__ import annotations

from dataclasses import dataclass

# How an argument is written: a series, a whole number, a number, True/False, or a condition (made NaN-free)
S, N, F, B, C = "series", "whole number", "number", "flag", "condition"


@dataclass(frozen=True)
class Row:
    """One form of a built-in: its arguments ``(name, kind[, default])``, the Weir text with ``{name}`` holes
    (``{on}`` is where a clock goes), the unit of the result (an argument's name, or "Price", "Ratio", "Bool"), whether it keeps history, the names it
    imports, and the outputs of a tuple."""
    args: tuple
    weir: str
    unit: str
    history: bool = True
    uses: tuple = ("ta",)
    outputs: int = 1
    timeframe: str = ""            # the higher timeframe its own bars come from

    @property
    def names(self) -> tuple:
        return tuple(a[0] for a in self.args)


_X, _LEN = ("source", S), ("length", N)
HLC = "high, low, close, "


def _op(args, weir, unit, *uses, history=True):
    return Row(args, weir, unit, history, uses)


FUNCTIONS: dict[str, tuple] = {
    # weir.ta, each with its "tradingview" convention; Pine's implicit series written out
    "ta.sma": (Row((_X, _LEN), "ta.sma({source}, {length}{on})", "source"),),
    "ta.ema": (Row((_X, _LEN), "ta.ema({source}, {length}{on})", "source"),),
    "ta.rma": (Row((_X, _LEN), "ta.rma({source}, {length}{on})", "source"),),
    "ta.wma": (Row((_X, _LEN), "ta.wma({source}, {length}{on})", "source"),),
    "ta.rsi": (Row((_X, _LEN), "ta.rsi({source}, {length}{on})", "Ratio"),),
    "ta.atr": (Row((_LEN,), "ta.atr(" + HLC + "{length}{on})", "Price"),),
    "ta.tr": (Row((("handle_na", B, False),), "ta.tr(" + HLC + "{handle_na}{on})", "Price"),),
    "ta.stdev": (Row((_X, _LEN, ("biased", B, True)), "ta.stdev({source}, {length}, {biased}{on})", "source"),),
    "ta.cci": (Row((_X, _LEN), "ta.cci({source}, {length}{on})", "Ratio"),),
    "ta.stoch": (Row((_X, ("high", S), ("low", S), _LEN), "ta.stoch({source}, {high}, {low}, {length}{on})", "Ratio"),),
    "ta.macd": (Row((_X, ("fastlen", N), ("slowlen", N), ("siglen", N)),
                    "ta.macd({source}, {fastlen}, {slowlen}, {siglen}{on})", "source", outputs=3),),
    "ta.bb": (Row((("series", S), _LEN, ("mult", F)), "ta.bb({series}, {length}, {mult}{on})", "series", outputs=3),),
    "ta.kc": (Row((("series", S), _LEN, ("mult", F), ("useTrueRange", B, True)),
                  "ta.kc(" + HLC + "{length}, {mult}, {useTrueRange}, series={series}{on})", "series", outputs=3),),
    "ta.dmi": (Row((("diLength", N), ("adxSmoothing", N)), "ta.dmi(" + HLC + "{diLength}, {adxSmoothing}{on})", "Ratio",
                   outputs=3),),
    "ta.percentile_nearest_rank": (Row((_X, _LEN, ("percentage", F)),
                                       "ta.percentile_nearest_rank({source}, {length}, {percentage}{on})", "source"),),
    # Weir's own operators
    "ta.highest": (_op((_X, _LEN), "rolling_max({source}, {length}{on})", "source", "rolling_max"),
                   _op((_LEN,), "rolling_max(high, {length}{on})", "Price", "rolling_max")),
    "ta.lowest": (_op((_X, _LEN), "rolling_min({source}, {length}{on})", "source", "rolling_min"),
                  _op((_LEN,), "rolling_min(low, {length}{on})", "Price", "rolling_min")),
    "ta.change": (_op((_X, ("length", N, 1)), "diff({source}, {length}{on})", "source", "diff"),),
    "ta.mom": (_op((_X, _LEN), "diff({source}, {length}{on})", "source", "diff"),),
    "ta.roc": (_op((_X, _LEN), "(100.0 * diff({source}, {length}{on}) / lag({source}, {length}{on}))", "Ratio", "diff",
                   "lag"),),
    "ta.dev": (_op((_X, _LEN), "rolling_meandev({source}, {length}{on})", "source", "rolling_meandev"),),
    "ta.cum": (_op((_X,), "cumsum({source}{on})", "source", "cumsum"),),
    "ta.crossover": (_op((("source1", S), ("source2", S)), "crossover({source1}, {source2}{on})", "Bool", "crossover"),),
    "ta.crossunder": (_op((("source1", S), ("source2", S)), "crossunder({source1}, {source2}{on})", "Bool",
                          "crossunder"),),
    "ta.cross": (_op((("source1", S), ("source2", S)), "(known(crossover({source1}, {source2}{on})) | "
                     "known(crossunder({source1}, {source2}{on})))", "Bool", "crossover", "crossunder", "known"),),
    "ta.barssince": (_op((("condition", C),), "bars_since({condition}{on})", "Ratio", "bars_since"),),
    "ta.valuewhen": (_op((("condition", C), _X, ("occurrence", N)), "valuewhen({condition}, {source}{on})", "source",
                         "valuewhen"),),
    "math.sum": (_op((_X, _LEN), "rolling_sum({source}, {length}{on})", "source", "rolling_sum"),),
    "fixnan": (_op((_X,), "ffill({source}{on})", "source", "ffill"),),
    # no history
    "nz": (_op((_X, ("replacement", S)), "fillna({source}, {replacement})", "same", "fillna", history=False),
           _op((_X,), "fillna({source}, 0.0)", "source", "fillna", history=False)),
    "na": (_op((_X,), "isnan({source})", "Bool", "isnan", history=False),),
    "math.abs": (_op((("number", S),), "abs({number})", "number", history=False),),
    "math.log": (_op((("number", S),), "log({number})", "pure", "log", history=False),),
    "math.exp": (_op((("number", S),), "exp({number})", "pure", "exp", history=False),),
    "math.sqrt": (_op((("number", S),), "sqrt({number})", "root", "sqrt", history=False),),
    "math.sign": (_op((("number", S),), "sign({number})", "Ratio", "sign", history=False),),
    "math.floor": (_op((("number", S),), "floor({number})", "number", "floor", history=False),),
    "math.ceil": (_op((("number", S),), "ceil({number})", "number", "ceil", history=False),),
    "math.pow": (_op((("base", S), ("exponent", F)), "({base}) ** {exponent}", "power", history=False),),
}
# averages, extremes and sums over a window: Pine's manual has them skip `na` values, `weir.ta` is NaN while one is inside
WINDOWS = {"ta.sma", "ta.ema", "ta.rma", "ta.wma", "ta.rsi", "ta.stdev", "ta.cci", "ta.stoch", "ta.macd", "ta.bb", "ta.kc",
           "ta.percentile_nearest_rank", "ta.highest", "ta.lowest", "ta.dev", "ta.cum", "math.sum"}
# any number of arguments of one unit, folded from the left
VARIADIC = {"math.max": ("maximum", "max"), "math.min": ("minimum", "min"), "math.avg": (None, None)}

# functions of import-time constants: the Python text of a call on them
CONSTANT = {"math.abs": "abs({0})", "math.max": "max({args})", "math.min": "min({args})", "math.sqrt": "math.sqrt({0})",
            "math.log": "math.log({0})", "math.exp": "math.exp({0})", "math.floor": "math.floor({0})",
            "math.ceil": "math.ceil({0})", "math.round": "math.floor({0} + 0.5)", "math.pow": "float({0}) ** {1}",
            "int": "int({0})", "float": "float({0})", "nz": "{0}"}

# what a refusal suggests instead
NEAREST = {
    "ta.highestbars": "bars_since_highest (its ties and signs differ)", "ta.lowestbars": "bars_since_lowest (its ties "
    "and signs differ)", "ta.median": "rolling_median (Pine's interpolation is not confirmed)",
    "ta.percentile_linear_interpolation": "rolling_quantile (Pine's interpolation is not confirmed)",
    "ta.variance": "rolling_var (the sample variance)", "ta.correlation": "rolling_corr", "ta.vwma": "rolling_vwap",
    "ta.linreg": "rolling_regression", "ta.percentrank": "rolling_rank", "ta.vwap": "vwap, on an event clock",
}

SERIES = {"open": "Price", "high": "Price", "low": "Price", "close": "Price", "volume": "Volume", "hl2": "Price",
          "hlc3": "Price", "ohlc4": "Price", "hlcc4": "Price"}
DERIVED = {"hl2": "(high + low) / 2.0", "hlc3": "(high + low + close) / 3.0",
           "ohlc4": "(open + high + low + close) / 4.0", "hlcc4": "(high + low + close + close) / 4.0"}

# a higher timeframe's bars: the name it is declared under, and Pine's series on it
CLOCKS = {"1D": "day", "1W": "week", "month": "months"}
ON_CLOCK = {"open": "{0}.first(open)", "high": "{0}.max(high)", "low": "{0}.min(low)", "close": "{0}.last(close)",
            "volume": "{0}.sum(volume)"}

# calendar fields of the bar's start: the Weir text over `t` and the zone
CALENDAR = {"dayofweek": "where(weekday(t, {tz}) == 6.0, 1.0, weekday(t, {tz}) + 2.0)", "hour": "hour(t, {tz})",
            "minute": "minute(t, {tz})", "dayofmonth": "day_of_month(t, {tz})", "month": "month(t, {tz})",
            "year": "year(t, {tz})"}
CALENDAR_USES = {"dayofweek": ("weekday", "where"), "hour": ("hour",), "minute": ("minute",),
                 "dayofmonth": ("day_of_month",), "month": ("month",), "year": ("year",)}
DAYS = {f"dayofweek.{d}": i for i, d in enumerate(
    ("sunday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday"), 1)}

# display code: dropped, whatever its arguments
DISPLAY_CALLS = {"plot", "plotshape", "plotchar", "plotarrow", "plotbar", "plotcandle", "bgcolor", "barcolor", "fill",
                 "hline", "alert", "alertcondition", "max_bars_back"}
DISPLAY_NAMESPACES = ("label", "line", "box", "table", "linefill", "polyline", "log", "chart", "color")
OBJECT_NAMESPACES = ("array", "matrix", "map")



def timeframe(text: str) -> str | None:
    """Pine's timeframe string as ``weir.timeframe``'s, or None for one Weir has no form for."""
    if text in ("D", "1D", "W", "1W", "M", "1M"):
        return {"D": "1D", "W": "1W", "M": "month"}[text[-1]]
    if not (text.isascii() and text.isdigit()) or len(text) > 4 or int(text) == 0 or 1440 % int(text):
        return None
    n = int(text)
    return "1D" if n == 1440 else f"{n // 60}h" if n % 60 == 0 else f"{n}min"


# strategy(...)'s arguments, in Pine's positional order
STRATEGY_ARGS = ("title", "shorttitle", "overlay", "format", "precision", "scale", "pyramiding", "calc_on_order_fills",
                 "calc_on_every_tick", "max_bars_back", "backtest_fill_limits_assumption", "default_qty_type",
                 "default_qty_value", "initial_capital", "currency", "slippage", "commission_type",
                 "commission_value", "process_orders_on_close", "close_entries_rule", "margin_long", "margin_short",
                 "explicit_plot_zorder", "max_lines_count", "max_labels_count", "max_boxes_count", "calc_bars_count",
                 "risk_free_rate", "use_bar_magnifier", "fill_orders_on_standard_ohlc", "max_polylines_count",
                 "dynamic_requests", "behind_chart")
ORDER_ARGS = {
    "strategy.entry": ("id", "direction", "qty", "limit", "stop", "oca_name", "oca_type", "comment", "alert_message",
                       "disable_alert"),
    "strategy.exit": ("id", "from_entry", "qty", "qty_percent", "profit", "limit", "loss", "stop", "trail_price",
                      "trail_points", "trail_offset", "oca_name", "comment", "comment_profit", "comment_loss",
                      "comment_trailing", "alert_message", "alert_profit", "alert_loss", "alert_trailing",
                      "disable_alert"),
    "strategy.close": ("id", "comment", "qty", "qty_percent", "alert_message", "immediately", "disable_alert"),
    "strategy.close_all": ("comment", "alert_message", "immediately", "disable_alert"),
}

_WORDS = ("comment", "alert_message", "disable_alert")
# arguments that change nothing about the trades, by function: read past, and nothing else is (tests/test_pine_review.py)
NO_EFFECT = {
    "strategy": {"title", "shorttitle", "overlay", "format", "precision", "scale", "max_bars_back", "explicit_plot_zorder",
                 "max_lines_count", "max_labels_count", "max_boxes_count", "max_polylines_count", "dynamic_requests",
                 "behind_chart", "fill_orders_on_standard_ohlc"},      # the last matters on Heikin Ashi charts only
    "strategy.entry": {*_WORDS}, "strategy.close": {*_WORDS}, "strategy.close_all": {*_WORDS},
    "strategy.exit": {*_WORDS, "comment_profit", "comment_loss", "comment_trailing", "alert_profit", "alert_loss",
                      "alert_trailing"},
    "input": {"title", "tooltip", "inline", "group", "confirm", "display", "active"},
}
_LOOKS = ("tooltip", "inline", "group", "confirm", "display", "active")
# input.*'s arguments, in Pine's positional order (as remembered, not read in the manual)
INPUT_ARGS = {
    "": ("defval", "title", "tooltip", "inline", "group", "display", "active"),
    "bool": ("defval", "title", *_LOOKS), "color": ("defval", "title", *_LOOKS),
    "int": ("defval", "title", "minval", "maxval", "step", "options", *_LOOKS),
    "float": ("defval", "title", "minval", "maxval", "step", "options", *_LOOKS),
    "string": ("defval", "title", "options", *_LOOKS), "timeframe": ("defval", "title", "options", *_LOOKS),
    "session": ("defval", "title", "options", *_LOOKS),
    "source": ("defval", "title", "tooltip", "inline", "group", "display", "active", "confirm"),
    "time": ("defval", "title", *_LOOKS), "price": ("defval", "title", *_LOOKS),
    "text_area": ("defval", "title", "tooltip", "group", "confirm", "display", "active"),
}

# Python's and Weir's own names when the importer was written: a script's variable of that name gets a `_`. A fixed list,
# so that a later Weir or Python writes the same file for the same script; a name the importer starts to write must be
# added.
TAKEN = """
AdjustedPrice AdjustedVolume Bool Breakeven Calendar Capacity Category CheckReport CorruptSnapshotError Costs
Duration EngineWarning Events Expr False IR LiveSignal Margin None Notional Orders PanelResult Portfolio
PortfolioResult Price Ratio Regression Result Returns Signal SnapshotError Strategy SweepResult Time TimeTable
Timeframe True TruncatedSnapshotError UnsupportedVersionError Volume Weights WeirError WeirWarning WrongKindError
WrongProgramError abs actions adjusted aiter all and anext any as as_float as_traded ascii assert async await
bars_since bars_since_highest bars_since_lowest bfill bin bool both break breakpoint by_time bytearray bytes
callable case ceil check_data chr class classmethod clip compile complex continue contracts crossover crossunder
cs_bottom cs_count cs_demean cs_mean cs_rank cs_sum cs_top cs_zscore cummax cummin cumprod cumsum day_of_month
days def del delattr dict diff dir divmod either elif else ema engine enumerate eval except exec exp
expanding_mean expanding_std explain_error ffill fillna filter finally float floor for format from from_entry
frozenset getattr global globals has_next hasattr hash help hex highest hour hours id if import in input int is
is_last_bar isinstance isnan issubclass iter lag lambda lead len limit list load_state local_date locals log
log_return lowest map margin match max maximum memoryview microseconds milliseconds min minimum minute
minute_of_day minutes month next nonlocal not notional object oct open or ord pass pct_change percent_of_equity
pine portfolio pow print property raise range repr research retick return reversed risk rolling_corr rolling_count
rolling_cov rolling_kurt rolling_max rolling_mean rolling_meandev rolling_median rolling_min rolling_quantile
rolling_rank rolling_regression rolling_skew rolling_std rolling_sum rolling_var rolling_vwap rolling_weighted
round round_to_tick scan seconds session_close session_open set setattr sign signal slice sorted sqrt staticmethod
stop stop_limit str strategy sum super sweep ta timeframe trail try tuple type units valuewhen vars vwap weekday
where while will_delist with year yield zip zscore
"""
