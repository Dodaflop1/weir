"""Weir: write a trading signal once; backtest it and run it live with the same
kernels, so the two can never disagree. Lookahead bias and unit mistakes are
compile errors.

    from weir import signal, Price, Volume, Ratio, ema, rolling_std, rolling_mean

    @signal
    def mean_rev(close: Price, vol: Volume) -> Ratio:
        z = (close - ema(close, 20)) / rolling_std(close, 20)
        return z.where(vol > rolling_mean(vol, 50))

    hist = mean_rev.backtest(df)            # full history, column at a time
    live = mean_rev.live()                  # O(1) per tick
    live.update(close=101.25, vol=300)
"""

from . import research
from .fragility import fragility as _fragility
research.fragility = _fragility  # research.py stays byte for byte the same: the bull-flag shadow run hashes it
del _fragility
from . import evaluation as _evaluation
research.forward_returns = _evaluation.forward_returns  # corrected there, for the same reason
research.information_coefficient = _evaluation.information_coefficient
research.random_entry_control = _evaluation.random_entry_control
del _evaluation
from .checks import CheckReport, check_data
from .chunked import ChunkedResult, Chunks, chunks, read_parquet
from .compiler import IR, LiveSignal, Signal, signal
from .diagnostics import EngineWarning, WeirError, WeirWarning, explain_error
from .ledger import Dataset, dataset
from .live import load_state
from .sweep import SweepResult, sweep
from .snapshot import (CorruptSnapshotError, SnapshotError, TruncatedSnapshotError, UnsupportedVersionError,
                       WrongKindError, WrongProgramError)
from .expr import (Expr, adjusted, as_float, as_traded, bars_since, bfill, clip, cummax, cummin, cumsum, diff, ema, exp, expanding_mean,
                   expanding_std, ffill, fillna, isnan, lag, lead, log, log_return, maximum, minimum, pct_change,
                   retick, rolling_count, rolling_max, rolling_mean, rolling_min, rolling_std, rolling_sum, rolling_var,
                   rolling_vwap, scan, sign, sqrt, vwap, where, zscore)
from .expr import (Regression, rolling_corr, rolling_cov, rolling_meandev, rolling_median, rolling_quantile,
                   rolling_rank, rolling_regression, rolling_weighted)
from .expr import (bars_since_highest, bars_since_lowest, both, ceil, crossover, crossunder, cumprod, either, floor,
                   highest, lowest, rolling_kurt, rolling_skew, valuewhen)
from .expr import (cs_bottom, cs_count, cs_demean, cs_mean, cs_rank, cs_sum, cs_top, cs_zscore, has_next, is_last_bar,
                   will_delist)
from .expr import cs_bucket, cs_median, cs_quantile, cs_regression, cs_residual, cs_std, cs_winsorize
from .expr import (day_of_month, days, hour, hours, local_date, microseconds, milliseconds, minute, minute_of_day,
                   minutes, month, seconds, session_close, session_open, weekday, year)
from .orders import (Breakeven, Capacity, Costs, Margin, Orders, PanelResult, Result, Strategy, Trade, contracts,
                     from_entry, limit, notional, percent_of_equity, risk, stop, stop_limit, strategy, trail, units)
from .scaling import leg, part
from . import margin
from .portfolio import Portfolio, PortfolioResult, Weights, portfolio
from .relative import Returns
from .ticks import round_to_tick
from .calendars import Calendar, TimeTable, by_time
from .events import Events
from .timeframes import Timeframe, timeframe
from .units import AdjustedPrice, AdjustedVolume, BackAdjustedPrice, Bool, Category, Duration, Notional, Price, Ratio, Time, Volume
from . import ta  # noqa: E402  (a submodule: `from weir import ta`, then `ta.rsi(...)`)
from .labels import TrainingSet, training_set
from . import labels, ml  # noqa: E402  (design 0030: `weir.labels.fwd_return`, `weir.ml.PurgedKFold`)
from . import factor  # noqa: E402  (design 0024: `weir.factor.quantile_report`)
from . import pine  # noqa: E402  (design 0033: `weir.pine.translate`, `known`, `hist`)
from . import actions  # noqa: E402  (design 0020: `weir.actions.events`, `unadjust`, `from_factor`)

__version__ = "0.9.0"


def __getattr__(name):
    if name == "reconcile":  # design 0031, §5: the module, made on first use, never a function of its name
        import importlib
        return importlib.import_module(".reconcile", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def engine() -> str:
    """Which engine runs by default: ``"rust"`` if the native library is built, else ``"python"``."""
    from . import engine_rust
    return "rust" if engine_rust.available() else "python"


__all__ = [
    "research", "margin", "ta", "pine", "actions", "signal", "Signal", "LiveSignal", "IR", "load_state",
    "SnapshotError", "WrongProgramError", "WrongKindError", "UnsupportedVersionError", "CorruptSnapshotError",
    "TruncatedSnapshotError", "WeirError", "WeirWarning", "EngineWarning", "explain_error", "engine", "Expr",
    "Price", "Volume", "Notional", "Ratio", "Bool", "Category", "AdjustedPrice", "AdjustedVolume", "BackAdjustedPrice",
    "adjusted", "as_traded", "as_float", "retick", "round_to_tick",
    "lag", "lead", "diff", "pct_change", "log_return",
    "rolling_sum", "rolling_mean", "rolling_var", "rolling_std", "rolling_min", "rolling_max", "zscore",
    "rolling_count", "bars_since", "highest", "lowest", "bars_since_highest", "bars_since_lowest", "crossover",
    "crossunder", "either", "both", "valuewhen", "rolling_skew", "rolling_kurt", "cumprod", "floor", "ceil",
    "rolling_median", "rolling_quantile", "rolling_rank", "rolling_cov", "rolling_corr", "rolling_regression",
    "Regression", "rolling_meandev", "rolling_weighted",
    "ema", "cumsum", "cummax", "cummin", "expanding_mean", "expanding_std", "ffill", "bfill", "fillna", "isnan",
    "where", "minimum", "maximum", "clip", "log", "exp", "sqrt", "sign", "vwap", "rolling_vwap", "scan",
    "Time", "Duration", "microseconds", "milliseconds", "seconds", "minutes", "hours", "days",
    "year", "month", "day_of_month", "weekday", "hour", "minute", "minute_of_day", "local_date",
    "session_open", "session_close", "timeframe", "Timeframe", "Calendar", "TimeTable", "by_time", "Events",
    "cs_rank", "cs_mean", "cs_demean", "cs_zscore", "cs_count", "cs_sum", "cs_top", "cs_bottom",
    "cs_quantile", "cs_median", "cs_std", "cs_winsorize", "cs_bucket", "cs_regression", "cs_residual",
    "has_next", "is_last_bar", "will_delist",
    "strategy", "Strategy", "Orders", "Trade", "Costs", "Capacity", "Margin", "Result", "PanelResult", "from_entry",
    "limit", "stop", "stop_limit", "trail", "Breakeven", "part", "leg", "units", "contracts", "notional", "percent_of_equity",
    "risk",
    "portfolio", "Portfolio", "Weights", "PortfolioResult",
    "sweep", "SweepResult", "Returns",
    "check_data", "CheckReport", "dataset", "Dataset",
    "training_set", "TrainingSet", "labels", "ml",
    "read_parquet", "chunks", "Chunks", "ChunkedResult",
]
