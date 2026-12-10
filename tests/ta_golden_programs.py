"""The frozen definitions of `weir.ta` (design 0019, D10): one program per function
and convention, with a canonical set of arguments, whose saved IR and outputs are
golden files in `tests/golden/ta/`.

    python tests/ta_golden_programs.py --write    # writes the files that don't exist yet; never overwrites

`NAME.CONVENTION.weir-ir` is the program `save()` wrote, without its `writer` line
(which names the Weir release). `NAME.CONVENTION.golden` holds digests of the
outputs on the fixed series (`tests/fixtures/ta/series.csv`) and on the same series
with missing bars, NaN made canonical (x86 and arm64 differ in a NaN's sign bit).
No definition uses log, exp or pow, whose last bit depends on the platform's libm.

`signatures.golden` freezes every function's signature and default arguments, and
each program also calls its function with only its required arguments, so a changed
default fails too.

A test that fails on them means a definition changed. Until the first release that
ships `weir.ta`, a definition may still be corrected by re-pinning its goldens (delete
them, then `--write`), with the owner's approval (design 0019, §12). From that
release on, never regenerate them, with one exception: a diff in a `.weir-ir` file
alone, with every output digest unchanged (a change in how the compiler lowers or
numbers nodes), may be re-pinned with the owner's approval. A changed output never may. A definition found wrong keeps its name; the corrected one is a new
convention (`"tradingview-2"`) with files of its own, and the old one is listed in
`weir.ta.SUPERSEDED`, which makes its calls warn W0920.
"""

import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "python"))

import ta_fixture  # noqa: E402
from weir import Price, signal, ta  # noqa: E402

GOLDEN_DIR = os.path.join(HERE, "golden", "ta")
CONVENTION = "tradingview"
# Bars made missing (every input NaN) in the second series, and one bar with only its close missing.
GAP_BARS = (30, 31, 250, 251, 252, 450)
CLOSE_GAP = 100


def _programs():
    """name -> (signal, the inputs it reads). Each signal's outputs are its function's
    outputs at its canonical arguments."""
    @signal
    def sma(close: Price):
        return {"sma_14": ta.sma(close, 14), "sma_1": ta.sma(close, 1)}

    @signal
    def ema(close: Price):
        return {"ema_14": ta.ema(close, 14), "ema_1": ta.ema(close, 1)}

    @signal
    def rma(close: Price):
        return {"rma_14": ta.rma(close, 14), "rma_1": ta.rma(close, 1)}

    @signal
    def wma(close: Price):
        return {"wma_9": ta.wma(close, 9), "wma_20": ta.wma(close, 20)}

    @signal
    def tr(high: Price, low: Price, close: Price):
        return {"tr_default": ta.tr(high, low, close), "tr_true": ta.tr(high, low, close, True),
                "tr_false": ta.tr(high, low, close, False)}

    @signal
    def atr(high: Price, low: Price, close: Price):
        return {"atr_14": ta.atr(high, low, close, 14)}

    @signal
    def stdev(close: Price):
        return {"default_20": ta.stdev(close, 20), "biased_20": ta.stdev(close, 20, True),
                "unbiased_20": ta.stdev(close, 20, False), "biased_1": ta.stdev(close, 1)}

    @signal
    def bb(close: Price):
        mid, upper, lower = ta.bb(close)
        out = {"mid_default": mid, "upper_default": upper, "lower_default": lower}
        for ma in ("sma", "ema", "rma", "wma"):
            mid, upper, lower = ta.bb(close, 20, 2.0, ma=ma)
            out.update({f"mid_{ma}": mid, f"upper_{ma}": upper, f"lower_{ma}": lower})
        return out

    @signal
    def kc(high: Price, low: Price, close: Price):
        mid, upper, lower = ta.kc(high, low, close)
        mid_e, upper_e, lower_e = ta.kc(high, low, close, 10, 1.5, True)
        _, upper_r, lower_r = ta.kc(high, low, close, 20, 2.0, use_true_range=False)
        mid_s, _, _ = ta.kc(high, low, close, 20, 2.0, series=(high + low) / 2.0)
        return {"mid_default": mid, "upper_default": upper, "lower_default": lower, "mid_10": mid_e,
                "upper_10": upper_e, "lower_10": lower_e, "upper_range": upper_r, "lower_range": lower_r,
                "mid_hl2": mid_s}

    @signal
    def rsi(close: Price):
        return {"rsi_14": ta.rsi(close, 14)}

    @signal
    def macd(close: Price):
        line, sig, hist = ta.macd(close)
        line5, sig5, hist5 = ta.macd(close, 5, 13, 4)
        return {"macd_default": line, "signal_default": sig, "hist_default": hist, "macd_5_13_4": line5,
                "signal_5_13_4": sig5, "hist_5_13_4": hist5}

    @signal
    def stoch(high: Price, low: Price, close: Price):
        return {"stoch_14": ta.stoch(close, high, low, 14)}

    @signal
    def stoch_kd(high: Price, low: Price, close: Price):
        k, d = ta.stoch_kd(close, high, low)
        k3, d3 = ta.stoch_kd(close, high, low, 10, 3, 4)
        return {"k_default": k, "d_default": d, "k_10_3_4": k3, "d_10_3_4": d3}

    @signal
    def cci(close: Price):
        return {"cci_default": ta.cci(close), "cci_10": ta.cci(close, 10)}

    @signal
    def dmi(high: Price, low: Price, close: Price):
        plus, minus, adx = ta.dmi(high, low, close)
        plus5, minus5, adx5 = ta.dmi(high, low, close, 5, 10)
        return {"plus_default": plus, "minus_default": minus, "adx_default": adx, "plus_5_10": plus5,
                "minus_5_10": minus5, "adx_5_10": adx5}

    @signal
    def percentile_nearest_rank(close: Price):
        return {"p19_10": ta.percentile_nearest_rank(close, 10, 19),
                "p7_20": ta.percentile_nearest_rank(close, 20, 7)}

    return {name: sig for name, sig in locals().items()}


PROGRAMS = _programs()


def signatures() -> str:
    """Every public function's signature, defaults included: `signatures.golden` freezes them,
    so a default can't change either (a default is part of the definition a call gets)."""
    import inspect
    names = sorted(n for n in ta.__all__ if getattr(getattr(ta, n), "__wrapped_indicator__", False))
    lines = ["# weir.ta's signatures and defaults (design 0019, D10). Never regenerate this file."]
    return "\n".join(lines + [f"{n}{inspect.signature(getattr(ta, n))}" for n in names]) + "\n"


SIGNATURES = os.path.join(GOLDEN_DIR, "signatures.golden")


def frozen_ir(sig) -> str:
    """The saved program without its `writer` line, which names the release."""
    return "".join(line for line in sig.saved_ir().splitlines(keepends=True) if not line.startswith("writer "))


def data(gaps: bool):
    d = ta_fixture.load_series()
    if gaps:
        for k in d:
            d[k] = d[k].copy()
            d[k][list(GAP_BARS)] = np.nan
        d["close"][CLOSE_GAP] = np.nan
    return d


def outputs(sig, gaps: bool, engine: str) -> np.ndarray:
    d = data(gaps)
    out = sig.backtest(**{name: d[name] for name, _ in sig.inputs}, engine=engine)
    return out.to_numpy(dtype=np.float64).T  # (outputs, rows)


def digest(values: np.ndarray) -> str:
    """SHA-256 of every output's bits, row by row, with every NaN written as one NaN."""
    bits = np.ascontiguousarray(values.T).view(np.uint64).copy()
    bits[np.isnan(values.T)] = 0x7FF8000000000000
    return hashlib.sha256(bits.astype("<u8").tobytes()).hexdigest()


def golden_text(name, sig, engine="python") -> str:
    names = list(sig.output_type)
    lines = ["# weir.ta frozen outputs (design 0019, D10). Never regenerate this file.",
             f"function {name}", f"convention {CONVENTION}", f"outputs {' '.join(names)}"]
    for label, gaps in (("clean", False), ("gaps", True)):
        vals = outputs(sig, gaps, engine)
        first = [int(np.flatnonzero(~np.isnan(v))[0]) if (~np.isnan(v)).any() else -1 for v in vals]
        lines.append(f"{label} rows {vals.shape[1]} first_defined {' '.join(map(str, first))} sha256 {digest(vals)}")
    return "\n".join(lines) + "\n"


def paths(name):
    stem = os.path.join(GOLDEN_DIR, f"{name}.{CONVENTION}")
    return stem + ".weir-ir", stem + ".golden"


def write():
    os.makedirs(GOLDEN_DIR, exist_ok=True)
    if os.path.exists(SIGNATURES):
        print(f"exists, not overwritten: {os.path.relpath(SIGNATURES, HERE)}")
    else:
        with open(SIGNATURES, "w", encoding="utf-8", newline="\n") as f:
            f.write(signatures())
        print(f"wrote {os.path.relpath(SIGNATURES, HERE)}")
    for name, sig in PROGRAMS.items():
        ir_path, golden_path = paths(name)
        for path, text in ((ir_path, lambda: frozen_ir(sig)), (golden_path, lambda: golden_text(name, sig))):
            if os.path.exists(path):
                print(f"exists, not overwritten: {os.path.relpath(path, HERE)}")
                continue
            with open(path, "w", encoding="utf-8", newline="\n") as f:
                f.write(text())
            print(f"wrote {os.path.relpath(path, HERE)}")


if __name__ == "__main__":
    if "--write" in sys.argv:
        write()
    else:
        print(__doc__)
