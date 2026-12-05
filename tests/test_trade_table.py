"""``trades_from_bars`` (vectorized) against the per-bar loop it replaced.

    python -m pytest -q tests/test_trade_table.py
"""

import math
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

from weir import engine_py  # noqa: E402
from weir.orders import EXIT_REASONS, trades_from_bars  # noqa: E402


def reference_trades_from_bars(bars) -> tuple:
    """The loop ``trades_from_bars`` used to be, kept verbatim as the reference."""
    rows, cur = [], None
    entry_px, exit_px = bars["entry_price"].to_numpy(), bars["exit_price"].to_numpy()
    qty, reason, pnl = bars["entry_qty"].to_numpy(), bars["exit_reason"].to_numpy(), bars["trade_pnl"].to_numpy()

    def close(t):
        cur.update(exit_bar=t, exit_price=exit_px[t], reason=EXIT_REASONS.get(reason[t], "?"), pnl=pnl[t])
        rows.append(cur)

    for t in np.flatnonzero(~(np.isnan(entry_px) & np.isnan(exit_px))).tolist():
        on_close = reason[t] == engine_py.CLOSE
        if not math.isnan(exit_px[t]) and cur is not None and not (on_close and not math.isnan(entry_px[t])):
            close(t)
            cur = None
        if not math.isnan(entry_px[t]):
            cur = {"entry_bar": t, "side": 1 if qty[t] > 0 else -1, "qty": abs(qty[t]), "entry_price": entry_px[t]}
            if on_close:
                close(t)
                cur = None
    cols = ["entry_bar", "exit_bar", "side", "qty", "entry_price", "exit_price", "reason", "pnl"]
    types = {"entry_bar": np.int64, "exit_bar": np.int64, "side": np.int64, "qty": float, "entry_price": float,
             "exit_price": float, "reason": object, "pnl": float}
    df = pd.DataFrame({c: np.array([r[c] for r in rows], dtype=types[c]) for c in cols})
    if bars.index is not None and len(df) and not isinstance(bars.index, pd.RangeIndex):
        df.insert(1, "entry_time", bars.index[df["entry_bar"].to_numpy()])
        df.insert(3, "exit_time", bars.index[df["exit_bar"].to_numpy()])
    return df, cur


# bar kinds: (entry?, exit?, exit_reason); a NaN reason maps to "?"
KINDS = [
    (False, False, math.nan),                # no fill
    (True, False, math.nan),                 # entry
    (False, True, engine_py.STOP),           # exits at the open / intrabar
    (False, True, engine_py.TARGET),
    (False, True, engine_py.EXIT),
    (True, True, engine_py.REVERSE),         # reversal: exit, then enter, at the open
    (True, True, engine_py.CLOSE),           # entry, then market-on-close exit
    (False, True, engine_py.CLOSE),          # market-on-close exit of an earlier trade
    (True, False, engine_py.CLOSE),          # on-close flag without an exit price
    (False, True, math.nan),                 # an exit without a reason code
    (True, True, engine_py.STOP),            # entry with an exit at the open (not market-on-close)
]


def random_bars(rng, n, index_kind):
    weights = rng.dirichlet(np.ones(len(KINDS)) * rng.uniform(0.2, 2.0))
    weights[0] += rng.uniform(0, 3)  # usually quiet bars between fills
    k = rng.choice(len(KINDS), size=n, p=weights / weights.sum())
    has_e = np.array([KINDS[i][0] for i in k], dtype=bool)
    has_x = np.array([KINDS[i][1] for i in k], dtype=bool)
    reason = np.array([KINDS[i][2] for i in k], dtype=float)
    qty = rng.choice([-1, 1], size=n) * rng.uniform(0.5, 5, size=n)
    qty[rng.random(n) < 0.05] = 0.0  # a zero quantity counts as short, as before
    bars = pd.DataFrame({
        "entry_price": np.where(has_e, rng.uniform(90, 110, n), np.nan),
        "exit_price": np.where(has_x, rng.uniform(90, 110, n), np.nan),
        "entry_qty": np.where(has_e, qty, np.nan),
        "exit_reason": reason,
        "trade_pnl": np.where(has_x, rng.normal(0, 10, n), np.nan),
        "equity": rng.uniform(9_000, 11_000, n),
    })
    if index_kind == "time":
        bars.index = pd.date_range("2024-01-01", periods=n, freq="15min", tz="UTC", name="ts")
    elif index_kind == "int":
        bars.index = pd.Index(np.arange(n) * 3 + 7)
    return bars


def same_open(a, b) -> bool:
    if a is None or b is None:
        return a is b
    return a.keys() == b.keys() and all(a[k] == b[k] or (a[k] != a[k] and b[k] != b[k]) for k in a)


class TradeTable(unittest.TestCase):
    def test_matches_the_loop_on_random_fills(self):
        rng = np.random.default_rng(20261205)
        seen = {"reverse": 0, "close_same_bar": 0, "open": 0, "empty": 0}
        for case in range(600):
            n = int(rng.choice([0, 1, 2, 3, 5, 20, 200]))
            bars = random_bars(rng, n, ["range", "time", "int"][case % 3])
            with self.subTest(case=case, n=n):
                got, got_open = trades_from_bars(bars)
                want, want_open = reference_trades_from_bars(bars)
                pd.testing.assert_frame_equal(got, want, check_exact=True)
                self.assertTrue(same_open(got_open, want_open), (got_open, want_open))
            seen["reverse"] += int((want["reason"] == "reverse").sum())
            seen["close_same_bar"] += int(((want["reason"] == "close") & (want["entry_bar"] == want["exit_bar"])).sum())
            seen["open"] += want_open is not None
            seen["empty"] += len(want) == 0
        self.assertTrue(all(v > 20 for v in seen.values()), seen)  # the patterns the loop's branches handle

    def test_same_bar_entry_and_close_then_reversal(self):
        nan = math.nan
        bars = pd.DataFrame({
            # 0 long entry; 1 reverse to short; 2 entry + market-on-close; 3 stop; 4 reverse; 5 quiet
            "entry_price": [100, 101, 102, nan, 104, nan],
            "exit_price": [nan, 101, 103, 103.5, 104.5, nan],
            "entry_qty": [2, -3, 1, nan, -1, nan],
            "exit_reason": [nan, engine_py.REVERSE, engine_py.CLOSE, engine_py.STOP, engine_py.REVERSE, nan],
            "trade_pnl": [nan, 2.0, 1.0, 0.5, -3.0, nan],
        })
        got, got_open = trades_from_bars(bars)
        want, want_open = reference_trades_from_bars(bars)
        pd.testing.assert_frame_equal(got, want, check_exact=True)
        self.assertTrue(same_open(got_open, want_open))
        # bar 0's long closes on the reversal; bar 1's short is replaced by bar 2's entry (closed on bar 2's
        # close); bar 3's stop has no trade to close; bar 4's reversal enters a short still open at the end
        self.assertEqual(got[["entry_bar", "exit_bar", "side", "reason"]].values.tolist(),
                         [[0, 1, 1, "reverse"], [2, 2, 1, "close"]])
        self.assertEqual((got_open["entry_bar"], got_open["side"], got_open["qty"]), (4, -1, 1.0))

    def test_panel_trades_match_each_instruments_result(self):
        """``PanelResult`` builds its trades from the columns, not from ``res[name]``: they still agree."""
        from test_panel_strategies import ENGINES, panel_case, quiet

        checked = 0
        for seed in range(40):
            case = panel_case(seed)
            if case is None or not len(case[2]):
                continue
            s, _, df = case
            for engine in ENGINES:
                res = quiet(s.backtest, df, engine=engine)
                for name in res.instruments:
                    with self.subTest(seed=seed, engine=engine, instrument=name):
                        one = quiet(res.instrument, name)
                        mine = res.trades[res.trades["instrument"] == name].drop(columns="instrument")
                        if len(one.trades):  # an empty table has no time columns
                            pd.testing.assert_frame_equal(mine.reset_index(drop=True), one.trades, check_exact=True)
                        self.assertEqual(len(mine), len(one.trades))
                        self.assertTrue(same_open(res.open_trades.get(name), one.open_trade))
                        checked += len(mine)
        self.assertGreater(checked, 50)


if __name__ == "__main__":
    unittest.main()
