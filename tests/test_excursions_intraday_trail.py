"""``res.excursions()`` where ``MaxDrawdown(trail="intraday")`` closes a trade on a bar that raised its level first.

The level moves along the bar's path (design 0037, §3.4). Where a bar falls below the final level, then rises and moves
the level up to it, and then falls through it, the trade ended on the last leg: it held the whole path before that. The
report must find the leg that the broker filled on, not the first one that crosses the final level. The broker itself says
which leg that was: the tests read it from the Python engine while it runs."""

import os
import sys
import unittest
from unittest import mock

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "python"))
sys.path.insert(0, HERE)

from weir import engine_py, excursions  # noqa: E402
from weir.account_rules import MaxDrawdown  # noqa: E402

import test_account_rules as rules  # noqa: E402
from test_account_rules import bar, hand, quiet, utc  # noqa: E402


def filled_paths(s, df):
    """Row -> the part of the bar's path held up to an account flatten inside the bar, as the Python broker filled it."""
    step, decide, account_bar = (getattr(engine_py.Broker, k) for k in ("step", "_account_decide", "_account_bar"))
    row, seen, got = [-1], {}, {}

    def stepped(self, args):
        row[0] += 1
        return step(self, args)

    def decided(self, side, b, walk, brackets, fill_bar):
        out = seen[walk.path] = decide(self, side, b, walk, brackets, fill_bar)
        return out

    def barred(self, b, walk, u_open, brackets, fill_bar):
        seen.clear()
        u, taken = account_bar(self, b, walk, u_open, brackets, fill_bar)
        account, fill, _, k, _, _ = seen[taken.path]
        if account and self.qty == 0.0:
            points = [taken.start, *taken.path[taken.seg + 1:max(k, taken.seg + 1)]]
            got[row[0]] = tuple(points) if k == 0 or fill == points[-1] else (*points, fill)
        return u, taken

    with mock.patch.multiple(engine_py.Broker, step=stepped, _account_decide=decided, _account_bar=barred):
        res = quiet(s.backtest, df, engine="python")
    return res, got


def reported_paths(res, df):
    """Row -> what ``excursions()`` takes a trade closed by an account rule to have held of that bar."""
    until, got = excursions._Walker._account_until, {}

    def told(self, points, t, *a):
        got[t] = until(self, points, t, *a)
        return got[t]

    with mock.patch.object(excursions._Walker, "_account_until", told):
        return quiet(res.excursions, df), got


class Hand(unittest.TestCase):
    def one(self, rows, dd):
        out = {}
        for engine in ("python", "rust"):
            s, df, _ = hand(rows, utc(max_drawdown=MaxDrawdown(dd, trail="intraday", lock_at=None)))
            res = quiet(s.backtest, df, engine=engine)
            out[engine] = res.excursions(df)
        pd.testing.assert_frame_equal(out["python"], out["rust"])
        return res, out["rust"].iloc[0]

    def test_a_level_raised_and_hit_within_one_bar(self):
        """Long 10 MNQ (20 a point) at 18,000 with a $2,000 trail: the level is 17,900. The bar falls to 17,950, above it,
        rises to 18,090, which moves the level to 17,990, and falls through that. The trade saw 17,950 and 18,090."""
        res, e = self.one([bar(18_000.0, sig=1.0), bar(18_000.0), bar(18_000.0, 18_090.0, 17_950.0, 17_960.0)], 2_000)
        self.assertEqual(res.trades["exit_price"].tolist(), [17_990.0])
        self.assertEqual((e["mae"], e["mfe"]), (17_950.0, 18_090.0))

    def test_a_short(self):
        res, e = self.one([bar(18_000.0, sig=-1.0), bar(18_000.0), bar(18_000.0, 18_050.0, 17_910.0, 18_040.0)], 2_000)
        self.assertEqual(res.trades["exit_price"].tolist(), [18_010.0])
        self.assertEqual((e["mae"], e["mfe"]), (18_050.0, 17_910.0))

    def test_a_fill_bar(self):
        res, e = self.one([bar(18_000.0, sig=1.0), bar(18_000.0, 18_090.0, 17_950.0, 17_960.0)], 2_000)
        self.assertEqual(res.trades["exit_price"].tolist(), [17_990.0])
        self.assertEqual((e["mae"], e["mfe"]), (17_950.0, 18_090.0))

    def test_the_first_leg_still_ends_a_trade_whose_level_was_there(self):
        """The level is already 17,990 when the bar opens: the first leg reaches it, and the later high isn't the trade's."""
        rows = [bar(18_000.0, sig=1.0), bar(18_000.0), bar(18_000.0, 18_090.0, 18_000.0, 18_090.0),
                bar(18_050.0, 18_200.0, 17_950.0, 17_960.0)]
        res, e = self.one(rows, 2_000)
        self.assertEqual(res.trades["exit_price"].tolist(), [17_990.0])
        self.assertEqual((e["mae"], e["mfe"]), (17_990.0, 18_090.0))

    def test_the_level_moves_to_the_open_itself(self):
        """The level rises to exactly the bar's open and is hit there on the way down: the trade held the high."""
        res, e = self.one([bar(18_000.0, sig=1.0), bar(18_000.0), bar(18_000.0, 18_100.0, 17_950.0, 17_960.0)], 2_000)
        self.assertEqual(res.trades["exit_price"].tolist(), [18_000.0])
        self.assertEqual((e["mae"], e["mfe"]), (17_950.0, 18_100.0))


class AsTheBrokerFilled(unittest.TestCase):
    def test_random_runs(self):
        """On random runs with an intraday trail (both orders of the path, ticks, margin, reversals, gaps, daily losses,
        starts), each account flatten inside a bar ends where the broker filled it."""
        flattens = moved = 0
        for seed in [*range(120), *range(rules.AMBIGUOUS_SEEDS, rules.AMBIGUOUS_SEEDS + 150)]:
            if seed < 120 and (rules.draw(seed)["trail"] != "intraday" or rules.draw(seed)["dd"] is None):
                continue
            sp, df = rules.corpus_data(seed)
            s = rules.build(sp, df.index)
            res, want = filled_paths(s, df)
            _, got = reported_paths(res, df)
            with self.subTest(seed=seed):
                self.assertEqual({t: got.get(t) for t in want}, want)
            flattens += len(want)
            moved += sum(p[-1] in p[:-1] or (min(p[:-1]) < p[-1] < max(p[:-1])) for p in want.values() if len(p) > 2)
        self.assertGreater(flattens, 100)
        self.assertGreater(moved, 10)  # the final level lies inside the path held before it

    def test_a_warmup_that_starts_on_the_bar(self):
        """The level in force at the start of a warmup's first bar comes from the state it continues."""
        seen = 0
        for seed in range(rules.AMBIGUOUS_SEEDS, rules.AMBIGUOUS_SEEDS + 60):
            sp, df = rules.corpus_data(seed)
            s = rules.build(sp, df.index)
            res, want = filled_paths(s, df)
            whole = quiet(res.excursions, df).set_index("entry_bar")
            fill_bars = [t for t in want if t > 0 and t in whole.index][:3]  # entered and closed on the bar
            for t in fill_bars:
                with self.subTest(seed=seed, bar=t):
                    live = s.live(engine=("python", "rust")[t % 2])
                    quiet(live.warmup, df.iloc[:t])
                    part = quiet(live.warmup, df.iloc[t:])
                    got = quiet(part.excursions, df.iloc[t:]).iloc[0]
                    self.assertEqual((got["mae"], got["mfe"]), (whole.loc[t, "mae"], whole.loc[t, "mfe"]))
                    seen += 1
        self.assertGreater(seen, 20)


if __name__ == "__main__":
    unittest.main()
