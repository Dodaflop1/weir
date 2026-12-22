"""Run ``case-studies/lookahead-replay`` on a pandas before 3 (LUC-165).

The study resamples its hourly prices, which start at 01:00 in a time zone, to days closed on the right. pandas 3
begins that table with an empty day, the one before the first price; earlier versions leave it out. The study's committed report was
printed with the empty day, and ``study.py`` stops without it: the first evening has no daily row, and it converts the
missing value to a whole number. ``install`` gives ``pipeline.daily_table`` the empty first day where pandas left it
out, and does nothing where pandas didn't, so the tests check the same results on every version.

As a script, ``python lookahead_replay_compat.py STUDY.PY ARGS...`` runs the study that way.
"""

import os
import runpy
import sys

import pandas as pd


def _leaves_out_the_empty_day() -> bool:
    s = pd.Series(1.0, index=pd.date_range("2024-01-01 01:00", periods=24, freq="60min", tz="Etc/GMT+5"))
    return len(s.resample("1D", closed="right", label="left").last()) == 1


def install(pipeline) -> None:
    if not _leaves_out_the_empty_day():
        return
    original = pipeline.daily_table

    def daily_table(prices):
        daily = original(prices)
        first = pd.DataFrame({"date": [daily["date"].iloc[0] - pd.Timedelta(days=1)], "close": [float("nan")]})
        return pd.concat([first, daily], ignore_index=True)

    pipeline.daily_table = daily_table


if __name__ == "__main__":
    script = os.path.abspath(sys.argv[1])
    sys.path.insert(0, os.path.dirname(script))
    import pipeline
    install(pipeline)
    sys.argv = sys.argv[1:]
    runpy.run_path(script, run_name="__main__")
