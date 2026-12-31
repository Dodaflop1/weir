"""Design 0032, §5: a backtest read from Parquet in chunks adds about the memory its chunk needs, however long the
history is, through both of pyarrow's readers (D10): at most 1.5 times ``chunked.about`` (§9, awaiting the owner's yes).
What a run trades comes on top: a portfolio's fills and rebalances, and the turnover alone of one that rebalances on
every bar and trades nothing. Each run has a process of its own, whose peak RSS is read from
Linux's ``VmHWM``."""

import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(ROOT, "python"))

import weir  # noqa: E402
from weir.chunked import MARGIN  # noqa: E402

ROWS, CHUNK = 5_000_000, 100_000
RUN = """
import sys, warnings
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.dataset, pyarrow.parquet
import weir
from weir import Orders, Price, chunked, cumsum, ema, lag, strategy, where
if sys.argv[3] == "planted":     # pyarrow's own default, which keeps every column chunk it has read
    real = pyarrow.parquet.ParquetFile
    pyarrow.parquet.ParquetFile = lambda path, pre_buffer=False, **kw: real(path, pre_buffer=True)

@strategy
def rare(open: Price, high: Price, low: Price, close: Price) -> Orders:
    n = cumsum(close / close)
    return Orders(entry=where(n % 100_000.0 == 50.0, 1.0, 0.0), exit=n % 100_000.0 == 90.0)

@weir.portfolio
def always(open: Price, close: Price) -> weir.Weights:     # a rebalance on every bar, and nothing to trade
    return weir.Weights(where(close > 0.0, 0.0, 1.0))

@weir.portfolio
def busy(open: Price, close: Price) -> weir.Weights:       # a fill on most rebalances
    return weir.Weights(where(close > lag(close, 5), 0.04, 0.0), rebalance=cumsum(close / close) % 8.0 == 0.0)

@strategy
def parts(open: Price, high: Price, low: Price, close: Price) -> Orders:   # a trade every 24 bars, sold in three parts
    n = cumsum(close / close) % 24.0
    return Orders(entry=where(n == 1.0, 1.0, 0.0), exit=weir.part(where(n == 4.0, 1.0, where(n < 4.0, 0.5, 0.0))))

def peak():
    with open("/proc/self/status") as f:
        return next(int(x.split()[1]) * 1024 for x in f if x.startswith("VmHWM"))

warnings.simplefilter("ignore")
path = sys.argv[1].split(",") if "," in sys.argv[1] else sys.argv[1]
prog = {"portfolio": always, "busy": busy, "strategy": rare, "parts": parts}[sys.argv[5]]
prog.backtest(weir.read_parquet([sys.argv[4]] if isinstance(path, list) else sys.argv[4]))   # what every run loads
before = peak()
res = prog.backtest(weir.read_parquet(path, chunk_rows=int(sys.argv[2])))
added = peak() - before
lanes = 0 if res.instruments is None else len(res.instruments)
sales = int(res.trades["exit_fills"].sum()) if prog is parts else 0
traded = {} if prog is rare else {"fills": sales - len(res.trades)} if prog is parts else {"fills": len(res.fills), "rebalances": len(res.turnover)}
about = chunked.about(prog, int(sys.argv[2]), lanes > 0, lanes, len(res.trades), **traded)
print(added, int(about), res.rows, {always: len(res.turnover) if prog is always else 0, rare: len(res.trades), parts: sales,
                                    busy: len(res.fills) if prog is busy else 0}[prog])
"""


@unittest.skipUnless(sys.platform == "linux" and weir.engine() == "rust", "reads Linux's peak RSS, on the Rust engine")
class Memory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            raise unittest.SkipTest("pyarrow not installed") from None
        cls.dir = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.dir.cleanup)
        cls.paths = [os.path.join(cls.dir.name, f"{k}.parquet") for k in range(2)]
        rng = np.random.default_rng(0)
        for k, path in enumerate(cls.paths):
            half = ROWS // 2
            writer = None
            for a in range(0, half, CHUNK):
                close = 100.0 + rng.normal(0, 1, CHUNK)
                index = pd.date_range(pd.Timestamp("2000-01-01") + pd.Timedelta(k * half + a, "s"), periods=CHUNK,
                                      freq="s", name="t")
                df = pd.DataFrame({"open": close, "high": close + 1, "low": close - 1, "close": close}, index=index)
                table = pa.Table.from_pandas(df)
                writer = writer or pq.ParquetWriter(path, table.schema)
                writer.write_table(table)
            writer.close()
        cls.small = os.path.join(cls.dir.name, "small.parquet")
        df.iloc[:1000].to_parquet(cls.small)

        cls.panel = os.path.join(cls.dir.name, "panel.parquet")
        writer = None
        for a in range(0, ROWS // 40, CHUNK // 20):  # 20 instruments
            times = pd.date_range(pd.Timestamp("2000-01-01") + pd.Timedelta(a, "s"), periods=CHUNK // 20, freq="s")
            close = 100.0 + rng.normal(0, 1, CHUNK)
            index = pd.MultiIndex.from_product([times, [f"S{j}" for j in range(20)]], names=["t", "instrument"])
            table = pa.Table.from_pandas(pd.DataFrame({"open": close, "close": close}, index=index))
            writer = writer or pq.ParquetWriter(cls.panel, table.schema)
            writer.write_table(table)
        writer.close()

    def added(self, path, how="as it is", prog="strategy", rebalances=None):
        env = {**os.environ, "PYTHONPATH": os.path.join(ROOT, "python")}
        got = subprocess.run([sys.executable, "-c", RUN, path, str(CHUNK), how, self.small, prog], capture_output=True,
                             text=True, env=env)
        self.assertEqual(got.returncode, 0, got.stderr)
        added, about, rows, trades = map(int, got.stdout.split())
        self.assertEqual(rows, ROWS // (1 if "," in path else 2))
        if prog == "parts":
            self.assertEqual(trades, 3 * -(-rows // 24))
        elif prog == "busy":
            self.assertGreater(trades, 50_000)
        else:
            self.assertEqual(trades, rebalances or rows // CHUNK)
        return added, about

    def test_a_file(self):
        added, about = self.added(self.paths[0])
        self.assertLess(added, MARGIN * about, f"{added / 1e6:.0f} MB for about {about / 1e6:.0f} MB")

    def test_a_list_of_files(self):
        added, about = self.added(",".join(self.paths))
        self.assertLess(added, MARGIN * about, f"{added / 1e6:.0f} MB for about {about / 1e6:.0f} MB")

    def test_a_portfolio_on_one_instrument(self):
        half = ROWS // 2
        added, about = self.added(self.paths[0], prog="portfolio", rebalances=half)
        self.assertLess(added, MARGIN * about, f"{added / 1e6:.0f} MB for about {about / 1e6:.0f} MB")

    def test_a_portfolio_on_a_panel(self):
        added, about = self.added(self.panel, prog="portfolio", rebalances=ROWS // 40)
        self.assertLess(added, MARGIN * about, f"{added / 1e6:.0f} MB for about {about / 1e6:.0f} MB")

    def test_a_portfolio_with_many_fills(self):
        for path in (self.paths[0], self.panel):
            added, about = self.added(path, prog="busy")
            self.assertLess(added, MARGIN * about, f"{added / 1e6:.0f} MB for about {about / 1e6:.0f} MB")

    def test_a_strategy_that_sells_in_parts(self):
        """Design 0036's ``part()``: a trade with more fills than two."""
        added, about = self.added(self.paths[0], prog="parts")
        self.assertLess(added, MARGIN * about, f"{added / 1e6:.0f} MB for about {about / 1e6:.0f} MB")

    def test_pyarrows_default_is_caught(self):
        """The planted regression of D10: `pre_buffer` left on. (The scanner reads a row group at a time, so there it
        would keep no more than one.)"""
        added, about = self.added(self.paths[0], "planted")
        self.assertGreater(added, MARGIN * about, f"{added / 1e6:.0f} MB for about {about / 1e6:.0f} MB")


if __name__ == "__main__":
    unittest.main()
