"""Funding rates on Binance perpetuals: the naive join beside Weir's (design 0023, §7.1).

    python funding.py fetch   # BTCUSDT and ETHUSDT USD-M files, 2023-01 to 2025-12, into ./dl_binance_um
    python funding.py         # the study: writes funding_results.txt

The study is ``examples/funding_filter.py`` on the real files: long the
perpetual from the next open while the last settled funding rate is at or
above the 0.01% base rate, flat otherwise, 0.04% per side, each settlement's
funding charged on the position held across it at its mark price. It runs it
joined by Weir (each settlement visible from its ``calc_time``), with
``at_open``, and joined naively in pandas (each settlement labelled with the
start of the eight hours it covers).

Three kinds of monthly file per symbol, from data.binance.vision's public
archive: 1-hour klines (``futures/um/monthly/klines``), funding rates
(``futures/um/monthly/fundingRate``: ``calc_time``, the interval and
``last_funding_rate``) and 1-hour mark-price klines
(``futures/um/monthly/markPriceKlines``), whose opening price at a
settlement's hour is the mark the funding is charged at. 216 files, about
5 MB. Binance licenses the files under CC BY-NC-SA 4.0 and its terms don't
allow hosting them, so they are git-ignored, never committed. The results file
is derived from them, so it carries their licence and credit (a header line);
this script is under the repository's licence.
"""

from __future__ import annotations

import concurrent.futures as cf
import contextlib
import importlib.util
import io
import os
import sys
import urllib.error
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
CACHE = os.path.join(HERE, "dl_binance_um")
RESULTS = os.path.join(HERE, "funding_results.txt")
# The results are derived from Binance's archive, so they carry its licence (its terms, §2.4 and §4.5); the code
# stays under the repository's licence.
CREDIT = ("Data: Binance Vision (data.binance.vision), CC BY-NC-SA 4.0. These results are derived from it and are "
          "licensed under CC BY-NC-SA 4.0 too.")
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
MONTHS = [f"{y}-{m:02d}" for y in (2023, 2024, 2025) for m in range(1, 13)]
URLS = {
    "1h": "https://data.binance.vision/data/futures/um/monthly/klines/{s}/1h/{s}-1h-{m}.zip",
    "fundingRate": "https://data.binance.vision/data/futures/um/monthly/fundingRate/{s}/{s}-fundingRate-{m}.zip",
    "markPrice-1h": "https://data.binance.vision/data/futures/um/monthly/markPriceKlines/{s}/1h/{s}-1h-{m}.zip",
}


def _load(name: str, path: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


example = _load("funding_filter_example", os.path.join(ROOT, "examples", "funding_filter.py"))


def fetch() -> None:
    """Download every file not yet in the cache (the momentum study's downloader: retries, backoff)."""
    dl = _load("crypto_momentum_fetch_data", os.path.join(HERE, "..", "crypto-momentum", "fetch_data.py"))
    os.makedirs(CACHE, exist_ok=True)
    jobs = [(s, kind, m) for s in SYMBOLS for kind in URLS for m in MONTHS]

    def one(job):
        s, kind, m = job
        path = os.path.join(CACHE, f"{s}-{kind}-{m}.zip")
        if os.path.exists(path):
            return "cached"
        try:
            raw = dl.get(URLS[kind].format(s=s, m=m))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "missing"
            raise
        zipfile.ZipFile(io.BytesIO(raw)).testzip()
        with open(path + ".part", "wb") as f:
            f.write(raw)
        os.replace(path + ".part", path)
        return "downloaded"

    with cf.ThreadPoolExecutor(4) as ex:
        done = list(ex.map(one, jobs))
    print({k: done.count(k) for k in sorted(set(done))})


def main() -> None:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        print(CREDIT)
        print()
        print("Funding filter on Binance USD-M perpetuals, 2023-01-01 to 2025-12-31 (design 0023, §7.1)")
        print("long from the next open while the last settled rate >= 0.01%; 0.04% per side; funding at the mark")
        print("Sharpe from daily returns (365 a year), with its 95% interval\n")
        for s in SYMBOLS:
            example.main(["--data", CACHE, "--symbol", s, "--start", "2023-01-01", "--end", "2025-12-31"])
            print()
    text = out.getvalue()
    print(text, end="")
    with open(RESULTS, "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    if sys.argv[1:] == ["fetch"]:
        fetch()
    else:
        main()
