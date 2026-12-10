# `weir.ta`'s reference fixtures (design 0019, §6.3)

- `series.csv`: 600 synthetic OHLCV bars (no market data), written once by
  `tests/ta_fixture.py --write-series`. Never regenerate it.
- `tradingview_reference.pine`: the Pine script that embeds those bars and plots
  every `ta.*` output `tests/test_ta.py` compares. `tests/ta_fixture.py --write-pine`
  renders it from `series.csv`, and a test checks the committed file is exactly that.
- `tradingview_reference.csv`: TradingView's export of that script. It is **not
  committed** (the owner's answer to question 2 of design 0019, §8): only its SHA-256
  is, in `tradingview_reference.csv.sha256`. `.gitignore` keeps the CSV out.

Without the CSV, `tests/test_ta.py`'s `TradingView` tests skip.

## Exporting TradingView's values

1. Open any chart on TradingView with at least 600 bars of history (for example
   BITSTAMP:BTCUSD, daily). The chart's own prices are not used, except by the three
   `chk_*` columns, which hold only relative differences between two computations.
2. Open the Pine Editor, paste the whole of `tradingview_reference.pine`, and choose
   "Add to chart". It should compile without errors and draw 61 lines in a pane.
3. From the chart's menu (the arrow next to the layout name), choose "Export chart
   data…". Choose the chart (not only the main series) with ISO time, and export.
4. Save the file as `tests/fixtures/ta/tradingview_reference.csv` (or anywhere, with
   `WEIR_TV_CSV` set to its path).
5. Run `python -m pytest tests/test_ta.py -k TradingView -s`. The first run fails
   `test_hash_is_recorded` and prints the command that writes
   `tradingview_reference.csv.sha256`; run it and commit that file. Note the
   TradingView and Pine versions (Pine v6) in the commit message.
6. The other tests then compare every column. `test_percentile_linear_interpolation_mode`
   prints which interpolation reproduces `ta.percentile_linear_interpolation` and
   `ta.median` (design 0019, D3).

Report every failing column: a difference means the library's definition (or its
reference-manual transcription) is not what TradingView computes, and must be fixed
before the definitions are frozen on main.
