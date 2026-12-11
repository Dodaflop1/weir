# `weir.ta`'s reference fixtures (design 0019, §6.3)

- `series.csv`: 600 synthetic OHLCV bars (no market data), written once by
  `tests/ta_fixture.py --write-series`. Never regenerate it.
- `tradingview_reference.pine`: the Pine script that embeds those bars and plots
  every `ta.*` output `tests/test_ta.py` compares (64 plots, Pine's limit). It also
  plots six indicators of a copy of the close with bars missing (`gap_*`, for the NaN
  rules) and one column, `chk`, that checks the chart-bound built-ins against their
  manual definitions. `tests/ta_fixture.py --write-pine` renders it from
  `series.csv`, and a test checks the committed file is exactly that.
- `tradingview_reference.csv`: TradingView's export of that script. It is **not
  committed** (the owner's answer to question 2 of design 0019, §8): only its SHA-256
  is, in `tradingview_reference.csv.sha256`. `.gitignore` keeps the CSV out.

Without the CSV, `tests/test_ta.py`'s `TradingView` tests skip.

## Exporting TradingView's values

"Export chart data" may need a paid TradingView plan.

1. Open any chart on TradingView with at least 600 bars of history (for example
   BITSTAMP:BTCUSD, daily). The chart's own prices are not used, except by the `chk`
   column, which holds only relative differences between two computations.
2. Open the Pine Editor, paste the whole of `tradingview_reference.pine`, and choose
   "Add to chart". It should compile without errors and draw 64 plots in one pane.
3. From the chart's menu (the arrow next to the layout's name, top right), choose
   "Export chart data…". As far as I know, the dialog asks for the chart to export
   (choose the one the script is on) and a time format (choose ISO time; UNIX time
   works too), then "Export", which downloads a CSV of the chart's bars with one column
   per plot, named by the plot's title. If the dialog offers other choices, keep every
   column of the script. The test needs the columns named in `tests/ta_fixture.py`'s
   `COLUMNS` and says which are missing.
4. Save the file as `tests/fixtures/ta/tradingview_reference.csv` (or anywhere, with
   `WEIR_TV_CSV` set to its path).
5. Run `python -m pytest tests/test_ta.py -k TradingView -s`. The first run fails
   `test_hash_is_recorded` and prints the command that writes
   `tradingview_reference.csv.sha256`; run it and commit that file. Note the
   TradingView and Pine versions (Pine v6) in the commit message.
6. The other tests then compare every column. `test_nan_rule` prints which NaN rule
   TradingView's built-ins follow on the gapped close, and
   `test_percentile_linear_interpolation_mode` which interpolation reproduces
   `ta.percentile_linear_interpolation` and `ta.median` (design 0019, D3).

Only bars 0 to 599 are read, found by the `bar` column (the script's `bar_index`).
Rows for the chart's other bars, and any extra columns, are ignored, so the chart's
history can be longer than 600 bars.

Report every failing column: a difference means the library's definition (or its
reference-manual transcription) is not what TradingView computes. Before the first
release that ships `weir.ta`, the definition can be corrected by re-pinning its
goldens, with the owner's approval; after it, only with a new convention name and
W0920 (design 0019, §12).
