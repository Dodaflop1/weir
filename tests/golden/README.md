# Golden files

Saved Weir programs of every IR version the Rust engine reads, with the output
bits they must produce (design 0006, §5.2). `cargo test` checks them
(`engine/tests/golden.rs`), and `engine/tests/robustness.rs` corrupts and
truncates them to check loading never panics.

- `NAME.weir-ir` with `NAME.golden`: the program must load, and both the
  backtest and the tick-by-tick schedule must reproduce every row of
  `NAME.golden`. A row is each input's `f64` bits, `->`, each output's `f64`
  bits (16 hex digits); any NaN matches any NaN. The expected bits were
  written by Weir's Python reference engine, and the Rust engine agreed.
- `NAME.weir-ir` with `NAME.panel-golden`: a panel program (design 0004)
  and a panel of data, `lanes N rows T` and then one line per present cell,
  by row then lane: `row lane: input bits -> output bits`. Both panel
  schedules (`Program::backtest_panel`, and `PanelStream::update` adding each
  lane at its first row) must reproduce every cell. The unit tests in
  `engine/src/panel_tests.rs` also plant bugs in the panel kernels and
  require these files to catch them.
- `NAME.weir-ir` with `NAME.error`: the program must be refused with that
  error (`Unsupported <op>`, `NeedsPython <field>`, `UnsupportedVersion <n>`
  or `Parse`).

`v6_panel` was refused (`Unsupported cs_rank`) until design 0004's phase 3;
since then it runs, so its `.error` file became a `.golden` file written by
the Python engine (the program file is unchanged but for a comment).

`v8_panel_strategy` is a panel strategy (design 0004, phase 5): IR 8, whose
`cs_account` op sums the sleeves into the account. It has a `.panel-golden`
(five instruments that list, delist with a position open and miss bars) and a
`.golden` (the same program on one instrument, a lane of one). `v8_future`
became `v9_future` when IR 8 was added, as `v6_panel` did before it: it pins
the refusal of a version this engine does not read yet.

`v9_portfolio` is a portfolio (design 0015, phase 2): IR 9, whose `portfolio`
op trades target weights from one shared cash account. It has a
`.panel-golden` (six instruments that list, delist with positions open, miss
a rebalance and a fill, a NaN open, cash shortfalls, weights scaled and
clipped, borrow) and a `.golden` (the same program on one instrument, a lane
of one, delisting on its last bar). `v9_future` became `v10_future` when IR 9
was added.

`v10_reverse_on_close` and `v10_panel_reverse` are brokers with two exit
slots (design 0016, phase 2): IR 10, whose stop-and-reverse brokers with a
market-on-close argument have 18 outputs, a bar's second exit in outputs 15
to 17. `v10_reverse_on_close` is one instrument on a quarter-tick grid, sized
by notional: reversals at the open closed again at the close, a NaN bar with a
reversal pending, and a reversal whose close overflows 2^53 ticks (its entry
is dropped and the market-on-close fills slot 1). `v10_panel_reverse` is a
`.panel-golden`: four instruments sized by a percentage of equity, a late
listing, gaps (one with a reversal pending across it) and reversals due on two
delisting bars, each closed again at that bar's close. The planted bugs in
`engine/src/broker.rs` must be caught by these files. `v10_future` became
`v11_future` when IR 10 was added.

`v9_portfolio_lots` and `v11_portfolio_ticks` are portfolios with lots and a
minimum notional (design 0015, phase 3), each a `.panel-golden` (six
instruments, three listing late, two delisting with positions open, gaps, a
NaN open, a lot that gets finer)
and a `.golden` (lane 0 alone, delisting on its last bar).
`v9_portfolio_lots` is IR 9 (lots and `min_notional` are values IR 9 already
carries): a long/short book with per-instrument lots of 0.01 to 5, NaN and
zero lots on some rows (fractional units), a minimum of 250, weights scaled to
`max_gross` and borrow. `v11_portfolio_ticks` is IR 11, whose `portfolio`
line has the tick's numerator and denominator: a cash account with no buffer
on a 0.01 grid, one tick of slippage and a commission per order, a minimum of
300, six cash shortfalls whose scaled buys are rounded to lots, one of them
dropped below the minimum, and lots that round targets to zero. The planted
bugs "lots rounded to the nearest" and "a scaled buy not checked against the
minimum again" (`engine/src/portfolio.rs`) must be caught by them.
`v11_future` became `v12_future` when IR 11 was added.

`v1_` to `v6_` files are the node format of IR 1 to 6 (what
`signal.ir.to_text()` writes, with the header set to the version); `v7_`,
`v8_`, `v9_`, `v10_` and `v11_` files were written by `signal.save()` (after a
comment line).

**Never regenerate these files.** They pin what existing programs compute: if
a change makes one fail, the change alters the output of a saved program,
which needs a new op name or a higher minimum IR version instead (0006, D2).
Add new files for new ops or versions.

`snapshots/` pins the snapshot format (design 0006, D7) across languages:
`golden_state.weir-ir` (saved by `signal.save()`), `golden_state.ticks` (its
input and output bits, tick by tick, with a `snapshot` line where the snapshot
was taken) and `golden_state.weir-state`, the snapshot Python's reference
engine wrote there (the Rust engine wrote the same bytes). The Rust test
`a_snapshot_written_by_python_restores_and_continues` (`engine/tests/snapshot.rs`)
and `tests/test_snapshots.py` restore it and require the recorded bits after
it, and that the same ticks still give the same bytes.
