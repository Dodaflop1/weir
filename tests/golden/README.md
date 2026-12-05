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
- `NAME.weir-ir` with `NAME.error`: the program must be refused with that
  error (`Unsupported <op>`, `NeedsPython <field>`, `UnsupportedVersion <n>`
  or `Parse`).

`v1_` to `v6_` files are the node format of IR 1 to 6 (what
`signal.ir.to_text()` writes, with the header set to the version); `v7_`
files were written by `signal.save()`.

**Never regenerate these files.** They pin what existing programs compute: if
a change makes one fail, the change alters the output of a saved program,
which needs a new op name or a higher minimum IR version instead (0006, D2).
Add new files for new ops or versions.
