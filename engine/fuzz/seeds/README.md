Seed inputs for the fuzz targets, one file per case, read along with the
corpus (`cargo +nightly fuzz run from_ir fuzz/corpus/from_ir fuzz/seeds/from_ir`,
as `.github/workflows/fuzz.yml` does).

`from_ir/` holds calendar tables as the `from_ir` target splices them into a
program after `calendar 0 ` (design 0018, §5.2): valid ones, and one for each
form the parser refuses (runs that continue each other, a group of one-bucket
runs, a group that saves no line or around a run that would merge, unused,
repeated or out-of-order shapes, touching parts, a group followed by one more
repetition of its block, a date beyond 2^53 at an inner corner).

`from_ir/rolling_ops` is a whole program instead (IR 14, design 0019): every
rolling op of phase 2, on count and time windows, for the target's
`Program::from_bytes` path; spliced after `calendar 0 ` it is refused, as
any text that isn't a table.

`from_ir/capacity_flag_word` is a whole program too (IR 15, design 0021):
`tests/golden/v15_capacity.weir-ir`, whose broker line has design 0022's flag
word, for the parser's flag-word and capacity paths.

`from_ir/margin_flag_word` is a whole program too (IR 16, design 0022):
`tests/golden/v16_margin.weir-ir`, whose broker line sets the flag word's
margin and financing bits, for the parser's checks of their params.

`from_ir/huge_windows` is a whole program too (IR 14): every count-window
kernel over the largest window a file may declare, 999,999,999 ticks (the
same program as `long_windows` in `engine/tests/common/mod.rs`). Loading it
reserved 8 to 16 GB a kernel and aborted under `-rss_limit_mb=2048`
(LUC-107); now its windows grow only as they fill.

`from_ir/cs_research` is a whole program too (IR 28, design 0024):
`tests/golden/v28_panel_cs_research.weir-ir`, for the parser's checks of the
cross-sectional research ops' params and of a regression's args.

`from_ir/events_v17` and `from_ir/events_v17_panel` are whole programs too
(IR 17, design 0023): `tests/golden/v17_events.weir-ir` (two event inputs, one
with periods, revisions and a delay, a ticked field, every accessor, `evper`)
and `tests/golden/v17_events_panel.weir-ir` (a per-instrument input and a
global one), for the parser's `event`, `field`, `evprog`, `ev` and `evper`
paths.
