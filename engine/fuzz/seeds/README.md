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
