# Benchmark results

Machine: Windows 11, AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD, Python 3.13.9, numpy 2.3.4, pandas 2.3.3. Best of 5 runs. Single thread.

## Backtest (full history)

Max relative error is measured against exact two-pass recomputation at 2,000 sampled ticks.

| signal | ticks | pandas | weir | speed-up | pandas max rel. error | weir max rel. error |
|---|---:|---:|---:|---:|---:|---:|
| `mean_rev` | 100,000 | 4.3 ms | 2.8 ms | 1.5x | 1.2e-08 | 9.9e-15 |
| `vwap_dev` | 100,000 | 5.3 ms | 3.4 ms | 1.6x | 4.3e-10 | 4.2e-10 |
| `mean_rev` | 1,000,000 | 40.4 ms | 29.3 ms | 1.4x | 8.0e-08 | 5.9e-15 |
| `vwap_dev` | 1,000,000 | 58.7 ms | 34.4 ms | 1.7x | 1.9e-10 | 1.8e-10 |
| `mean_rev` | 10,000,000 | 416.2 ms | 301.4 ms | 1.4x | 4.5e-06 | 5.5e-15 |
| `vwap_dev` | 10,000,000 | 612.8 ms | 356.8 ms | 1.7x | 3.6e-10 | 3.3e-10 |

## Live (one new tick -> one signal value)

pandas has no incremental mode, so the usual approach is to recompute the signal on a trailing buffer every tick. Weir updates O(1) state.

| signal | pandas (recompute buffer) | weir via Python | weir engine only |
|---|---:|---:|---:|
| `mean_rev` | 441 µs | 1.02 µs | 37 ns |
| `vwap_dev` | 637 µs | 1.02 µs | 47 ns |
