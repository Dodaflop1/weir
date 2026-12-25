# Case study: do the splits find an edge that is there, and none where there is none?

Weir can train a model without letting it see the answers: labels are kept out of the features, and the splits drop the training rows whose labels overlap the test rows ([design 0030](../../docs/design/0030-labels.md)). Real markets can't check that, because nobody knows how much edge a feature really has. So this study makes the market up.

**The data.** 48 panels of 40 instruments over 900 days. In 24 of them, one feature predicts the next five days' return with a correlation of 0.03, which is small but typical of a feature that works. In the other 24, nothing predicts anything.

**The honest methods.** A linear model learns the return from the next open to five opens later. It is judged by purged k-fold and by purged walk-forward. Its walk-forward predictions then go into a strategy as an event input, and the strategy is compared with itself on random entries.

**The habits they replace**, on data with no edge: shuffled k-fold, walk-forward with no gap before the test window, and a confidence interval that treats overlapping 20-day returns as independent.

## Results

```text
Means over 24 panels each, of 40 instruments and 900 days, with standard errors:

                                                planted edge           no edge
purged k-fold, correlation (planted: 0.03)     0.033 ± 0.003     0.002 ± 0.004
purged walk-forward, daily correlation         0.033 ± 0.003     0.004 ± 0.003
  its yearly information ratio                   3.33 ± 0.32       0.34 ± 0.29
traded, yearly Sharpe ratio, no costs            1.53 ± 0.18       0.21 ± 0.13
  random entries, the median run's              -0.06 ± 0.03       0.02 ± 0.04
  percent of random runs beaten                       91 ± 4            58 ± 6

On random walks, calling the next 20 days' direction (the truth is 50%):
  shuffled k-fold                    72.4% ± 0.3%
  purged k-fold                      49.9% ± 0.5%
  walk-forward, no gap               52.9% ± 0.4%
  purged walk-forward                50.1% ± 0.4%

A signal with no edge, scored on 20-day returns: how often its 95% interval excludes zero:
  taking days as independent         57.0%
  reading the overlap                 6.0%

PASS: the planted edge is found
PASS: none is found where there is none
PASS: purged splits read 50% on random walks
PASS: the habits report an edge on noise
```

- **The planted edge is found at its true size**, by both kinds of split, and it survives being traded: 1.53 a year before costs, against about zero for random entries.
- **Where there is no edge, none is found.** All the numbers in that column are within two standard errors of zero (or of 50%).
- **The usual habits find one there.** Shuffled k-fold calls the direction of a random walk 72% of the time, because each test row's neighbours, with nearly the same label, are in the training set. Walk-forward without a gap gains three points the same way, at the start of each window. An interval that ignores the overlap declares a useless signal significant 57% of the time, where it promises 5%.

**One panel isn't enough to judge by.** On a single panel with no edge, the strategy can beat nearly every random run, or lose to nearly every one: the model leans the same way on many instruments at once, and random entries don't, so its results are spread wider than theirs. The table therefore averages 24 panels, with seeds fixed before they were run.

**What this doesn't show.** The market here has normal returns, no costs, no delistings and an edge that never fades. The study checks the method, not any strategy.

## Running it

```bash
python study.py   # about two minutes on four cores; writes results.txt
```

`tests/test_purged_labels_study.py` runs a small version.
