"""Cross-sectional signal: rank instruments against each other at each timestamp.

One signal runs over a panel of 40 synthetic stocks in 4 sectors. Stocks list
and delist during the sample, so the universe changes over time. The signal:

1. computes 20-day momentum for each stock on its own bars,
2. keeps only liquid stocks (20-day average traded value above a threshold),
3. z-scores momentum within each sector (`by=sector`), among the liquid stocks,
4. ranks the result across the whole market and picks the top 5.

It then runs the same signal live: each stock's daily bar arrives as its own
tick, in a random order, and an Assembler closes each day once every listed
stock has reported, or 2 seconds after the day's first tick (design 0004, D6).
The ticks are replayed, so the 2 seconds are counted on the feed's own clock,
not on the computer's: a slow computer gives the same result. The live log,
re-run as a backtest, gives the live values bit for bit, and they equal the
backtest above.

Run it with `python examples/cross_sectional.py`. The backtest uses the default
engine choice (`engine="auto"`), so it runs on whichever engine supports panels.
"""
import numpy as np
import pandas as pd

from weir import Bool, Category, Price, Ratio, Volume, cs_count, cs_rank, cs_top, cs_zscore, lag, log, rolling_mean, signal

SECTORS = ["energy", "health", "tech", "utilities"]


def make_panel(n_stocks=40, n_days=500, seed=7):
    """A long frame indexed by (timestamp, instrument), with listings and delistings."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2022-01-03", periods=n_days)
    frames = []
    for i in range(n_stocks):
        # Most stocks trade the whole sample; some list late and some delist early.
        start = int(rng.integers(0, n_days // 3)) if i % 4 == 0 else 0
        end = int(rng.integers(2 * n_days // 3, n_days)) if i % 5 == 0 else n_days
        n = end - start
        close = 50 * np.exp(np.cumsum(rng.normal(0.0002, 0.02, n)))
        volume = rng.lognormal(np.log(20_000 + 5_000 * (i % 7)), 0.6, n)
        frames.append(pd.DataFrame({
            "timestamp": days[start:end],
            "instrument": f"S{i:02d}",
            "close": close,
            "volume": volume,
            "sector": SECTORS[i % len(SECTORS)],   # labels; Weir numbers them for you
        }))
    return pd.concat(frames).set_index(["timestamp", "instrument"]).sort_index()


@signal
def sector_momentum(close: Price, volume: Volume, sector: Category) -> {"z": Ratio, "rank": Ratio, "pick": Bool,
                                                                        "universe": Ratio}:
    mom = log(close / lag(close, 20))                        # each stock, its own bars
    liquid = rolling_mean(close * volume, 20) > 1_000_000    # a causal universe filter
    z = cs_zscore(mom, by=sector, among=liquid)              # momentum relative to the sector
    return {
        "z": z,
        "rank": cs_rank(z, pct=True),                        # 0..1 across the whole market
        "pick": cs_top(z, 5),                                # the 5 highest z-scores
        "universe": cs_count(z),                             # how many stocks were ranked
    }


def main():
    panel = make_panel()
    out = sector_momentum.backtest(panel)

    listed = panel.groupby(level="instrument").size()
    last_day = panel.index.get_level_values("timestamp").max()
    alive = panel.xs(last_day, level="timestamp").index
    print(f"panel: {len(panel):,} rows, {len(listed)} instruments, "
          f"{len(listed) - len(alive)} delisted before the last day")

    universe = out["universe"].groupby(level="timestamp").max()
    print(f"stocks ranked per day after the 20-day warm-up: median {universe.median():.0f}, "
          f"min {universe.min():.0f}, max {universe.max():.0f}")

    picks = out["pick"] == 1.0
    per_day = picks.groupby(level="timestamp").sum()
    print(f"days with 5 picks: {(per_day == 5).sum()} of {len(per_day)}")

    # Do the picks beat the market over the next 5 days? (A random walk: they shouldn't.)
    fwd = panel["close"].groupby(level="instrument").transform(lambda c: c.shift(-5) / c - 1)
    picked, everyone = fwd[picks].mean(), fwd[out["z"].notna()].mean()
    print(f"mean 5-day forward return: picks {picked:+.3%}, ranked universe {everyone:+.3%}")

    print("\nlast day's picks:")
    last = out.xs(last_day, level="timestamp")
    top = last[last["pick"] == 1.0].sort_values("z", ascending=False)
    top = top.join(panel.xs(last_day, level="timestamp")["sector"])
    print(top[["sector", "z", "rank"]].round(3).to_string())

    run_live(panel, out)


def run_live(panel, out):
    """The same signal live: one tick per stock per day, assembled into cross-sections."""
    codes = {name: float(i) for i, name in enumerate(sorted(SECTORS))}  # live takes Category codes
    times = panel.index.get_level_values("timestamp")
    first = panel.index.get_level_values("instrument")[times == times.min()]
    last_day = panel.reset_index().groupby("instrument")["timestamp"].max()
    live = sector_momentum.live(universe=list(first))
    now = 0.0                                                # the replayed feed's time, in seconds
    # Wait for every listed stock, at most 2s. On a real feed leave `clock=` out: it is the computer's own clock.
    asm = live.assembler(expect="universe", deadline="2s", clock=lambda: now)
    rng = np.random.default_rng(1)
    for day, today in panel.groupby(level="timestamp"):
        today = today.droplevel("timestamp")
        for inst in today.index.difference(live.universe):
            live.add(inst)                                      # a listing, announced before its first bar
        for inst in rng.permutation(today.index):               # ticks arrive in any order,
            now += 0.04                                         # 40 ms apart: a day's 40 are in after 1.6s
            bar = today.loc[inst]
            for step in asm.push(inst, day, close=bar.close, volume=bar.volume, sector=codes[bar.sector]):
                pass                                            # step.values: {stock: outputs}; act on them here
        for inst in last_day.index[last_day == day]:
            live.remove(inst)                                   # delisted after today's bar
    asm.flush()

    replayed = sector_momentum.backtest(live.log)
    reasons = pd.Series([reason for _, reason, _, _ in asm.closes]).value_counts().to_dict()
    same = np.array_equal(replayed.reindex(out.index).to_numpy(), out.to_numpy(), equal_nan=True)
    print(f"\nlive: {len(asm.closes)} days closed {reasons}, {len(asm.late)} late ticks; "
          f"backtest(live.log) == backtest(panel), bit for bit: {same}")
    assert same


if __name__ == "__main__":
    main()
