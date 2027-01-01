# Plan: a paper run lasting days

**Plan, not approved. The start date and the price source are not decided.**

State on 1 January 2027. This is the paper run of item 11 in `docs/design/0042-stability.md`, which uses the runner of `docs/design/0034-paper-trading-and-connectors.md`. Nothing is scheduled and nothing is running. No source has been cleared for it.

## Purpose

Evidence that `weir run` works outside its tests: bars that arrive over days, planned and unplanned stops and restarts, and at the end `weir replay` showing that the backtest of the same bars gives the same run bit for bit.

It tests the software, **not whether a strategy makes money**. The report must say so at the top.

## The run

| | |
|---|---|
| Market | BTC and ETH against the dollar, together: with two instruments, steps where one is late are tested too |
| Bars | 1 minute, `--calendar 24/7`, `--deadline 40s` |
| Strategy | The paper-trading guide's `trend` (EMA 10/30 cross), with `sleeves=2`, a 0.2% stop, a 0.4% target and 0.1% commission (appendix) |
| Warm-up | The 7 days before the start |
| Length | 14 days in a row, about 20,160 steps |
| Version | The published `weir-signals==0.9.0`, pinned. No change of version or rules midway |
| Orders | On paper. No broker, account, key or real money |

On 7 days of real prices the strategy closed 347 trades: 157 exits, 101 stops, 89 targets. The guide's own 1% stop was hit once in 347 trades, which is why the stop is tighter. Count again on the chosen source before the rules are fixed.

## Daily schedule

One scheduled cloud session a day, from 23:11 to about 01:01 UTC. Each one:

1. starts on a new machine, installs the pinned version and restores the run from a **private** repository;
2. starts the feeder, which fetches the bars missed since the last window (about 22 hours);
3. follows the live feed for about 110 minutes, across midnight UTC, so the end-of-day check happens live;
4. stops, runs `weir replay`, saves the state and writes a summary.

That is 14 windows and about 25 live hours. About 90% of the minutes are caught up after a restart rather than followed live, and the report must say so: it isn't one process running for 14 days.

- **Why one long window:** the cost follows the number of sessions, not their minutes, because waiting on a background script uses no model time. Two windows a day would add restarts, not a new kind of test. Measure the cost in the rehearsal.
- **Why not the owner's PC:** it would be the only truly continuous run, but it needs setup, no sleep and no update restarts.
- **Not tested:** whether the machine stays awake for 110 minutes. About 20 minutes was seen; a background command may last 2 hours at most. If it doesn't, use one 55-minute window (about 13 live hours) and lower the pass mark before the start.

**The state can't go on a branch of this repository.** A run's directory holds every bar, this repository is public, and no source found allows redistribution without conditions. Only counts, hashes and the report go here. The private repository would grow to about 26 MB.

## The feeder

A separate program that asks the source for closed bars and appends them to `feed/DAY.csv`, which `weir run --bars follow:feed` reads.

- One request per instrument per minute at most, more only to catch up. On a 429 it slows down.
- It passes a bar on only once it ended at least 15 seconds ago by the clock, and never one without values.
- It logs when each bar arrived, and every error, in `arrivals.csv`. The verdict compares this log with the run's record.
- A bar whose values changed is written again, so that the run notes it as revised.
- It applies the forced faults from a list fixed beforehand. Altered bars are listed in the report, so nobody takes them for market data.

## Success and failure, fixed before the start

**Pass, all of:**

- 14 days covered, with at least 12 of 14 windows and 20 live hours.
- Every daily check says ok, and `weir replay` exits 0 after every window. At the end it exits 0 on both engines.
- An uninterrupted run over the recorded bars, with the same arrival times, gives identical bars, steps, outputs, trades and fills.
- Every bar in the feeder's log is in the record, or listed as late, repeated or revised. Missing-bar counts match the log.
- Every forced disturbance had the result written down for it beforehand.
- At least 100 trades, with at least 20 stops and 20 targets.

**Fail:**

- Exit code 2, or a replay that differs: a wrong result. Report it at once; under D16 it restarts 0.9's eight weeks.
- A bar lost, used twice or used before its end; a restart that can't continue; a crash of `weir run`. Fix and run again. These restart the eight weeks only if a result was wrong.

**An interruption that doesn't count, but is listed:** the source down or refusing, a machine lost, a schedule that didn't fire, a fault in our own feeder or script. The next window catches up. If more than 7 days of bars are lost, or too few windows ran, the result is "inconclusive": extend once by up to 7 days, otherwise start again.

## Disturbances

- **By themselves:** a new machine and a catch-up in every window, midnight UTC, minutes without trades. Perhaps late bars and outages.
- **Forced, on dates fixed beforehand:** SIGKILL in the middle of a minute (4 times) and during catch-up (4), SIGTERM (every window), a dropped bar (2), a late bar (2), a revised bar (2), the feed down for 10 minutes (2), `state.json` deleted (1), one window skipped (1).
- **Clock change:** 24/7 bars in UTC wouldn't show one, and none falls in January or February 2027 (US 14 March, EU 28 March). Not covered.

## Price sources

Most terms pages couldn't be opened from the cloud environment, so most of this comes from search extracts. **No free source of 1-minute prices was found whose terms clearly allow testing published software, running it unattended and publishing a report.** This is not legal advice.

| Source | What it offers | Terms |
|---|---|---|
| **Coinbase Exchange** public candles (first choice, if permitted) | 1-minute, no key, 300 bars a request, by start and end. Seen in search extracts only | Dated 7 August 2026. **Not read in full**: only clauses 2, 3.2 and 3.5 were seen word for word. They don't clearly allow the plan (next section) |
| **Gemini** | Candles; details not checked | **Not read in full.** An extract allows to "receive, download, store, and copy" for a Permitted Use, described as personal or internal use and analysis of prices. No redistribution. The prohibited uses were not seen |
| **Kraken** | Only the last 720 candles: 12 hours of 1-minute bars, too few for one window a day | **Not read in full.** Its API guide asks for prior permission for non-personal commercial use |
| **Binance.US** | 1-minute, no key, 1,000 bars a request (its API docs on GitHub) | **Not read.** |
| **Binance.com**, `data-api.binance.vision` | As above (its API docs on GitHub) | Its API market data terms and general terms: **not read.** Not to be used |
| **Binance** daily files, `data.binance.vision` | Complete, but about 3 hours after the day ends, so nothing arrives live | Dataset terms v1.1 read: CC BY-NC-SA, no hosting for others. They also make the general terms apply, which were **not read.** Not to be used |
| **Bitstamp** | 1-minute, 1,000 bars a request (search extract) | **Not read in full.** Its API page mentions a signed licence for commercial use |
| **Yahoo** | 1-minute, 7 days back without gaps, values about 20 s after the close | **Not read.** Secondary sources say automated collection isn't allowed. Used for the first prototype; not to be used again |
| **Pyth** | Not checked further | **Not read in full.** A summary says private, non-commercial use and no unauthorised API access |
| **CoinXview** | Free candles, aggregated from 22 exchanges | **Not read in full.** Free with a credit, but nothing found shows it may pass the exchanges' data on |

**Held, not to be built:** NOAA's 1-minute space-weather readings. The US weather service puts its information in the public domain, so the terms look clean, but they aren't prices. The run would test arrival, gaps, restarts and replay, not a market feed. To confirm first: that the disclaimer covers these files, how live they are, and that only about 24 hours are kept.

### The Coinbase question

**Put off by the owner on 24 December 2026. No email has been sent, and no permission has been asked for or given.** No Coinbase prices were ever fetched.

- **Clause 2** limits use to "personal or research purposes".
- **Clause 3.2** forbids, without written consent, passing on works "derived from the Market Data". A report might be one, even without prices.
- **Clause 3.5** forbids using the data to "validate, benchmark, or otherwise improve any ... algorithm ... or other automated system". That might cover testing Weir itself.

So a general "personal use is fine" wouldn't be enough; an answer has to name both the test and the report. A draft, never sent:

> I'm an individual developing Weir, a free, open-source Python library for backtesting trading signals. I'd like written permission to use your public Exchange candles (BTC-USD and ETH-USD, 1-minute) for one test of about 14 days, plus a short rehearsal.
>
> - Scheduled software would request the candles about once a minute per product for two hours a day, plus catch-up requests.
> - An AI assistant would operate the run. The data would not be used to train any AI model.
> - The test validates Weir itself. No real trades are made.
> - Prices would be stored privately and not redistributed.
> - I would publish a report with counts and pass/fail results, but no prices.
>
> Do sections 2, 3.2 and 3.5 of your Market Data Terms allow this? If not, would you give written consent, and on what conditions?

## What the owner must decide

1. **The price source.** Ask Coinbase (or Gemini) for written permission, choose another source after reading its terms in full, or accept a source that isn't prices.
2. **Access:** allow that one web address in the cloud environment.
3. **A private repository** for the run's saved data.
4. **The schedule:** one cloud run a day for 14 days, and its cost, once the rehearsal has measured it.
5. **The start date.**

## The build, once approved

A new `case-studies/paper-run/`: `README.md` (these rules, later the report), `strategy.py`, `feeder.py` (about 120 lines), `window.sh` (about 150), `faults.json`, `verdict.py` (about 150) and tests. No change to Weir. Then a rehearsal of two windows that doesn't count, then the 14 days.

**The rehearsal checks first,** before anything depends on it: the source answers without a key; 22 hours and 7 days can be fetched; how long after its close a bar appears (up to 40 s: set the wait to fit; longer: raise the wait and the deadline); whether the running minute is returned; whether bars fetched again later have changed; minutes without trades; the limits at this pace; the machine stays awake for the window; the session can read and write the private repository.

## What the prototype showed

**On the published `weir-signals==0.9.0`, 1 January 2027.** Python 3.13.18, numpy 2.6.0, pandas 3.1.2, Linux x86-64. The Python files of the installed wheel are identical to those of tag `v0.9.0` (`dc6906d`). Bars generated by `gen.py`, no market data.

- **Recorded bars, 7 days (10,080 steps of two instruments).** One uninterrupted run, and one killed 11 times with SIGKILL at random moments and continued each time. Their bars, steps, outputs, trades, fills and closes are identical byte for byte. Of the 373 trades, 307 ended by an exit, 57 at the target and 9 at the stop. `weir replay` exits 0 for both runs on both engines, and the trades' prices, P&L and reasons equal those of a plain `backtest` of the file.
- **Live, by the clock, 12:31 to 12:51 UTC:** 40 steps after a 7-day warm-up. SIGKILL in the middle of a minute and a restart; SIGTERM; the state pushed to a local git repository, all working files deleted and restored in another directory, 3 minutes down; one bar dropped, one late (W0903, not used), one revised (ignored and noted); the feed off for 2 minutes. Both absent bars were counted (W0948), and `weir replay` exits 0 on both engines. Every other bar the feeder passed on is in the record once. Only 3 trades closed in it, none at a stop.
- **No difference from the backtest was found.**

**Before the release, 23 December 2026,** on a local build of an earlier commit (`a767cbd`) with real prices: the same two tests with the same outcome.

**Not tested:** a live midnight, a full 110-minute window, a scheduled session with a private repository, and any real source on the published version.

## Appendix: the prototype's scripts

Put them in one directory, with a virtual environment that has `weir-signals==0.9.0` in `../v`. They use generated bars only. The first prototype's feeder downloaded from Yahoo and was otherwise the same; that download is left out, because Yahoo is not to be used again.

### `gen.py`: generated bars

```python
"""Generated 1-minute bars, no market data: two seeded random walks. Any minute has the same bar whenever it is asked for.
`python gen.py OUT.csv [END]` writes the 7 days before END (ISO minute; default now)."""
import datetime as D, functools, sys
import numpy as np
NAMES = ("AAA", "BBB"); BASE = int(D.datetime(2026, 12, 20, tzinfo=D.timezone.utc).timestamp()); N = 60 * 1440
iso = lambda t: D.datetime.fromtimestamp(t, D.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
@functools.cache
def walk(name):
    rng = np.random.default_rng([3, NAMES.index(name)])
    close = np.round((40_000, 1_500)[NAMES.index(name)] * np.exp(np.cumsum(rng.normal(0, 4e-4, N))), 2)
    open_ = np.r_[close[:1], close[:-1]]; wick = np.abs(rng.normal(0, 2e-4, (2, N)))
    return [[repr(float(x)) for x in row] for row in zip(open_, np.round(np.maximum(open_, close) * (1 + wick[0]), 2),
                                                     np.round(np.minimum(open_, close) * (1 - wick[1]), 2), close)]
def bar(name, t): return walk(name)[(t - BASE) // 60]
if __name__ == "__main__":
    end = int(D.datetime.fromisoformat(sys.argv[2]).timestamp() if len(sys.argv) > 2 else D.datetime.now().timestamp()) // 60 * 60
    with open(sys.argv[1], "w") as f:
        f.write("t,instrument,open,high,low,close\n")
        for t in range(end - 7 * 86400, end, 60):
            for s in NAMES: f.write(",".join([iso(t), s, *bar(s, t)]) + "\n")
```

### `strat.py`: the strategy

```python
from weir import Costs, Orders, Price, crossover, crossunder, ema, from_entry, percent_of_equity, strategy, where

@strategy(size=percent_of_equity(50), capital=20_000, sleeves=2, costs=Costs(commission_pct=0.1))
def trend(open: Price, high: Price, low: Price, close: Price) -> Orders:
    fast, slow = ema(close, 10), ema(close, 30)
    return Orders(entry=where(crossover(fast, slow), 1.0, 0.0), exit=crossunder(fast, slow),
                  stop=from_entry(-0.002), target=from_entry(0.004))
```

### `feeder.py`: the feeder

```python
"""Take gen.py's bars as the clock passes them and append each closed one to feed/DAY.csv. --faults: JSON {"drop"|"late"|"revise": ["SYM@ISO-minute"]}"""
from gen import NAMES,bar
import csv,glob,json,os,signal,sys,time,datetime as D
root=sys.argv[1]; start=int(D.datetime.fromisoformat(sys.argv[2]).timestamp()); F=json.loads(sys.argv[3]) if len(sys.argv)>3 else {}
S=NAMES; have={}; os.makedirs(root+"/feed",exist_ok=True); done=set(); arr=open(root+"/arrivals.csv","a",buffering=1)
iso=lambda t:D.datetime.fromtimestamp(t,D.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
for f in sorted(glob.glob(root+"/feed/*.csv")):
    for r in csv.DictReader(open(f)): have[r["instrument"],r["t"]]=[r[c] for c in("open","high","low","close")]
stop=[]; signal.signal(signal.SIGTERM,lambda *a:stop.append(1))
first=max((k[1] for k in have),default=None)
while not stop:
    rows=[]
    for s in S:
        now=time.time()
        for t in range(start,int(now),60):
            v=bar(s,t)
            if now<t+60+15: continue      # 15 s to settle
            k=(s,iso(t)); key=f"{s}@{iso(t)}"; v=list(v)
            if key in F.get("drop",[]): continue
            if key in F.get("late",[]) and now<t+60+150: continue
            if key in F.get("revise",[]) and now>t+60+60 and k in have and key not in done: v[3]=v[2]; done.add(key)
            elif key in done: continue
            if have.get(k)!=v: rows.append((k[1],s,v,now-t-60,"revised" if k in have else "new")); have[k]=v
    for t,s,v,lag,what in sorted(rows,key=lambda r:(r[0],r[1])):
        p=f"{root}/feed/{iso(time.time())[:10]}.csv"; n=not os.path.exists(p)
        with open(p,"a") as f: f.write(("t,instrument,open,high,low,close\n" if n else "")+",".join([t,s,*v])+"\n")
        arr.write(f"{iso(time.time())},{s},{t},{what},{lag:.0f}\n")
    for _ in range(100):
        if stop: break
        time.sleep(.1)
```

### `kill.sh`: 7 recorded days, 11 kills

```bash
# 7 days of generated bars: an uninterrupted run, then the same killed at random moments until KILLS kills have landed
cd "$(dirname "$0")"; W=../v/bin/weir; A="--bars hist.csv --bar 1min --calendar 24/7"; KILLS=11; K=0; N=0
rm -rf h1 k; ../v/bin/python gen.py hist.csv 2027-01-01T12:00:00+00:00; wc -l hist.csv
$W run strat.py $A --run h1 | tail -2; echo "uninterrupted rc ${PIPESTATUS[0]}"
while [ $K -lt $KILLS ] && [ $N -lt 40 ]; do N=$((N+1)); $W run strat.py $A --run k >k.log 2>&1 & p=$!; sleep 0.$((RANDOM%600+300)); [ $((RANDOM%2)) = 0 ] && sleep 0.5
  kill -9 $p 2>/dev/null; wait $p 2>/dev/null; r=$?; [ $r = 137 ] && { K=$((K+1)); echo "kill $K after $(cat k/steps/*.csv 2>/dev/null | wc -l) step lines"; }; [ $r = 0 ] && { echo "finished before kill $((K+1))"; break; }; done
$W run strat.py $A --run k | tail -2; echo "continued rc ${PIPESTATUS[0]}, kills landed $K"
grep -o 'restart.*' k/events.csv | sort | uniq -c
for e in rust python; do for r in h1 k; do $W replay $r --engine $e; echo "replay $r $e rc $?"; done; done
for f in bars steps outputs trades.csv fills.csv closes.csv; do diff -rq h1/$f k/$f >/dev/null && echo "same $f" || echo "DIFFERENT $f"; done
```

### `scenario.sh`: the live test, about 20 minutes; needs `strat.py` copied into `live/` first

```bash
set -u; cd "$(dirname "$0")"; W=../v/bin/weir; PY=../v/bin/python; say(){ echo "[$(date -u +%T)] $*"; }
ST=$(date -u -d '-20 min' +%Y-%m-%dT%H:%M:00+00:00)
$PY gen.py live/warm.csv $ST
run(){ (cd $1; exec ../$W run strat.py --bars follow:feed --run run --bar 1min --calendar 24/7 --universe AAA,BBB --deadline 40s ${2:-} ${3:-}) >> out.txt 2>&1 & R=$!; }
at30(){ sleep $(( (90 - 10#$(date +%S)) % 60 + $1*60 )); }
$PY feeder.py live $ST >>out.txt 2>&1 & F=$!; sleep 8
run live --warmup warm.csv; say start $R; at30 3
kill -9 $R; say "SIGKILL mid-bar"; sleep 2; run live; say restarted; at30 2
kill -TERM $R $F; wait $R; say "SIGTERM rc $?"
rm -rf bare.git wt; git init -q --bare bare.git; git init -q wt; cp -r live/* wt/; rm -f wt/run/.gitignore; (cd wt; git add -Af .; git -c user.name=x -c user.email=x@localhost commit -qm s; git push -q ../bare.git HEAD:state); rm -rf live wt
say "state saved, everything deleted; down 3 min"; at30 2
git clone -q -b state bare.git live2; m(){ date -u -d "+$1 min" +%Y-%m-%dT%H:%M:00Z; }
FA="{\"drop\":[\"BBB@$(m 1)\"],\"late\":[\"AAA@$(m 2)\"],\"revise\":[\"BBB@$(m 3)\"]}"; say "faults $FA"
$PY feeder.py live2 $ST "$FA" >>out.txt 2>&1 & F=$!; sleep 8; run live2; say "restored elsewhere"; at30 6
kill $F; say "feed down"; at30 2; $PY feeder.py live2 $ST "$FA" >>out.txt 2>&1 & F=$!; say "feed back"; at30 2
kill -TERM $R $F; wait $R; say "end rc $?"
(cd live2; for e in rust python; do ../$W replay run --engine $e; echo "replay $e rc $?"; done)
```

### `indep.py`: the trades against a plain backtest, after `kill.sh`

```python
# the uninterrupted and the killed run's trades against a plain backtest of the file, outside weir.run
import pandas as pd
from strat import trend
d = pd.read_csv("hist.csv", parse_dates=["t"], float_precision="round_trip").set_index(["t", "instrument"])
r = trend.backtest(d); b = r.trades
print("backtest", len(b), b.reason.value_counts().to_dict(), "columns", list(b.columns))
for n in ("h1", "k"):
    x = pd.read_csv(f"{n}/trades.csv", float_precision="round_trip")
    y = b[b.reason != "end"].copy() if (b.reason == "end").any() else b
    key = ["entry_time", "instrument"]
    x["entry_time"] = pd.to_datetime(x.entry_time, utc=True); y = y.reset_index(); y["entry_time"] = pd.to_datetime(y.entry_time, utc=True)
    name = "instrument" if "instrument" in y else next(c for c in y if y[c].isin(["AAA"]).any()); y = y.rename(columns={name: "instrument"})
    x, y = x.sort_values(key).reset_index(drop=True), y.sort_values(key).reset_index(drop=True)
    print(n, len(x), len(y), {c: bool((x[c].to_numpy() == y[c].to_numpy()).all()) for c in ("entry_price", "exit_price", "pnl", "reason") if len(x) == len(y)})
```

### `lost.py`: no bar lost or used twice, after `scenario.sh`

```python
# every bar the feeder handed on is in the run's record exactly once, or listed as late
import csv, glob, datetime as D
iso = lambda us: D.datetime.fromtimestamp(int(us) / 1e6, D.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
fed = {(r[1], r[2]) for r in csv.reader(open("live2/arrivals.csv")) if r[3] == "new"}
rec = []
for f in glob.glob("live2/run/bars/*.csv"):
    rows = list(csv.reader(l for l in open(f) if not l.startswith("#"))); i = next(j for j, x in enumerate(rows[-1]) if x in ("AAA", "BBB"))
    rec += [(r[i], iso(r[1 - i] if i < 2 else r[0])) for r in rows[1:]]
print("fed", len(fed), "| not in the record", sorted(fed - set(rec)), "| recorded twice", len(rec) - len(set(rec)))
```
