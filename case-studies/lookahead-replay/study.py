"""Can tomorrow's data change a decision the system already made today?

    pip install numpy pandas matplotlib
    python study.py          # prints the report (results.txt is one run), redraws figure.png and site/data.js

Offline and deterministic: every number comes from seeded synthetic data.
About half a minute with the Rust engine; Weir's Python engine gives the same
bits, a few times slower.

The story, in the order the report runs it:

1. A backtest that looks convincing, on prices where no real edge exists.
2. The check: replay the same history twice, then change only the data after a
   cutoff and see whether any decision before the cutoff moves.
3. Trace the first change back to the input, and the line, that saw the future.
4. Fix that line; re-check on seeds and cutoffs never used before.
5. Four more ways to leak, and which check catches each one.
6. What Weir's compiler refuses, in its own words.
7. The same bug on a real clock, with daylight saving.

The pipeline is in pipeline.py and the check in replay_check.py, which works on
any pipeline. Options: --no-figure skips figure.png (no matplotlib needed);
--site PATH writes the website's data there instead of site/data.js.
"""

import argparse
import contextlib
import inspect
import io
import json
import os
import runpy
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pipeline as P  # noqa: E402
import replay_check as R  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

COLUMNS = ["decision"] + P.INPUT_NAMES
LATE = [19, 20, 21, 22, 23]


def flawed(prices):
    return P.run_pipeline(prices, P.known_at_flawed)


def fixed(prices):
    return P.run_pipeline(prices, P.known_at_fixed)


def check(run, prices, cutoffs, seeds):
    return R.check(run, prices, cutoffs, change_future=P.change_the_future, seeds=seeds, columns=COLUMNS)


def decisions_moved(result):
    c = result.change("decision")
    return c.rows if c else 0


def inputs_moved(result):
    return [c.column for c in result.changes if c.column != "decision"]


def stamp(prices, i):
    return prices.index[i].strftime("%Y-%m-%d %H:%M")


def code_line(fn, needle):
    lines, start = inspect.getsourcelines(fn)
    for offset, text in enumerate(lines):
        if needle in text:
            return f"{os.path.basename(inspect.getsourcefile(fn))}:{start + offset}", text.strip()
    raise LookupError(needle)


def rule(title):
    print(f"\n{title}\n{'-' * len(title)}")


def main(argv=None):
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--no-figure", action="store_true", help="don't redraw figure.png")
    args.add_argument("--site", default=os.path.join(HERE, "site", "data.js"),
                      help="where to write the website's data (default: site/data.js)")
    args = args.parse_args(argv)
    site = {}

    prices = P.make_prices(P.DESIGN_SEED)
    print(f"Data: {len(prices):,} hourly prices from a random walk (seed {P.DESIGN_SEED}), "
          f"{stamp(prices, 0)} to {stamp(prices, -1)} local time.")

    # --- 1. The convincing backtest -----------------------------------------------
    rule("1. The backtest")
    base = flawed(prices)
    sr_flawed, ret_flawed, eq_flawed = P.backtest(base)
    print(f"Sharpe ratio {sr_flawed:.2f}, total return {ret_flawed:+.0%} over two years, no trading costs.")
    print("On a random walk the honest Sharpe ratio is about 0. This one is too good to be true.")

    # --- 2. The check --------------------------------------------------------------
    # Ten days picked at random from the middle of the history; one cutoff at each
    # hour of each of those days, so every time of day is tried.
    rule("2. The check")
    rng = np.random.default_rng(P.DESIGN_SEED + 1)
    days = np.sort(rng.choice(np.arange(30, 700), size=10, replace=False))
    sweep_cutoffs = [int(d) * 24 + h for d in days for h in range(24)]  # position d*24 + h is local hour h+1
    sweep_seeds = [100 + i for i in range(len(sweep_cutoffs))]
    sweep = check(flawed, prices, sweep_cutoffs, sweep_seeds)
    print(f"Same history, run twice: {sweep.rows:,} decisions, "
          f"{'all identical, bit for bit' if sweep.deterministic else 'NOT identical'}.")
    if not sweep.deterministic:
        sys.exit("The pipeline is not deterministic; the next check would mean nothing.")
    flagged = [r for r in sweep.results if r.change("decision")]
    input_flagged = [r for r in sweep.results if inputs_moved(r)]
    print(f"Changed only the prices after a cutoff, at {len(sweep.results)} cutoffs "
          f"(every hour of 10 random days).")
    print(f"Cutoffs where a decision BEFORE the cutoff changed: {len(flagged)} of {len(sweep.results)}.")
    print(f"Comparing the three inputs as well: one changed before the cutoff at "
          f"{len(input_flagged)} of {len(sweep.results)}.")
    missed = [r for r in input_flagged if not r.change("decision")]
    score = (base["daily_trend"] / P.TYPICAL_DAY + base["momentum"] / P.TYPICAL_DAY) / 2
    capped = (score.abs() >= 1).to_numpy()
    explained = sum(capped[r.cutoff - (prices.index[r.cutoff].hour - 19):r.cutoff + 1].all() for r in missed)
    print(f"  At {len(missed)} cutoffs an input changed but no decision did. At {explained} of them the")
    print("  position was at its maximum size all evening, so the changed input could not move it.")

    # --- 3. Trace ------------------------------------------------------------------
    rule("3. Trace")
    first_flag = flagged[0]
    c, f = first_flag.cutoff, first_flag.change("decision").first
    n = decisions_moved(first_flag)
    print(f"First flagged cutoff: {stamp(prices, c)}. Prices after it were replaced.")
    print(f"  First decision that changed: {stamp(prices, f)}, {c - f} hours before the cutoff.")
    print(f"  {n} decision{'s' if n != 1 else ''} at or before the cutoff changed.")
    print(f"  Inputs that changed before the cutoff: {', '.join(inputs_moved(first_flag))}.")
    row = pd.Timestamp(base["daily_row_used"].iloc[f])
    print(f"  At {stamp(prices, f)}, daily_trend used the daily row dated {row:%Y-%m-%d}.")
    print(f"  That row's close is the price recorded at {row + pd.Timedelta(days=1):%Y-%m-%d %H:%M} local,"
          f" after the cutoff.")
    hours_back = [r.cutoff - r.change("decision").first for r in flagged]
    local_hours = sorted({prices.index[r.cutoff].hour for r in flagged})
    print(f"Across all {len(flagged)} flagged cutoffs:")
    print(f"  the cutoff's local hour was always one of {local_hours};")
    print(f"  the first changed decision was 0 to {max(hours_back)} hours before the cutoff;")
    print(f"  the only input that ever changed early: {sorted({k for r in flagged for k in inputs_moved(r)})}.")

    ahead = P.hours_ahead(base)
    future_hours = sorted({int(h) for h, a in zip(base.index.hour, ahead) if a > 0})
    print("For every hour of the flawed run, compare the hour with the moment the daily close")
    print("it used was recorded:")
    print(f"  {int((ahead > 0).sum()):,} of {len(ahead):,} hours used a close recorded later, "
          f"up to {ahead.max():.0f} hours later;")
    print(f"  all of them at local hours {future_hours}.")
    where_flawed, text_flawed = code_line(P.known_at_flawed, "tz_localize")
    print("19:00 local is midnight UTC. The daily dates are local days, but this line reads")
    print("them as UTC days, so each close is treated as known 5 hours too early:")
    print(f"  {where_flawed}  {text_flawed}")
    print("Weir compiled the rule without complaint: the future was already inside the")
    print("daily_trend column before the rule ever saw it.")

    # --- 4. The fix ----------------------------------------------------------------
    rule("4. The fix, on the same history")
    base_fixed = fixed(prices)
    sr_fixed, ret_fixed, eq_fixed = P.backtest(base_fixed)
    where_fixed, text_fixed = code_line(P.known_at_fixed, "tz_localize")
    print(f"Fix: read the dates in local time.  {where_fixed}  {text_fixed}")
    print(f"Sharpe ratio {sr_fixed:.2f}, total return {ret_fixed:+.0%} (was {sr_flawed:.2f} and {ret_flawed:+.0%}).")
    print(f"Hours that used a daily close recorded later: {int((P.hours_ahead(base_fixed) > 0).sum())}.")
    sweep_fixed = check(fixed, prices, sweep_cutoffs, sweep_seeds)
    print(f"Same {len(sweep_fixed.results)} cutoffs: a decision before the cutoff changed at "
          f"{sum(1 for r in sweep_fixed.results if r.change('decision'))} of them; an input at "
          f"{sum(1 for r in sweep_fixed.results if inputs_moved(r))}.")

    # --- 5. Fresh data ---------------------------------------------------------------
    rule("5. Re-check on fresh data")
    # 50 new price histories (seeds) and 4 random cutoffs in each, none used above.
    holdout_seeds = list(range(1000, 1050))
    cut_rng = np.random.default_rng(2027)
    rows = []
    for s in holdout_seeds:
        p = P.make_prices(s)
        cuts = [int(x) for x in cut_rng.integers(P.HOURS // 10, P.HOURS * 9 // 10, size=4)]
        seeds = [50_000 + s * 10 + j for j in range(4)]
        reports = {k: check(fn, p, cuts, seeds) for k, fn in (("flawed", flawed), ("fixed", fixed))}
        sharpes = {k: P.backtest(fn(p))[0] for k, fn in (("flawed", flawed), ("fixed", fixed))}
        for j, cutoff in enumerate(cuts):
            row = {"seed": s, "cutoff": cutoff, "hour": p.index[cutoff].hour,
                   **{f"sr_{k}": v for k, v in sharpes.items()}}
            for k, rep in reports.items():
                row[f"moved_{k}"] = decisions_moved(rep.results[j])
                row[f"inputs_{k}"] = len(inputs_moved(rep.results[j]))
            rows.append(row)
    res = pd.DataFrame(rows)
    per_seed = res.drop_duplicates("seed")
    in_window = res["hour"].isin(LATE)
    caught = res["moved_flawed"] > 0
    inputs_caught = res["inputs_flawed"] > 0
    print(f"{len(holdout_seeds)} new price histories x 4 random cutoffs = {len(res)} checks per version.")
    print(f"Flawed version: an earlier decision changed in {caught.sum()} of {len(res)} checks.")
    print(f"  {in_window.sum()} of the {len(res)} random cutoffs fell between 19:00 and 23:59 local;")
    print(f"  caught {(caught & in_window).sum()} of those, and {(caught & ~in_window).sum()} of the rest.")
    print(f"  Histories where at least one of their 4 checks caught it: "
          f"{res.groupby('seed')['moved_flawed'].max().gt(0).sum()} of {len(holdout_seeds)}.")
    print(f"  Comparing inputs as well: caught in {inputs_caught.sum()} of {len(res)} checks "
          f"({(inputs_caught & in_window).sum()} of the {in_window.sum()} late-evening cutoffs).")
    print(f"Fixed version: an earlier decision changed in {(res['moved_fixed'] > 0).sum()} of {len(res)} checks;")
    print(f"  an input changed in {(res['inputs_fixed'] > 0).sum()} of {len(res)}.")
    print(f"Sharpe ratio across the {len(per_seed)} new histories:")
    for k in ("flawed", "fixed"):
        v = per_seed[f"sr_{k}"]
        print(f"  {k:6s}  median {v.median():5.2f}   lowest {v.min():5.2f}   highest {v.max():5.2f}")

    # --- 6. Four more ways to leak ---------------------------------------------------
    rule("6. Four more ways to leak")
    compiled = P.compile_attempts()

    def code_of(message):
        return message.split("[", 1)[1].split("]", 1)[0] if message else None

    def change_delivered(data, cutoff, rng):
        """The future of the delivered data: a new price path, and daily_trend rows redrawn."""
        out = data.copy()
        out["price"] = P.change_the_future(data["price"], cutoff, rng)
        out["daily_trend"] = R.resample_future(data["daily_trend"], cutoff, rng).to_numpy()
        return out

    delivered = P.deliver(prices)
    versions = [
        ("1. clock mismatch (above)", "an input built in pandas", flawed, prices, P.change_the_future,
         "can't be written there"),
        ("2. whole-history average", "an input built in pandas",
         lambda p: P.run_pipeline(p, P.known_at_fixed, "whole_history"), prices, P.change_the_future,
         f"refused: {code_of(compiled['whole_history'])}"),
        ("3. centred smoothing", "an input built in pandas",
         lambda p: P.run_pipeline(p, P.known_at_fixed, "centred"), prices, P.change_the_future,
         f"refused: {code_of(compiled['centred'])}"),
        ("4. leaky column, delivered", "the data itself", P.run_delivered, delivered, change_delivered,
         "can't be written there"),
        ("5. no bug (the fix)", "nowhere", fixed, prices, P.change_the_future, "compiles"),
    ]
    print(f"The same {len(sweep_cutoffs)} cutoffs, the same history, five versions of the pipeline.")
    print("'decision' and 'input': cutoffs where an earlier decision, or an earlier input, changed.")
    print("'reach': how far before the cutoff the first change was.")
    print(f"\n  {'version':28s} {'decision':>9s} {'input':>8s}   {'reach':14s} {'Sharpe':>6s}   in the Weir rule")
    zoo = []
    for name, where, run, data, change, in_rule in versions:
        rep = R.check(run, data, sweep_cutoffs, change_future=change, seeds=sweep_seeds, columns=COLUMNS)
        out = run(data)
        dec = sum(1 for r in rep.results if r.change("decision"))
        inp = sum(1 for r in rep.results if inputs_moved(r))
        if rep.failures:
            starts = {k: int(np.argmax(out[k].notna().to_numpy())) for k in COLUMNS}
            to_start = all(any(ch.first == starts[ch.column] for ch in r.changes) for r in rep.failures)
            reach_h = max(r.cutoff - r.first for r in rep.failures)
            reach = "to the start" if to_start else f"{reach_h} hours"
        else:
            reach_h, reach = None, "-"
        sharpe = P.backtest(out)[0]
        print(f"  {name:28s} {dec:>4d}/{len(rep.results):<4d} {inp:>3d}/{len(rep.results):<4d}   "
              f"{reach:14s} {sharpe:6.2f}   {in_rule}")
        zoo.append({"name": name[3:], "where": where, "decision": dec, "input": inp, "cutoffs": len(rep.results),
                    "reach": reach, "reach_hours": reach_h, "sharpe": round(float(sharpe), 2), "in_rule": in_rule})
    print("\nThe whole-history average leaks without flattering the backtest: same Sharpe as the fix.")
    print("The leaky column delivered ready-made passes every check: its future was baked in before")
    print("the data arrived, so changing the future changes nothing the check can see.")

    # --- 7. What the compiler catches -------------------------------------------------
    rule("7. What the compiler catches")
    print("Every version above compiled: the leaks were in finished columns or in the data.")
    print("Written inside the rule, a read of the future is refused. Weir's real messages:")
    for key in ("peeks", "whole_history", "centred"):
        msg = compiled[key]
        print("")
        print("\n".join(("  " + line).rstrip() for line in (msg or "(it compiled: unexpected)").splitlines()))

    # --- 8. Daylight saving -------------------------------------------------------------
    rule("8. The same bug on a real clock, with daylight saving")
    ny = P.make_prices(P.DESIGN_SEED, tz=P.NEW_YORK)
    ny_flawed, ny_fixed = flawed(ny), fixed(ny)
    print("The same random moves, stamped in New York time: UTC-5 in winter, UTC-4 in summer.")
    print(f"Sharpe ratio with the bug {P.backtest(ny_flawed)[0]:.2f}, fixed {P.backtest(ny_fixed)[0]:.2f}.")
    offset_h = np.array([ts.utcoffset().total_seconds() / 3600 for ts in ny.index])
    ny_ahead = P.hours_ahead(ny_flawed)
    seasons = {"winter": -5.0, "summer": -4.0}
    print("Hours that used a daily close recorded later:")
    dst = {}
    for season, off in seasons.items():
        m = (offset_h == off) & (ny_ahead > 0)
        hrs = sorted({int(h) for h in ny.index.hour[m]})
        print(f"  {season} (UTC{int(off)}): {int(m.sum()):,} hours, at local hours {hrs}, "
              f"up to {ny_ahead[m].max():.0f} hours ahead")
        dst[season] = {"utc_offset": int(off), "leaky_hours": int(m.sum()), "local_hours": hrs,
                       "max_ahead": int(ny_ahead[m].max())}
    dates = pd.Series(ny.index.tz_localize(None).normalize(), index=np.arange(len(ny)))
    month = ny.index.month
    pick = np.random.default_rng(P.DESIGN_SEED + 2)
    season_months = {"winter": (1, 2, 12), "summer": (6, 7, 8)}
    ny_cuts = {}
    for season, months in season_months.items():
        candidates = sorted(set(dates[np.isin(month, months)]))[1:-1]
        chosen = sorted(pick.choice(len(candidates), size=10, replace=False))
        ny_cuts[season] = [int(i) for d in chosen for i in np.flatnonzero(dates.to_numpy() == candidates[d])
                           if i < len(ny) - 1]
    print(f"Replay check, every hour of 10 random winter days and 10 random summer days:")
    for season in seasons:
        cuts = ny_cuts[season]
        seeds = [200_000 + i for i in range(len(cuts))]
        rep = check(flawed, ny, cuts, seeds)
        rep_fixed = check(fixed, ny, cuts, seeds)
        hit = [r for r in rep.results if inputs_moved(r)]
        hrs = sorted({int(ny.index[r.cutoff].hour) for r in hit})
        reach = max((r.cutoff - r.first for r in hit), default=0)
        print(f"  {season}: an earlier input changed at {len(hit)} of {len(cuts)} cutoffs, at local hours {hrs},")
        print(f"          reaching up to {reach} hours back; fixed version: {len(rep_fixed.failures)} of {len(cuts)}.")
        by_hour = [0] * 24
        for r in hit:
            by_hour[int(ny.index[r.cutoff].hour)] += 1
        totals = [0] * 24
        for cutoff in cuts:
            totals[int(ny.index[cutoff].hour)] += 1
        dst[season].update({"flagged_by_hour": by_hour, "cutoffs_by_hour": totals, "flagged": len(hit),
                            "cutoffs": len(cuts), "fixed_flagged": len(rep_fixed.failures), "reach": int(reach)})
    print("The check needed no change: the leak follows the clock, and so do the cutoffs that expose it.")

    # --- The figure and the website's data (silent: the report above is the output) ---------------
    if not args.no_figure:
        draw_figure(os.path.join(HERE, "figure.png"), prices, eq_flawed, eq_fixed, sr_flawed, sr_fixed,
                    ret_flawed, ret_fixed, sweep, sweep_fixed)

    site.update(website_data(prices, base, base_fixed, sweep, sweep_fixed, sweep_cutoffs, sweep_seeds,
                             eq_flawed, eq_fixed, sr_flawed, sr_fixed, ret_flawed, ret_fixed, res, zoo,
                             compiled, dst, ahead, first_flag))
    os.makedirs(os.path.dirname(os.path.abspath(args.site)), exist_ok=True)
    with open(args.site, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("// Written by study.py. Do not edit: run `python study.py` to regenerate.\n")
        fh.write("window.STUDY = ")
        json.dump(site, fh, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
        fh.write(";\n")


# =============================================================================
# The website's data
# =============================================================================
def website_data(prices, base, base_fixed, sweep, sweep_fixed, sweep_cutoffs, sweep_seeds, eq_flawed, eq_fixed,
                 sr_flawed, sr_fixed, ret_flawed, ret_fixed, res, zoo, compiled, dst, ahead, first_flag):
    r4 = lambda xs: [None if not np.isfinite(x) else round(float(x), 4) for x in xs]  # noqa: E731

    # The equity curves, one point a day.
    days = prices.index[1:len(eq_flawed) + 1][::24]
    equity = {"dates": [d.strftime("%Y-%m-%d") for d in days],
              "flawed": r4((eq_flawed[::24] - 1) * 100), "fixed": r4((eq_fixed[::24] - 1) * 100)}

    def by_hour(report, column=None):
        counts = [0] * 24
        for r in report.results:
            if (r.change(column) if column else not r.passed):
                counts[prices.index[r.cutoff].hour] += 1
        return counts

    sweep_hours = {"per_hour": len(sweep.results) // 24,
                   "flawed_decision": by_hour(sweep, "decision"), "flawed_input": by_hour(sweep),
                   "fixed_decision": by_hour(sweep_fixed, "decision"), "fixed_input": by_hour(sweep_fixed)}

    ahead_by_hour = [0] * 24
    for h, a in zip(base.index.hour, ahead):
        if a > 0:
            ahead_by_hour[h] += 1

    # The explorer: the day of the first flagged cutoff, one cutoff per hour, the same changed futures as
    # the check used, decisions for 30 hours from 01:00 that day.
    day0 = (first_flag.cutoff // 24) * 24
    window = list(range(day0, day0 + 30))
    explorer = {"labels": [prices.index[i].strftime("%a %d %b %H:%M") for i in window],
                "hours": [prices.index[i].strftime("%H:%M") for i in window],
                "previous_close": round(float(prices.iloc[day0 - 1]), 4),
                "price": r4(prices.to_numpy()[window]),
                "momentum": r4(base["momentum"].to_numpy()[window] * 100),
                "volatility": r4(base["volatility"].to_numpy()[window] * 100),
                "flawed": r4(base["decision"].to_numpy()[window]),
                "fixed": r4(base_fixed["decision"].to_numpy()[window]),
                "trend": r4(base["daily_trend"].to_numpy()[window] * 100),
                "trend_fixed": r4(base_fixed["daily_trend"].to_numpy()[window] * 100),
                "row_used": [pd.Timestamp(base["daily_row_used"].iloc[i]).strftime("%d %b") for i in window],
                "cutoffs": []}
    for k, cutoff in enumerate(sweep_cutoffs):
        if not day0 <= cutoff < day0 + 24:
            continue
        seed = sweep_seeds[k]
        replay_prices = P.change_the_future(prices, cutoff, np.random.default_rng(seed))
        changed = {}
        for name, run, b in (("flawed", flawed, base), ("fixed", fixed, base_fixed)):
            other = run(replay_prices)
            moved = ~R.same(b["decision"].to_numpy()[window], other["decision"].to_numpy()[window])
            trend_moved = ~R.same(b["daily_trend"].to_numpy()[window], other["daily_trend"].to_numpy()[window])
            changed[name] = {"decision": r4(other["decision"].to_numpy()[window]),
                             "moved": [bool(m) for m in moved], "trend_moved": [bool(m) for m in trend_moved],
                             "trend": r4(other["daily_trend"].to_numpy()[window] * 100)}
        explorer["cutoffs"].append({"index": cutoff - day0, "label": prices.index[cutoff].strftime("%H:%M"),
                                    "price": r4(replay_prices.to_numpy()[window]), **changed})

    per_seed = res.drop_duplicates("seed")
    in_window = res["hour"].isin(LATE)
    holdout = {"checks": int(len(res)), "late": int(in_window.sum()),
               "flawed_decision": int((res["moved_flawed"] > 0).sum()),
               "flawed_input": int((res["inputs_flawed"] > 0).sum()),
               "fixed_decision": int((res["moved_fixed"] > 0).sum()),
               "fixed_input": int((res["inputs_fixed"] > 0).sum()),
               "histories": int(len(per_seed)),
               "histories_caught": int(res.groupby("seed")["moved_flawed"].max().gt(0).sum()),
               "sharpe_flawed": r4(per_seed["sr_flawed"]), "sharpe_fixed": r4(per_seed["sr_fixed"])}

    code = {"known_at_flawed": inspect.getsource(P.known_at_flawed).rstrip(),
            "known_at_fixed": inspect.getsource(P.known_at_fixed).rstrip(),
            "position": inspect.getsource(P.position).rstrip(),
            "change_the_future": inspect.getsource(P.change_the_future).rstrip(),
            "check": inspect.getsource(R.check).split('"""')[0].rstrip() + "\n    ...",
            "where_flawed": "{}  {}".format(*code_line(P.known_at_flawed, "tz_localize")),
            "where_fixed": "{}  {}".format(*code_line(P.known_at_fixed, "tz_localize"))}
    example = os.path.join(HERE, "example.py")
    with open(example, encoding="utf-8") as f:
        source = f.read()
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        runpy.run_path(example, run_name="__main__")
    code["usage"] = source.split('"""', 2)[2].strip()
    code["usage_output"] = printed.getvalue().rstrip()

    return {"headline": {"sharpe_flawed": round(float(sr_flawed), 2), "sharpe_fixed": round(float(sr_fixed), 2),
                         "return_flawed": round(float(ret_flawed) * 100), "return_fixed": round(float(ret_fixed) * 100),
                         "hours": len(prices), "leaky_hours": int((ahead > 0).sum()), "max_ahead": int(ahead.max()),
                         "sweep": len(sweep.results),
                         "sweep_flawed_decision": sum(1 for r in sweep.results if r.change("decision")),
                         "sweep_flawed_input": sum(1 for r in sweep.results if not r.passed),
                         "sweep_fixed": len(sweep_fixed.failures)},
            "equity": equity, "sweep": sweep_hours, "ahead_by_hour": ahead_by_hour, "explorer": explorer,
            "holdout": holdout, "zoo": zoo, "compiler": compiled, "dst": dst, "code": code}


# =============================================================================
# The figure
# =============================================================================
def draw_figure(path, prices, eq_flawed, eq_fixed, sr_flawed, sr_fixed, ret_flawed, ret_fixed, sweep, sweep_fixed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BUG, FIX = "#257de0", "#f47230"  # blue: with the bug, orange: after the fix
    INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID,
                         "svg.hashsalt": "lookahead-replay"})

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(9, 8.2), gridspec_kw={"height_ratios": [1, 1]})
    fig.subplots_adjust(left=0.09, right=0.84, top=0.86, bottom=0.13, hspace=0.42)
    fig.suptitle("Can tomorrow's data change a decision the system already made today?",
                 x=0.09, y=0.975, ha="left", fontsize=13, fontweight="bold")
    fig.text(0.09, 0.925, "Two years of hourly prices from a random walk, where no real edge exists. "
             "No trading costs.", color=MUTED, fontsize=9.5)
    for ax in (top, bottom):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)

    x = prices.index[1:len(eq_flawed) + 1].tz_localize(None)
    for eq, color, label in ((eq_flawed, BUG, f"With the bug\nSharpe {sr_flawed:.2f}, {ret_flawed:+.0%}"),
                             (eq_fixed, FIX, f"After the fix\nSharpe {sr_fixed:.2f}, {ret_fixed:+.0%}")):
        top.plot(x, (eq - 1) * 100, color=color, linewidth=1.6)
        top.annotate(label, xy=(x[-1], (eq[-1] - 1) * 100), xytext=(8, 0), textcoords="offset points",
                     va="center", fontsize=9.5, color=INK, annotation_clip=False)
    top.axhline(0, color=MUTED, linewidth=0.8)
    top.set_title("1. The backtest looks convincing until the bug is fixed", loc="left",
                  fontsize=11, fontweight="bold")
    top.set_ylabel("Cumulative return (%)")

    hours = np.arange(24)

    def by_hour(report):
        counts = np.zeros(24)
        for r in report.results:
            if r.change("decision"):
                counts[prices.index[r.cutoff].hour] += 1
        return counts

    per_hour = len(sweep.results) // 24
    w = 0.38
    bottom.bar(hours - w / 2, by_hour(sweep), width=w, color=BUG, label="With the bug")
    bottom.bar(hours + w / 2, by_hour(sweep_fixed), width=w, color=FIX, label="After the fix")
    bottom.plot(hours + w / 2, np.zeros(24), linestyle="none", marker="_", markersize=7,
                markeredgewidth=2, color=FIX)  # makes the fix's zeros visible
    bottom.set_xticks(hours, [f"{h:02d}" for h in hours], fontsize=8.5)
    bottom.set_ylim(0, per_hour)
    bottom.set_yticks(range(0, per_hour + 1, 2))
    bottom.set_xlabel("Local hour of the cutoff (all prices after it replaced with a new random path)")
    bottom.set_ylabel(f"Cutoffs where an earlier\ndecision changed (of {per_hour})")
    bottom.set_title("2. Changing only the future changed past decisions, but only for late-evening cutoffs",
                     loc="left", fontsize=11, fontweight="bold")
    bottom.legend(loc="upper left", frameon=False, fontsize=9.5)
    n_bug = sum(1 for r in sweep.results if r.change("decision"))
    n_fix = sum(1 for r in sweep_fixed.results if r.change("decision"))
    bottom.annotate("19:00 local = midnight UTC.\nThe daily close was treated\nas known from here,\n"
                    "5 hours early.", xy=(18.6, per_hour * 0.55), xytext=(13.2, per_hour * 0.55),
                    fontsize=9, color=INK, va="center", ha="right",
                    arrowprops={"arrowstyle": "-", "color": MUTED, "linewidth": 0.8})
    fig.text(0.84, 0.025, f"{len(sweep.results)} cutoffs (10 days x 24 hours) on the history used to find the bug. "
             f"With the bug: {n_bug} flagged. After the fix: {n_fix}.", ha="right", fontsize=8.5, color=MUTED)
    fig.savefig(path, dpi=200, facecolor="white", metadata={"Software": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
