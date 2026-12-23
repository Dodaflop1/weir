"""Real results, live objects and reports of every feature, for ``scripts/python_api.py`` to read their attributes,
columns and keys from. Small runs, on the golden programs' data where a feature has one.

A method here ends by telling the listing what it found: ``object(x)`` for an object's attributes, ``columns(name,
table)``, ``keys(name, dict)`` and ``rows(name, dicts)``. A feature's first specimen is the plain one, so what an option
adds is listed ``with`` that option.
"""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd

import weir
import weir.futures as wf
from weir import (Calendar, Events, Orders, Price, Ratio, Time, Weights, actions, from_entry, lag, limit,
                  portfolio, research, signal, stop, stop_limit, strategy, timeframe, trail, units)

# option -> the golden program that uses it (tests/*_golden_program.py)
FEATURES = {"capacity=": "capacity", "margin=": "margin", "account_rules=": "account_rules",
            "a resting entry": "entry_orders", "a trailing stop": "trade_management",
            "percent costs": "percent_costs", "costs given over time": "cost_series", "splits=True": "splits"}
USER = dict.fromkeys   # `USER(["values"], True)`: attributes that hold the user's own names


def bars(n=260, seed=3, start="2023-11-01"):
    rng = np.random.default_rng(seed)
    close = 100.0 + np.cumsum(rng.integers(-4, 5, n)) / 4
    open = np.r_[close[:1], close[:-1]]
    return pd.DataFrame({"open": open, "high": np.maximum(open, close) + 0.5, "low": np.minimum(open, close) - 0.5,
                         "close": close, "volume": 1000.0}, index=pd.date_range(start, periods=n, freq="D", tz="UTC"))


def panel(n=260, names=("A", "B", "C"), **kw):
    df = pd.concat({k: bars(n, seed, **kw) for seed, k in enumerate(names)}).swaplevel().sort_index()
    return df.rename_axis(["time", "instrument"])


def crossing(open: Price, high: Price, low: Price, close: Price) -> Orders:
    fast = close > lag(close, 5)
    return Orders(entry=weir.where(fast, 1.0, 0.0), exit=close < lag(close, 8), stop=from_entry(-0.05))


def simple(n=5):
    @strategy(name="simple", size=units(10))
    def rules(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=weir.where(close > lag(close, n), 1.0, 0.0), exit=close < lag(close, n + 3))
    return rules


def momentum(n=5):
    @signal(name="momentum")
    def score(close: Price) -> Ratio:
        return close / lag(close, n) - 1.0
    return score


def cross_sections(df):
    """``[(time, {instrument: row})]`` of a long panel."""
    return [(t, {i[1]: row for i, row in zip(g.index, g.to_dict("records"))}) for t, g in df.groupby(level=0)]


class Specimens:
    def __init__(self, listing):
        self.list = listing

    def run(self):
        for part in (self.expressions, self.values, self.signals, self.strategies, self.portfolios,
                     self.events, self.futures, self.research, self.sweeps, self.data, self.paper, self.errors):
            part()

    # --- results ------------------------------------------------------------------------
    def result(self, res, name, note="", **data):
        """Everything a strategy's or a portfolio's result gives, under ``name``."""
        ls = self.list
        ls.object(res)
        for table in ("bars", "trades", "fills", "carried_in"):
            if hasattr(res, table):
                ls.columns(f"{name}.{table}", getattr(res, table), note)
        days = res.equity.index.normalize().nunique()
        for table in ("by_year", "by_month") if days > 1 else ():   # bars of a single day make them raise a ValueError
            ls.columns(f"{name}.{table}()", getattr(res, table)(), note, index=True)
        ls.keys(f"{name}.stats()", res.stats(), note)
        if hasattr(res, "costs"):
            ls.columns(f"{name}.costs()", res.costs(), note)
        for summary in ("capacity", "margin"):
            if getattr(res, summary, None):
                ls.keys(f"{name}.{summary}", getattr(res, summary))
        opened = getattr(res, "open_trades", None)
        if opened:
            for trade in opened.values():
                ls.keys(f"{name}.open_trades[]", trade, note)
        ls.held[f"{name}.open_trades"] = True   # by instrument
        if getattr(res, "open_trade", None):
            ls.keys(f"{name}.open_trade", res.open_trade, note)
        if data:
            ls.columns(f"{name}.excursions()", res.excursions(**data), note)
            ls.columns(f"{name}.excursion_summary()", res.excursion_summary(**data), note)

    def compared(self, res, name, benchmark):
        """What ``benchmark=`` adds."""
        ls = self.list
        ls.keys(f"{name}.stats()", res.stats(benchmark=benchmark), "with benchmark=")
        ls.columns(f"{name}.by_year()", res.by_year(benchmark=benchmark), "with benchmark=")
        ls.columns(f"{name}.by_month()", res.by_month(benchmark=benchmark), "with benchmark=")

    def step(self, step, note=""):
        """One live bar of a strategy."""
        ls = self.list
        name = ls.object(step)
        ls.keys(f"{name}.values", step.values, note)
        for part in ("intents", "expected_fills", "on_close", "unfilled"):
            ls.rows(f"{name}.{part}[]", getattr(step, part))
        for part in ("margin", "evaluation"):
            if getattr(step, part):
                ls.keys(f"{name}.{part}", getattr(step, part))

    # --- the pieces of a program ----------------------------------------------------------
    def expressions(self):
        ls = self.list
        found = {}

        @signal
        def reads(t: Time, open: Price, high: Price, low: Price, close: Price,
                  eps: Events(actual=Ratio, bar="1D", period=True, vintage="pit")) -> Ratio:
            day = timeframe("1W", bar="1D")
            fit = weir.rolling_regression(close, 5)
            found.update(expr=close, rolling=close.rolling(5), day=day, so_far=day.so_far, fit=fit, eps=eps,
                         bands=weir.ta.bb(close, 5), macd=weir.ta.macd(close), kd=weir.ta.stoch_kd(high, low, close),
                         dmi=weir.ta.dmi(high, low, close), ohlc=day.ohlc(open, high, low, close),
                         sizes=[limit(close), stop(close), stop_limit(close, close), trail(close)])
            return close / day.last(close) + eps.latest(eps.actual)
        for key in ("expr", "rolling", "day", "so_far", "fit", "eps", "bands", "macd", "kd", "dmi"):
            ls.object(found[key])
        for order_type in found["sizes"]:
            ls.object(order_type)
        for name in ("weir.Timeframe", "weir.Timeframe.so_far"):
            ls.keys(f"{name}.ohlc()", found["ohlc"])
        ls.object(reads.ir)

    def values(self):
        """What is given to a program: the attributes are the settings as they were written."""
        ls = self.list
        rules = weir.account_rules
        for obj in (Orders(1.0), weir.Costs(), weir.Capacity(), weir.Margin(0.2, 0.1, 1.0),
                    weir.Margin.per_contract(1e4, 9e3),
                    weir.Breakeven(from_entry(0.01)), units(1), from_entry(0.01), Weights(0.5),
                    weir.Returns(pd.Series([np.nan, 0.01])), Calendar("UTC"),
                    weir.by_time([("09:30", "10:00", 1.0)], 0.0, tz="UTC"),
                    rules.AccountRules(calendar="24/7", daily_loss=rules.DailyLoss(100)), rules.DailyLoss(100),
                    rules.MaxDrawdown(100), rules.before_close("5min"),
                    research.choice([1, 2]), research.integers(1, 5), research.uniform(0.0, 1.0),
                    research.loguniform(0.1, 1.0), wf.NQ, wf.Roll.before_expiry()):
            ls.object(obj)
        ls.object(Events(actual=Ratio, bar="1D"), fields=True)

    # --- signals ------------------------------------------------------------------------------
    def signals(self):
        ls = self.list
        s = momentum()
        df = panel(30)[["close"]]
        ls.object(s)
        live = s.live()
        live.warmup(bars(20)[["close"]])
        live.update(close=100.0)
        ls.object(live, log=True)   # the signal's own inputs
        many = s.live(universe=["A", "B", "C"])
        gate = many.assembler(deadline="1s", clock=lambda: 0.0)
        steps = cross_sections(df)
        closed = []
        for t, rows in steps[:3]:
            for name in ("A", "B", "C"):
                closed += gate.push(name, t, rows[name])
        gate.push("A", steps[0][0], steps[0][1]["A"])   # late
        ls.object(many, log=True)
        ls.object(gate)
        ls.object(closed[0], values=True)
        ls.object(gate.late[0], row=True)

    def events(self):
        ls = self.list
        g = importlib.import_module("events_golden_program")
        t, x, eps, fund = g.single()
        s = g.v17_events
        names = [n for n, _ in s.event_inputs]
        tables = dict(zip(names, (eps, fund)))
        live = s.live(clock=lambda: 4e9)
        first = tables[names[0]].iloc[0]
        for i in range(3):
            live.update(t=t[i], x=0.0)
        extra = {k: float(first[k]) for k in ("period", "revision") if k in first}
        live.event(names[0], known_at=float(t[0]), **{k: 1.0 for k in tables[names[0]].columns
                                                      if k not in ("known_at", "period", "revision")}, **extra)
        live.update(t=t[3], x=0.0)
        ls.object(live, log=True, event_log=True)
        fields = {"actual", "estimate"}
        ls.keys("weir.LiveSignal.event_log[]", [c for c in live.event_log[names[0]].columns if c not in fields])
        ls.object(live.late_events[0])

        for sleeves, data, name in ((None, bars(40), "Result"), (3, panel(40), "PanelResult")):
            @strategy(name="reads_events", sleeves=sleeves, restated="allow")
            def reads(t: Time, open: Price, high: Price, low: Price, close: Price,
                      eps: Events(actual=Ratio, bar="1D", period=True, vintage="restated")) -> Orders:
                return Orders(entry=weir.where(eps.actual > 0.5, 1.0, 0.0), exit=close < lag(close, 3))
            data = data.assign(t=data.index.get_level_values(0))
            known = data["t"].drop_duplicates().iloc[[3, 12]] + pd.Timedelta("1h")
            table = pd.DataFrame({"known_at": known, "actual": 1.0, "period": known})
            if sleeves:
                table["instrument"] = "A"
            res = reads.backtest(data, eps=table)
            ls.object(res, events=True)   # by event input
            ls.columns(f"weir.{name}.events[]", res.events["eps"])
            ls.keys(f"weir.{name}.stats()", res.stats(), "with restated events")

    # --- strategies --------------------------------------------------------------------------
    def strategies(self):
        ls = self.list
        df, long = bars(), panel()
        s = simple()
        ls.object(s)
        one = next(r for r in (s.backtest(df.iloc[:n]) for n in range(len(df), 200, -1)) if r.open_trade)
        self.result(one, "weir.Result", data=df.iloc[:len(one.bars)])
        self.compared(one, "weir.Result", df["close"])
        many = strategy(crossing, sleeves=3)
        res = many.backtest(long)
        assert res.open_trades, "the plain panel specimen needs an open trade"
        ls.object(many)
        self.result(res, "weir.PanelResult", data=long)
        self.compared(res, "weir.PanelResult", df["close"])
        live = s.live()
        ls.object(live, log=True)
        for row in df.iloc[:60].to_dict("records"):
            self.step(live.update(**{k: row[k] for k in ("open", "high", "low", "close")}))
        everyone = many.live(universe=["A", "B", "C"])
        for t, rows in cross_sections(long.drop(columns="volume"))[:3]:
            step = everyone.update(t, rows)
        ls.object(everyone, log=True)
        ls.object(step, **USER(("steps", "values", "intents", "expected_fills", "on_close"), True))   # by instrument
        for option, module in FEATURES.items():
            g = importlib.import_module(f"{module}_golden_program")
            self.feature(g.strategy(), g.frame(), "weir.Result", option)
            if hasattr(g, "panel_strategy"):
                self.feature(g.panel_strategy(), g.panel_frame(), "weir.PanelResult", option)

        slippage, spread = (weir.by_time([("09:30", "10:00", x)], x / 2, tz="UTC") for x in (0.02, 0.01))
        every_cost = strategy(crossing, sleeves=3, costs=weir.Costs(slippage=slippage, half_spread=spread,
                                                                    slippage_pct=slippage, half_spread_pct=spread))
        self.result(every_cost.backtest(long), "weir.PanelResult", "with costs given over time", data=long)

    def feature(self, s, df, name, option):
        """One option's result, and its live bars."""
        res = s.backtest(df)
        self.result(res, name, f"with {option}", data=df)
        times = df.index.get_level_values(0)
        for end in times.unique()[:-60:-1]:   # an open trade has keys of its own: stop where there is one
            cut = s.backtest(df[times <= end])
            for trade in cut.open_trades.values() if hasattr(cut, "open_trades") else filter(None, [cut.open_trade]):
                self.list.keys(f"{name}.open_trade" + ("s[]" if hasattr(cut, "open_trades") else ""), trade,
                               f"with {option}")
                break
            else:
                continue
            break
        if name != "weir.Result":
            return
        if res.evaluation is not None:
            self.list.object(res.evaluation)
            self.list.columns("weir.Result.evaluation.days", res.evaluation.days, index=True)
        live = s.live()
        rows = res_rows(s, df)
        for row in rows[:200]:
            self.step(live.update(**row), f"with {option}")

    # --- portfolios --------------------------------------------------------------------------
    def portfolios(self):
        ls = self.list
        long = panel()[["open", "close"]]

        @portfolio(name="equal")
        def pf(open: Price, close: Price) -> Weights:
            return Weights(weir.where(close > lag(close, 5), 0.3, 0.0))
        res = pf.backtest(long)
        ls.object(pf)
        self.result(res, "weir.PortfolioResult")
        self.compared(res, "weir.PortfolioResult", bars()["close"])
        ls.keys("weir.PortfolioResult.counts", res.counts)
        ls.columns("weir.PortfolioResult.instrument()", res.instrument("A"))
        live = pf.live(universe=["A", "B", "C"])
        for t, rows in cross_sections(long)[:20]:
            step = live.update(t, rows)
            name = ls.object(step, **USER(("values", "intents", "expected_fills", "delist_closes"), True))
            ls.keys(f"{name}.values[]", step.values["A"])
            ls.keys(f"{name}.account", step.account)
        ls.object(live, log=True)
        g = importlib.import_module("splits_golden_program")
        self.result(g.pf.backtest(g.portfolio_frame()), "weir.PortfolioResult", "with splits=True")

    # --- futures ------------------------------------------------------------------------------
    def futures(self):
        ls = self.list
        cal = Calendar.session("America/Chicago", "17:00", "16:00", start="2024-01-01", end="2029-12-31", name="CME")
        chain = wf.Futures(wf.NQ, bar="1h", calendar=cal)
        table = wf.NQ.listing("2026-09", "2027-06", calendar=cal)
        ls.columns("weir.futures.Spec.listing()", table)
        times = pd.date_range("2026-12-08 00:00", "2026-12-11 20:00", freq="1h", tz="America/Chicago")
        times = times[times.hour != 16].tz_convert("UTC")
        rng = np.random.default_rng(1)
        front = 80_000 + np.cumsum(rng.integers(-20, 21, len(times)))
        frames = []
        for k, name in enumerate(("NQZ26", "NQH27")):
            c = (front + 1100 * k) * 0.25
            frames.append(pd.DataFrame({"t": times, "contract": name, "open": np.r_[c[:1], c[:-1]], "high": c + 6.0,
                                        "low": c - 6.0, "close": c, "volume": 1000.0}))
        for f in frames:
            f["high"], f["low"] = f[["open", "high"]].max(axis=1), f[["open", "low"]].min(axis=1)
        data = wf.Chain(pd.concat(frames, ignore_index=True), table)
        ls.object(chain)
        ls.object(data)

        tick = Price(tick=0.25)
        for roll_fill in ("legs", "spread"):
            @strategy(name="rolls", futures=chain, size=weir.contracts(1), capital=100_000, roll_fill=roll_fill,
                      roll_costs=weir.Costs(commission_per_unit=1.0))
            def hold(open: tick, high: tick, low: tick, close: tick) -> Orders:
                return Orders(entry=1.0, stop=from_entry(-0.0005))
            self.chain(hold, data, table, times, frames)
        joined = pd.concat([frames[0].iloc[:60], frames[1].iloc[60:]]).set_index("t")["close"]
        ls.columns("weir.futures.check_continuous()", wf.check_continuous(joined, wf.NQ, calendar=cal))

    def chain(self, hold, data, table, times, frames):
        """A strategy on a chain that rolls while a position is held, backtested and live."""
        ls = self.list
        ls.object(hold)
        res = hold.backtest(data)
        self.result(res, "weir.Result", "with futures=")
        run = ls.object(res.futures)
        for part in ("frame", "rolls", "fills", "actions"):
            ls.columns(f"{run}.{part}", public_columns(getattr(res.futures, part)))
        live = hold.live(contracts=table)
        name = ls.of_class[type(live)]
        for i in range(len(times)):
            rows = {f["contract"].iloc[0]: f.iloc[i][["open", "high", "low", "close", "volume"]].to_dict()
                    for f in frames}
            step = live.update(times[i], bars=rows)
            if step is not None:
                self.step(step, "with futures=")
                if step.roll:
                    ls.keys(f"{name}.update().roll", step.roll)
                    ls.rows(f"{name}.update().roll[legs][]", step.roll["legs"])
                    ls.object(live)
                    ls.keys(f"{name}.roll", live.roll)
        ls.object(live)
        ls.columns(f"{name}.log", public_columns(live.log))

    # --- research --------------------------------------------------------------------------------
    def research(self):
        ls = self.list
        df = bars()
        res = simple().backtest(df)
        ls.keys("weir.research.stats()", research.stats(res.equity, res.trades["pnl"], res.capital))
        ls.keys("weir.research.random_entry_control()", research.random_entry_control(simple(), df, runs=3))
        rng = np.random.default_rng(0)
        returns = pd.DataFrame(rng.normal(0.001, 0.01, (240, 4)), index=df.index[:240])
        ls.keys("weir.research.deflated_sharpe()", research.deflated_sharpe(returns, draws=50))
        ls.keys("weir.research.effective_trials()", research.effective_trials(returns, draws=50))
        found = research.pbo(returns, blocks=4)
        ls.keys("weir.research.pbo()", found)
        ls.keys("weir.research.pbo()[degradation]", found["degradation"])
        walk = research.walk_forward(returns, train=100, test=40)
        ls.keys("weir.research.walk_forward()", walk)
        ls.columns("weir.research.walk_forward()[windows]", walk["windows"])
        ls.keys("weir.research.walk_forward()[stats]", walk["stats"])
        ls.columns("weir.research.walk_forward()[windows]", research.walk_forward(returns, train=100, test=40,
                                                                                  horizon=5)["windows"], "with horizon=")
        fine = bars(260 * 4).set_axis(pd.date_range("2023-11-01", periods=260 * 4, freq="6h", tz="UTC"))
        frail = research.fragility(strategy(crossing, costs=weir.Costs(commission_pct=0.01)), df, base=fine, workers=1,
                                   control=2)
        name = ls.object(frail)
        ls.columns(f"{name}.table", frail.table, index=True)
        ls.keys(f"{name}.best_share", frail.best_share)
        ls.keys(f"{name}.worst", frail.worst)
        for part in ("not_run", "control"):   # by the stress's name
            ls.held[f"{name}.{part}"] = True

    def sweeps(self):
        ls = self.list
        df = bars()
        sw = weir.sweep(simple, df, grid={"n": [3, 5, 8, 12]}, reference={"n": 5}, workers=1)
        name = ls.object(sw, returns=True, settings=True)
        ls.columns(f"{name}.table", sw.table.drop(columns="n"), index=True)
        ls.keys(f"{name}.best()", sw.best().drop("n"))
        ls.keys(f"{name}.deflated_sharpe()", sw.deflated_sharpe(draws=50))
        ls.keys(f"{name}.pbo()", sw.pbo(blocks=4))
        walk = sw.walk_forward(train=100, test=40)
        ls.keys(f"{name}.walk_forward()", walk)
        ls.columns(f"{name}.walk_forward()[windows]", walk["windows"])
        ls.keys(f"{name}.walk_forward()[stats]", walk["stats"])
        ls.keys(f"{name}.random_entry_control()", sw.random_entry_control(runs=3, workers=1))
        ls.keys(f"{name}.report()", sw.report(draws=50, blocks=4))
        ls.keys(f"{name}.report()", sw.report(draws=50, blocks=4, train=100, test=40), "with train= and test=")
        ls.keys(f"{name}.report()", sw.report(draws=50, blocks=4, train=100, test=40, control_runs=3, workers=1),
                "with control_runs=")
        long = panel()
        wide = long["close"].unstack()
        ic = research.ic_series(wide.shift(-5) / wide - 1.0, horizon=5)
        for attr in vars(ic):   # a function; one of the user's own can set these too (`weir explain W0977`)
            if not attr.startswith("_"):
                ls.facts.put(f"weir.research.ic_series().{attr}", "attribute")
        # a signal is scored: other columns than a strategy's
        scored = weir.sweep(momentum, long[["close"]], grid={"n": [3, 5, 8]}, score=ic, workers=1)
        for c in scored.table.columns.difference([*sw.table.columns, "n"]):
            ls.facts.put(f"{name}.table[{c}]", "column, for a signal")
        report = scored.report(draws=50, blocks=4, train=100, test=40)
        for k in report.index.difference(sw.report(draws=50, blocks=4, train=100, test=40).index):
            ls.facts.put(f"{name}.report()[{k}]", "key, for a signal")
        for k in scored.walk_forward(train=100, test=40)["stats"]:
            if f"{name}.walk_forward()[stats][{k}]" not in ls.facts:
                ls.facts.put(f"{name}.walk_forward()[stats][{k}]", "key, for a signal")

    # --- data --------------------------------------------------------------------------------------
    def data(self):
        ls = self.list
        df = bars(30)
        bad = df.assign(high=df["low"] - 1.0)
        report = weir.check_data(bad)
        name = ls.object(report)
        ls.keys(f"{name}.facts", report.facts)
        ls.keys(f"{name}.facts", weir.check_data(panel(30)).facts)
        splits = pd.DataFrame({"effective": [df.index[10]], "kind": ["split"], "value": [2.0]})
        ls.columns("weir.actions.events()", actions.events(splits))
        ls.columns("weir.actions.events()", actions.events(splits.assign(instrument="A")), "with an instrument")
        factor = pd.Series(np.r_[np.full(10, 0.5), np.ones(20)], index=df.index)
        ls.columns("weir.actions.from_factor()", actions.from_factor(factor))
        ls.columns("weir.actions.from_factor()", actions.from_factor(pd.concat({"A": factor}).swaplevel()),
                   "with an instrument")

    # --- paper trading -------------------------------------------------------------------------------
    def paper(self):
        ls = self.list
        from weir import run
        df = bars(40)[["open", "high", "low", "close"]]
        source = run.CsvBars(df)
        broker = run.PaperBroker()
        runner = run.Runner(simple(), bars=source, run_dir="one", broker=broker, bar="1D")
        step = runner.step()
        runner.until_end()
        name = ls.object(runner)
        ls.columns(f"{name}.ledger", runner.ledger)
        ls.rows(f"{name}.events[]", runner.events)
        for obj in (step, source, broker, run.replay("one", simple()), run.compare("one", df),
                    run.Bar("A", 0, {}, 0, 0)):
            ls.object(obj, values=True)

    def errors(self):
        ls = self.list
        try:
            @signal
            def cheats(close: Price) -> Ratio:
                return close / weir.lead(close, 1)
        except weir.WeirError as e:
            ls.object(e)
            ls.object(e.diagnostics[0])
            ls.object(e.diagnostics[0].loc)


def public_columns(table):
    """A table without the columns whose names start with an underscore."""
    return table[[c for c in table.columns if not c.startswith("_")]]


def res_rows(s, df):
    """One instrument's bars as ``live.update``'s keywords: the program's inputs, a ``Time`` one from the index."""
    given = df.to_dict("records")
    missing = [n for n, ty in s.inputs if n not in df.columns]
    return [{**{n: row[n] for n, _ in s.inputs if n in row}, **{n: t for n in missing}}
            for t, row in zip(df.index, given)]
