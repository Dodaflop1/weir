"""Real results, live objects and reports of every feature, for ``scripts/python_api.py`` to read their attributes,
columns and keys from. Small runs, on the golden programs' data where a feature has one.

A method here ends by telling the listing what it found: ``object(x)`` for an object's attributes, ``columns(name,
table)``, ``keys(name, dict)`` and ``rows(name, dicts)``. A feature's first specimen is the plain one, so what an option
adds is listed ``with`` that option.
"""

from __future__ import annotations

import contextlib
import importlib
import io

import numpy as np
import pandas as pd

import weir
import weir.futures as wf
from weir import (Bool, Calendar, Events, Orders, Price, Ratio, Time, Volume, Weights, actions, from_entry, lag, limit,
                  portfolio, research, signal, stop, stop_limit, strategy, timeframe, trail, units)

# option -> the golden program that uses it (tests/*_golden_program.py)
FEATURES = {"capacity=": "capacity", "margin=": "margin", "account_rules=": "account_rules",
            "a resting entry": "entry_orders", "a trailing stop": "trade_management",
            "percent costs": "percent_costs", "costs given over time": "cost_series", "splits=True": "splits",
            "dividends=\"cash\"": "dividends",
            "size_at=": "sizing", "trade: Trade": "trade_state", "pyramiding=": "scaling"}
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


def volume_rules(open: Price, high: Price, low: Price, close: Price, volume: Volume) -> Orders:
    return Orders(entry=weir.where(close > lag(close, 5), 1.0, 0.0), exit=close < lag(close, 8))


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


def cross_portfolio():
    @portfolio(name="top")
    def weights(open: Price, close: Price) -> Weights:
        return Weights(weir.where(weir.cs_top(close / lag(close, 5), 1), 1.0, 0.0))
    return weights


def cross_sections(df):
    """``[(time, {instrument: row})]`` of a long panel."""
    return [(t, {i[1]: row for i, row in zip(g.index, g.to_dict("records"))}) for t, g in df.groupby(level=0)]


class Specimens:
    def __init__(self, listing):
        self.list = listing

    def run(self):
        for part in (self.expressions, self.pine, self.values, self.signals, self.strategies, self.portfolios,
                     self.events, self.futures, self.research, self.sweeps, self.training, self.datasets, self.data,
                     self.paper, self.reconciling, self.errors):
            part()

    # --- results ------------------------------------------------------------------------
    def result(self, res, name, note="", **data):
        """Everything a strategy's or a portfolio's result gives, under ``name``."""
        ls = self.list
        ls.object(res)
        for table in ("bars", "trades", "fills", "carried_in"):
            if hasattr(res, table):
                ls.columns(f"{name}.{table}", getattr(res, table), note)
        for table in ("by_year", "by_month"):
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
            ls.rows(f"{name}.{part}[]", getattr(step, part), note)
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
            found.update(expr=close, rolling=close.rolling(5), ewm=close.ewm(span=5, adjust=False),
                         day=day, so_far=day.so_far, fit=fit, across=weir.cs_regression(close, open), eps=eps,
                         bands=weir.ta.bb(close, 5), macd=weir.ta.macd(close), kd=weir.ta.stoch_kd(high, low, close),
                         dmi=weir.ta.dmi(high, low, close), ohlc=day.ohlc(open, high, low, close),
                         sizes=[limit(close), stop(close), stop_limit(close, close), trail(close), weir.part(0.5), weir.leg(close, 0.5)])
            return close / day.last(close) + eps.latest(eps.actual)
        for key in ("expr", "rolling", "ewm", "day", "so_far", "fit", "across", "eps", "bands", "macd", "kd", "dmi"):
            ls.object(found[key])
        for order_type in found["sizes"]:
            ls.object(order_type)
        for name in ("weir.Timeframe", "weir.Timeframe.so_far"):
            ls.keys(f"{name}.ohlc()", found["ohlc"])
        ls.object(reads.ir)
        reads.ir.to_text()
        self.operators()
        importlib.import_module("ta_golden_programs")._programs()   # one program per function of `weir.ta`

    def operators(self):
        """Every operator, and every method of a series, a rolling window, a timeframe and an event input: called once,
        for what it gives back. An operator of your own is one more call here. (A series' pandas-like methods that are
        always refused, such as ``close.mean()``, give nothing back.)"""
        w = weir

        try:
            @signal
            def calls(t: Time, high: Price, low: Price, close: Price(tick=0.25), volume: Volume, _delist: Bool,
                      eps: Events(actual=Ratio, bar="1D", period=True, vintage="pit")):
                raw = w.as_float(close)
                x, up = raw / lag(raw, 1), raw > lag(raw, 1)
                day, five = timeframe("1W", bar="1D"), raw.rolling(5)
                both = day, day.so_far
                series = [
                    w.lag(x), w.diff(x), w.pct_change(raw), w.log_return(raw), w.rolling_sum(x, 5), w.rolling_mean(x, 5),
                    w.rolling_var(x, 5), w.rolling_std(x, 5), w.rolling_min(x, 5), w.rolling_max(x, 5), w.zscore(x, 5),
                    w.rolling_count(up, 5), w.highest(x, 5), w.lowest(x, 5), w.bars_since_highest(x, 5),
                    w.bars_since_lowest(x, 5), w.rolling_skew(x, 5), w.rolling_kurt(x, 5), w.rolling_median(x, 5),
                    w.rolling_quantile(x, 5, 0.5), w.rolling_rank(x, 5), w.rolling_cov(x, raw, 5), w.rolling_corr(x, raw, 5),
                    w.rolling_regression(x, 5).slope, w.rolling_meandev(x, 5), w.rolling_weighted(x, [1.0, 2.0]),
                    w.rolling_vwap(raw, volume, 5), w.ema(x, 5), w.cumsum(x), w.cumprod(x), w.cummax(x), w.cummin(x),
                    w.expanding_mean(x), w.expanding_std(x), w.vwap(raw, volume), w.bars_since(up), w.crossover(x, 1.0),
                    w.crossunder(x, 1.0), w.either(up, x > 1.0), w.both(up, x > 1.0), w.valuewhen(up, x), w.where(up, x, 0.0),
                    w.ffill(x), w.fillna(x, 0.0), w.isnan(x), w.minimum(x, 1.0), w.maximum(x, 1.0), w.clip(x, 0.0, 2.0),
                    w.log(x), w.exp(x), w.sqrt(x), w.sign(x), w.floor(x), w.ceil(x), w.retick(raw, 0.5, "up"), w.year(t),
                    w.month(t), w.day_of_month(t), w.weekday(t), w.hour(t), w.minute(t), w.minute_of_day(t), w.local_date(t),
                    w.session_open(t, "09:30"), w.session_close(t, "16:00", bar="1h"),
                    w.cs_rank(x), w.cs_mean(x), w.cs_demean(x), w.cs_zscore(x), w.cs_count(up), w.cs_sum(x), w.cs_top(x, 1),
                    w.cs_bottom(x, 1), w.cs_quantile(x, 0.5), w.cs_median(x), w.cs_std(x), w.cs_winsorize(x, 0.1),
                    w.cs_bucket(x, 5), w.cs_regression(x, raw).slope, w.cs_residual(x, raw), w.has_next(), w.is_last_bar(), w.will_delist(1),
                    x.diff(), raw.pct_change(), x.ewm(span=5, adjust=False).mean(), x.ffill(), x.fillna(0.0), x.isna(),
                    x.notna(), x.lag(), x.shift(1), x.round(), x.where(up),
                    five.corr(x), five.cov(x), five.kurt(), five.max(), five.mean(), five.median(), five.min(),
                    five.quantile(0.5), five.rank(), five.skew(), five.std(), five.sum(), five.var(),
                    *(f(raw) for clock in both for f in (clock.first, clock.last, clock.max, clock.min, clock.sum)),
                    *(clock.count(up) for clock in both), *day.so_far.ohlc(raw, high, low, raw).values(),
                    eps.count(), eps.first(eps.actual), eps.latest(eps.actual), eps.new_sum(eps.actual),
                    eps.period_ago(eps.actual, 1), w.scan(0.0, lambda last: last + x),
                    w.as_traded(w.adjusted(raw) / w.adjusted(raw) * raw)]
                for unit in (w.days, w.hours, w.minutes, w.seconds, w.milliseconds, w.microseconds):
                    unit(1)
                return {f"y{i}": v for i, v in enumerate(series)}
        except weir.WeirError:   # `has_next` and others are always an error, reported when the program ends
            pass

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
        read = {}

        def reads(open: Price, high: Price, low: Price, close: Price, trade: weir.Trade) -> Orders:
            read["trade"] = trade
            return Orders(1.0, exit=trade.bars > 5.0)
        strategy()(reads)
        ls.object(read["trade"])   # design 0036, phase 4: a strategy's own trade, inside its rules

    # --- signals ------------------------------------------------------------------------------
    def signals(self):
        ls = self.list
        s = momentum()
        df = panel(30)[["close"]]
        ls.object(s)
        s.backtest(bars(20)[["close"]]), s.explain(), s.event_rows(bars(20)[["close"]]), s.save("momentum.weir-ir")
        live = s.live()
        live.warmup(bars(20)[["close"]])
        live.update(close=100.0)
        self.saved(live)
        weir.load_state(s, live.state_bytes())
        ls.object(live, log=True)   # the signal's own inputs
        many = s.live(universe=["A", "B", "C"])
        gate = many.assembler(deadline="1s", clock=lambda: 0.0)
        steps = cross_sections(df)
        closed = []
        for t, rows in steps[:3]:
            for name in ("A", "B", "C"):
                closed += gate.push(name, t, rows[name])
        gate.push("A", steps[0][0], steps[0][1]["A"])   # late
        gate.poll(), gate.flush()
        again = s.live(universe=["A"])
        again.warmup(df), again.remove("C"), again.add("D")
        self.saved(again)
        weir.load_state(s, many.state_bytes(), universe=["A", "B", "C"], instruments=many.instruments)
        ls.object(many, log=True)
        ls.object(gate)
        ls.object(closed[0], values=True)
        ls.object(gate.late[0], row=True)

    def saved(self, live):
        """What every live object gives for a restart."""
        live.state_bytes(), live.save_state("state")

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
        df, eps, cpi = g.panel()
        s = g.v17_events_panel
        names = [n for n, _ in s.event_inputs]
        many = s.live(universe=["L0", "L1", "L2", "L3"], clock=lambda: 4e9)
        many.warmup(df, **dict(zip(names, (eps, cpi))))
        for name, log in many.event_log.items():   # one is per instrument, one for all
            for cls in ("Signal", "Strategy", "Portfolio"):
                if "instrument" in log.columns:
                    ls.keys(f"weir.{cls}.live(universe=...).event_log[]", [c for c in log.columns if c not in fields])
        many.event(names[1], known_at=float(4e15), v=1.0)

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

        @portfolio(name="weights_from_events", restated="allow")
        def pf(t: Time, open: Price, close: Price,
               eps: Events(actual=Ratio, bar="1D", period=True, vintage="restated")) -> Weights:
            return Weights(weir.where(eps.actual > 0.5, 0.3, 0.0))
        res = pf.backtest(data[["t", "open", "close"]], eps=table)
        ls.object(res, events=True)
        ls.columns("weir.PortfolioResult.events[]", res.events["eps"])
        ls.keys("weir.PortfolioResult.stats()", res.stats(), "with restated events")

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
        weir.load_state(s, live.state_bytes())
        s.live().warmup(df), self.saved(live), s.explain(), s.save("simple.weir-ir"), s.event_rows(df)
        again = strategy(crossing, sleeves=4).live(universe=["A", "B", "C"])
        again.warmup(long), self.saved(again), again.remove("C"), again.add("D"), again.assembler()
        everyone = many.live(universe=["A", "B", "C"])
        for t, rows in cross_sections(long.drop(columns="volume"))[:3]:
            step = everyone.update(t, rows)
        weir.load_state(many, everyone.state_bytes(), universe=["A", "B", "C"], instruments=everyone.instruments)
        ls.object(everyone, log=True)
        ls.object(step, **USER(("steps", "values", "intents", "expected_fills", "on_close"), True))   # by instrument
        def features(options):
            for option in options:
                g = importlib.import_module(f"{FEATURES[option]}_golden_program")
                self.feature(g.strategy(), g.frame(), "weir.Result", option)
                if hasattr(g, "panel_strategy"):
                    self.feature(g.panel_strategy(), g.panel_frame(), "weir.PanelResult", option)
        features([x for x in FEATURES if x != "pyramiding="])

        slippage, spread = (weir.by_time([("09:30", "10:00", x)], x / 2, tz="UTC") for x in (0.02, 0.01))
        every_cost = strategy(crossing, sleeves=3, costs=weir.Costs(slippage=slippage, half_spread=spread,
                                                                    slippage_pct=slippage, half_spread_pct=spread))
        self.result(every_cost.backtest(long), "weir.PanelResult", "with costs given over time", data=long)

        self.every_order()
        features(["pyramiding="])   # last: it gives keys that older options give too

    def orders_of(self, step, name, note):
        for part in ("intents", "expected_fills", "on_close", "unfilled"):
            self.list.rows(f"{name}.{part}[]", getattr(step, part), note)

    def every_order(self):
        """Every kind of order and fill (``orders.intents``, ``fills``, ``on_close`` and ``unfilled``), with each
        option that adds keys to them: random signals, against each kind of entry, margin and account rules."""
        rules = weir.account_rules
        entries = {"market": lambda c: "market", "limit": lambda c: limit(c - 0.5), "stop": lambda c: stop(c + 0.5),
                   "stop_limit": lambda c: stop_limit(c + 0.5, c + 3.0)}
        percent = {"costs": weir.Costs(slippage_pct=0.01)}
        options = {"": {}, "with capacity=": {"capacity": weir.Capacity(0.2, impact=0.01)}, "with percent costs": percent}
        broker = {"plain": {"size": units(10)},
                  "margin": {"size": weir.percent_of_equity(1500), "margin": weir.Margin(0.05, 0.045, 1.0)},
                  "rules": {"size": units(10), "bar": "1h", "borrow_pct": 20_000.0,   # a cost that breaks a rule at a close
                            "account_rules": rules.AccountRules("24/7", daily_loss=rules.DailyLoss(150), flat_by="21:00")}}
        n, rng = 400, np.random.default_rng(5)
        close = np.maximum(400 + np.cumsum(rng.integers(-16, 17, n)) / 4, 50)
        open = np.r_[close[:1], close[:-1]] + rng.integers(-4, 5, n) / 4
        df = pd.DataFrame({
            "open": open, "high": np.maximum(open, close) + rng.integers(0, 12, n) / 4,
            "low": np.minimum(open, close) - rng.integers(0, 12, n) / 4, "close": close,
            "volume": rng.integers(0, 60, n) * 1.0, "leave": (rng.random(n) < 0.08) * 1.0,
            "sig": np.where(rng.random(n) < 0.25, rng.choice([-1.0, 1.0], n), 0.0),
            "on_close": (rng.random(n) < 0.08) * 1.0}, index=pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC"))
        for case, given in broker.items():
            data = df.assign(volume=df["volume"] * 100) if case == "margin" else df
            for note, option in options.items():
                if case == "rules" and "capacity" in option:   # W0405: not together
                    continue
                for kind, entry in entries.items():
                    @strategy(capital=10_000.0, **given, **option)
                    def rules_of(open: Price, high: Price, low: Price, close: Price, volume: Volume, sig: Ratio,
                                 leave: Bool, on_close: Bool) -> Orders:
                        return Orders(entry=sig if kind in ("market", "limit") else weir.maximum(sig, 0.0),
                                      entry_type=entry(close), expire=None if kind == "market" else 5, exit=leave,
                                      exit_on_close=lag(on_close, 1), target=from_entry(0.02),
                                      stop=from_entry(-0.5 if case == "margin" else -0.02),
                                      when_in_position="reverse" if kind == "market" else "ignore")
                    live = rules_of.live()
                    for row in res_rows(rules_of, data):
                        self.orders_of(live.update(**row), "weir.Strategy.live().update()", note)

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
        weir.load_state(pf, live.state_bytes(), universe=["A", "B", "C"], instruments=live.instruments)
        again = pf.live(universe=["A", "B", "C"])
        again.warmup(long), self.saved(again), again.remove("C"), again.add("D"), again.assembler()
        pf.explain(), pf.save("equal.weir-ir"), pf.event_rows(long)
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
        by_contract = {f["contract"].iloc[0]: f.drop(columns="contract") for f in frames}
        for k, f in by_contract.items():
            f.to_csv(f"{k}.csv", index=False)
        wf.Chain.from_frames(by_contract, table), wf.Chain.from_csv([f"{k}.csv" for k in by_contract], table)
        wf.Roll.volume(), wf.Roll.open_interest()

        tick = Price(tick=0.25)
        for roll_fill in ("legs", "spread"):
            @strategy(name="rolls", futures=chain, size=weir.contracts(1), capital=100_000, roll_fill=roll_fill,
                      roll_costs=weir.Costs(commission_per_unit=1.0))
            def hold(open: tick, high: tick, low: tick, close: tick) -> Orders:
                return Orders(entry=1.0, stop=from_entry(-0.0005))
            self.chain(hold, data, table, times, frames)
        self.every_futures_order(chain, table)
        self.futures_events(chain, table, times, frames)
        joined = pd.concat([frames[0].iloc[:60], frames[1].iloc[60:]]).set_index("t")["close"]
        ls.columns("weir.futures.check_continuous()", wf.check_continuous(joined, wf.NQ, calendar=cal))

    def futures_events(self, chain, table, times, frames):
        """A futures program with an event input of its own."""
        tick = Price(tick=0.25)

        @strategy(name="reads_news", futures=chain, size=weir.contracts(1), capital=100_000)
        def reads(t: Time, open: tick, high: tick, low: tick, close: tick, news: Events(v=Ratio, bar="1h")) -> Orders:
            return Orders(entry=weir.where(news.v > 0.0, 1.0, 0.0))
        live = reads.live(contracts=table)
        for i in range(3):
            if i == 1:
                live.event("news", known_at=times[0] + pd.Timedelta("90min"), v=1.0)
            live.update(times[i], bars={f["contract"].iloc[0]: f.iloc[i][["open", "high", "low", "close", "volume"]].to_dict()
                                        for f in frames})
        name = self.list.object(live, event_log=True)
        self.list.keys(f"{name}.event_log[]", [c for c in live.event_log["news"].columns if c != "v"])
        assert len(live.event_log["news"]) == 1

    def every_futures_order(self, chain, table):
        """The same on a chain: each entry, a reversal in place of a roll, each exit, account rules, a liquidation, an
        expiry."""
        rules = weir.account_rules
        tick = Price(tick=0.25)
        times = pd.date_range("2026-12-07 00:00", "2026-12-18 20:00", freq="1h", tz="America/Chicago")
        times = times[(times.hour != 16) & (times.dayofweek < 5)].tz_convert("UTC")
        last = table.loc[table["contract"] == "NQZ26"]
        entries = {"market": lambda c: "market", "limit": lambda c: limit(c), "stop": lambda c: stop(c + 2.0),
                   "stop_limit": lambda c: stop_limit(c + 2.0, c + 30.0)}
        evaluation = {"bar": "1h", "account_rules": rules.AccountRules(chain.calendar, daily_loss=rules.DailyLoss(1500),
                                                                       flat_by="14:00")}
        thin = {"capital": 21_000, "margin": weir.Margin(0.05, 0.049, 1.0)}   # one contract, and little to spare
        for contracts, given, kind, seed in [(table, {}, k, 1) for k in entries] + [
                (table, {}, "market", s) for s in range(2, 12)] + [(table, evaluation, "market", 2), (table, {}, "limit", 2), (table, {}, "limit", 4), (table, {}, "stop", 4), *((table, thin, "stop", s) for s in (4, 6, 8)),
                (last, {}, "market", 1)]:
            rng = np.random.default_rng(seed)
            close = (80_000 + np.cumsum(rng.integers(-60, 61, len(times)))) * 0.25
            open = np.r_[close[:1], close[:-1]]

            @strategy(name="rolls", futures=chain, size=weir.contracts(1),
                      costs=weir.Costs(commission_per_unit=1.0), **{"capital": 100_000, **given})
            def rules_of(t: Time, open: tick, high: tick, low: tick, close: tick) -> Orders:
                x = weir.adjusted(close)
                up, down = x > lag(x, 3), x < lag(x, 3)
                return Orders(entry=weir.where(up, 1.0, weir.where(down, -1.0, 0.0)) if kind in ("market", "limit")
                              else weir.where(up, 1.0, 0.0), entry_type=entries[kind](close), stop=from_entry(-0.02 if given else -0.004),
                              target=from_entry(0.004), exit=x > lag(x, 7) if seed % 2 else None,
                              exit_on_close=lag(x < lag(x, 7), 1) if seed % 3 == 0 else None,
                              when_in_position="reverse" if kind == "market" else "ignore")
            live = rules_of.live(contracts=contracts)
            for i, t in enumerate(times):
                bars = {name: {"open": open[i] + up, "high": max(open[i], close[i]) + 5.0 + up,
                               "low": min(open[i], close[i]) - 5.0 + up, "close": close[i] + up, "volume": 1000.0}
                        for name, up in (("NQZ26", 0.0), ("NQH27", 275.0)) if name in set(contracts["contract"])
                        and not (name == "NQZ26" and t >= pd.Timestamp("2026-12-18 14:30", tz="UTC"))}
                step = live.update(t, bars=bars) if bars else None
                if step is not None:
                    self.orders_of(step, "weir.Strategy.live(contracts=...).update()", "with futures=")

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
                    ls.rows(f"{name}.update().roll[legs][]", step.roll["legs"], "with futures=")
                    ls.keys(f"{name}.update().roll[orders]", step.roll["orders"])
                    for case, orders in step.roll["orders"].items():
                        ls.rows(f"{name}.update().roll[orders][{case}][]", orders, "with futures=")
                    ls.object(live)
                    ls.keys(f"{name}.roll", live.roll)
        ls.object(live)
        weir.load_state(hold, live.state_bytes(), contracts=table)
        self.saved(live), hold.live(contracts=table).warmup(data), hold.with_futures(hold.futures)
        ls.columns(f"{name}.log", public_columns(live.log))

    # --- research --------------------------------------------------------------------------------
    def research(self):
        ls = self.list
        df = bars()
        res = simple().backtest(df)
        ls.keys("weir.research.stats()", research.stats(res.equity, res.trades["pnl"], res.capital))
        ls.keys("weir.research.random_entry_control()", research.random_entry_control(simple(), df, runs=3))
        rng = np.random.default_rng(0)
        prices = df["close"].to_numpy()
        days = pd.MultiIndex.from_product([pd.date_range("2024-01-01", periods=6), list("AB")])
        px = pd.DataFrame({"open": np.arange(1.0, 13.0), "close": np.arange(2.0, 14.0)}, index=days)
        report = weir.factor.quantile_report(pd.Series([1.0, 2.0] * 6, index=days), px, signal=px["close"])
        ls.object(report)
        for name in ("returns", "counts", "missed", "delisted", "turnover"):
            ls.columns(f"weir.factor.QuantileReport.{name}", getattr(report, name).rename(columns=str))
        ls.columns("weir.factor.QuantileReport.summary()", report.summary())
        ls.columns("weir.factor.QuantileReport.cumulative()", report.cumulative().rename(columns=str))
        research.information_coefficient(prices, research.forward_returns(prices, 5))
        research.random_settings({"a": research.choice([1, 2]), "b": research.integers(1, 5),
                                  "c": research.uniform(0.0, 1.0), "d": research.loguniform(0.1, 1.0)}, 3)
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
        frail.program("costs_x2"), frail.result("costs_x2"), frail.curve("costs_x2")
        for part in ("not_run", "control"):   # by the stress's name
            ls.held[f"{name}.{part}"] = True

    def training(self):
        """A training set, its export and its splits (design 0030)."""
        from weir.labels import fwd_return, triple_barrier
        from weir.ml import PurgedKFold, PurgedWalkForward, cross_validate, walk_forward_predict
        ls = self.list

        @weir.training_set(name="training")
        def f(open: Price, high: Price, low: Price, close: Price):
            barriers = triple_barrier(open, high, low, upper=0.02, lower=0.02, max_bars=10)
            ls.object(barriers)
            return weir.TrainingSet(features={"m": close / lag(close, 5) - 1.0},
                                    labels={"y": fwd_return(open, 5, skip=1), "tb": barriers.label})
        ls.held[f"{ls.object(f)}.horizons"] = True   # by the label's name
        ts = f.frame(panel(), bar="1D")
        name = ls.object(ts)
        for part in ("X", "y", "t1", "X_all", "horizons"):   # the user's features and labels
            ls.held[f"{name}.{part}"] = True
        for part in ("censored",):
            ls.columns(f"{name}.{part}", getattr(ts, part))
        ls.keys(f"{name}.dropped", ts.dropped)
        ts.to_numpy()   # `to_arrow()` needs pyarrow, which the listing's workflow doesn't install
        for cv in (PurgedKFold(3, embargo="5D"), PurgedWalkForward("90D", "60D")):
            ls.object(cv), ls.object(cv.bind(ts))
        res = cross_validate(ts, lambda X, y: y.mean(), lambda m, X: np.full(len(X), m), cv=PurgedKFold(3), label="y",
                             metric="mse")
        ls.columns(f"{ls.object(res)}.scores", res.scores)
        ls.columns(f"{ls.object(res.predictions)}.table", res.predictions.table)
        pred = walk_forward_predict(ts, lambda X, y: y.mean(), lambda m, X: np.full(len(X), m),
                                    cv=PurgedWalkForward("90D", "60D"), label="y")
        name = ls.object(pred)
        ls.columns(f"{name}.table", pred.table)
        ls.columns(f"{name}.windows", pred.windows)

    def sweeps(self):
        ls = self.list
        df = bars()
        sw = weir.sweep(simple, df, grid={"n": [3, 5, 8, 12]}, reference={"n": 5}, workers=1)
        name = ls.object(sw, returns=True, settings=True)
        ls.columns(f"{name}.table", sw.table.drop(columns="n"), index=True)
        ls.keys(f"{name}.best()", sw.best().drop("n"))
        sw.curve(0), sw.program(0), sw.result(0), sw.trade_counts(), sw.percentile(0)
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

    def datasets(self):
        ls = self.list
        bars().to_csv("tracked.csv")
        ds = weir.dataset("tracked.csv", track=True, freq="D", periods=365, who="ab")
        ls.object(ds)
        ds.frame(), ds.between("2023-12-01", "2024-03-01")
        simple().backtest(ds)
        sw = weir.sweep(simple, ds, grid={"n": [3, 8]}, workers=1)
        plain = weir.sweep(simple, bars(seed=4), grid={"n": [3, 8]}, workers=1).report(draws=50, blocks=4)
        report = sw.report(draws=50, blocks=4)
        for k in report.index.difference(plain.index):
            ls.facts.put(f"weir.SweepResult.report()[{k}]", "key, on a tracked dataset")
        name = ls.object(ds.ledger)
        ls.columns(f"{name}.entries()", ds.ledger.entries(), index=True)
        ls.columns(f"{name}.trials()", ds.ledger.trials())
        ls.keys(f"{name}.stats()", ds.ledger.stats())
        ds.ledger.acknowledge(reason="a look")
        with contextlib.redirect_stdout(io.StringIO()):   # a declaration prints the dataset
            for file, programs in (("one.csv", simple()), ("three.csv", [simple(3), simple(5), simple(8)])):
                df = bars()
                df.to_csv(file)
                ds = weir.dataset(file, track=True, holdout=df.index[200], who="ab")
                found = ds.unlock(programs, reason="chosen", who="ab")
                name = ls.object(found)
                ls.keys(f"{name}.record", found.record)
                ls.keys(f"{name}.stats", found.stats[0] if isinstance(found.stats, list) else found.stats)
                ds.holdout_frame(), ds.declare_next_holdout(who="ab")

    # --- data --------------------------------------------------------------------------------------
    def data(self):
        ls = self.list
        df = bars(30)
        bad = df.assign(high=df["low"] - 1.0)
        report = weir.check_data(bad)
        name = ls.object(report)
        report.rows(report.codes[0]), weir.explain_error("W0101"), weir.round_to_tick(df, {"close": 0.01})
        from weir.lint import lint_paths, lint_source
        ls.object(lint_source("s = x.shift(-1)")[0]), lint_paths([])
        weir.Costs().describe(), weir.Returns(pd.Series([np.nan, 0.01])).values()
        ls.keys(f"{name}.facts", report.facts)
        ls.keys(f"{name}.facts", weir.check_data(panel(30)).facts)
        gap = df.set_axis(df.index.where(np.arange(len(df)) != 4))
        ls.keys(f"{name}.facts", weir.check_data(gap).facts, "when a row has no timestamp")
        holes = weir.check_data(df.drop(df.index[4]), bar="1D", calendar="24/7")
        ls.keys(f"{name}.facts", holes.facts, "with bar=")
        ls.columns(f"{name}.gaps", holes.gaps)
        both = panel(30)
        ls.columns(f"{name}.gaps", weir.check_data(both.drop(both.index[9]), bar="1D", calendar="24/7").gaps,
                   "on a panel")
        splits = pd.DataFrame({"effective": [df.index[10]], "kind": ["split"], "value": [2.0]})
        ls.columns("weir.actions.events()", actions.events(splits))
        ls.columns("weir.actions.events()", actions.events(splits.assign(instrument="A")), "with an instrument")
        actions.unadjust(df, splits, df.index[-1]), actions.split_column(df, splits)
        actions.cash_column(df, splits)
        funding = pd.DataFrame({"known_at": [df.index[5]], "rate": [0.0001]})
        weir.margin.funding_per_bar(funding, df, bar="1D")
        dates = df.set_axis(pd.bdate_range("2023-10-02", periods=len(df)))
        weir.calendars.restamp_daily(dates, Calendar.session("America/New_York", "09:30", "16:00"))
        factor = pd.Series(np.r_[np.full(10, 0.5), np.ones(20)], index=df.index)
        ls.columns("weir.actions.from_factor()", actions.from_factor(factor))
        ls.columns("weir.actions.from_factor()", actions.from_factor(pd.concat({"A": factor}).swaplevel()),
                   "with an instrument")

        ls.object(weir.chunks([df]))
        for prog, frame in ((momentum(), df), (simple(), df), (cross_portfolio(), panel(60))):
            res = prog.backtest(weir.chunks([frame.iloc[:9], frame.iloc[9:]]), keep=True)
            name = ls.object(res)
            if prog.name != "momentum":
                res.period_equity()
                if hasattr(res, "fills"):
                    ls.columns(f"{name}.fills", res.fills)
                else:
                    ls.columns(f"{name}.trades", res.trades)
                ls.keys(f"{name}.stats()", res.stats())
        ls.keys(f"{name}.counts", res.counts)
        ls.keys(f"{name}.open_trades[]", next(iter(res.open_trades.values())))
        for held in ("open_trades", "outputs"):  # by instrument; the program's own outputs
            ls.held[f"{name}.{held}"] = True

    # --- the Pine importer ---------------------------------------------------------------------------
    def pine(self):
        ls = self.list
        from weir import pine
        t = pine.translate('//@version=6\nstrategy("T")\nif close > ta.sma(close, 5)\n    strategy.entry("L", strategy.long)')
        ls.object(t, line_map=True)
        ls.object(t.coverage)
        ls.object(pine.translate("").diagnostics[0])
        df = bars(40)
        trades = pd.DataFrame([[1, "Entry Long", "2023-11-02", "L", 100.0]],
                              columns=["Trade #", "Type", "Date/Time", "Signal", "Price"])
        ls.object(pine.validate(t, bars=df, trades=trades, tick=0.25, tz="UTC"))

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
        for event in runner.events:
            ls.keys(f"{name}.events[]", event)
        for obj in (step, source, broker, run.replay("one", simple()), run.compare("one", df),
                    run.Bar("A", 0, {}, 0, 0)):
            ls.object(obj, values=True)
        df.to_csv("feed.csv", index_label="time")
        feed = run.FollowBars("feed.csv", tz="UTC")
        ls.object(feed, values=True)
        # what a run has once it is warmed up, on a calendar, on a feed and continued
        settings = {"run_dir": "two", "bar": "1D", "calendar": "24/7"}
        run.Runner(simple(), bars=feed, warmup=bars(40, start="2023-09-01"), **settings).until_end().close()
        runner = run.Runner(simple(), bars=run.FollowBars("feed.csv", tz="UTC"), **settings)
        ls.object(runner)
        for event in runner.events:
            ls.keys(f"{name}.events[]", event)
        runner.close()
        # limits, and a run at the simulated exchange
        limits = run.Limits(max_order=5, dead_man="3D")
        ls.object(limits)
        res = simple().backtest(df)
        ls.object(limits.check(res, df)[0])
        sim = run.SimExchange(df.assign(instrument="A"), bar="1D", faults=run.Faults(partial=0.5))
        run.Runner(simple(), bars=sim, broker=sim, run_dir="three", bar="1D").until_end()
        ls.object(sim, planted=True)
        for obj in (sim.faults, sim.capabilities, sim.received[0], sim.executed[0], sim.account(), sim.instrument("A"),
                    run.OrderUpdate("w.0", "cancel", "A", 0), run.Charge("fee", 0, "1"), run.Notice("reconnected", 0),
                    run.OrderState(sim.received[0], "1"), run.Secret("k" * 20)):
            ls.object(obj, values=True)
        run.halt("one")
        from weir.run import testing

        def rig():
            venue = run.SimExchange(df.assign(instrument="A"), bar="1D")
            return testing.Rig(broker=venue, received=lambda: venue.received, executed=lambda: venue.executed,
                               patience=864_000, bar="1D")
        ls.object(rig(), values=True)
        testing.conformance(rig)

    # --- reconciling fills ---------------------------------------------------------------------------
    def reconciling(self):
        ls = self.list
        from weir import reconcile as module
        df = bars(60)[["open", "high", "low", "close"]]
        broker = module.SimBroker(0.02, unexpected=0.2, partial=0.2)
        fills = broker.fills(simple(), df)
        fills.write("records/fills.csv")
        rec = module.reconcile(simple(), df, module.read_fills("records/fills.csv"))
        for obj in (broker, fills, rec):
            ls.object(obj)
        ls.columns("weir.reconcile.Fills.frame", fills.frame)
        name = "weir.reconcile.Reconciliation"
        for table in ("orders", "unexpected", "sync", "positions", "divergence"):
            ls.columns(f"{name}.{table}", getattr(rec, table))
        ls.columns(f"{name}.summary()", rec.summary())
        ls.keys(f"{name}.outcomes", rec.outcomes.to_dict())
        ls.object(rec.gap)
        ls.columns("weir.reconcile.Reconciliation.commissions", rec.commissions)
        ls.columns("weir.reconcile.Reconciliation.financing", rec.financing)
        prop = rec.costs(min_sessions=2, min_fills=2)
        ls.object(prop)
        ls.columns("weir.reconcile.ProposedCosts.table", prop.table)
        ls.columns("weir.reconcile.ProposedCosts.estimates", prop.estimates)
        capped = strategy(size=units(10), capacity=weir.Capacity(0.1))(volume_rules)
        volumes = bars(60)
        ls.columns("weir.reconcile.Reconciliation.capacity",
                   module.reconcile(capped, volumes, broker.fills(capped, volumes)).capacity)
        ls.columns("weir.reconcile.Gap.bars", rec.gap.bars)
        ls.columns("weir.reconcile.Gap.instruments", rec.gap.instruments)
        ls.keys("weir.reconcile.Gap.total", rec.gap.total.to_dict())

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
