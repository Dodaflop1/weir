"""The connector contract, the secrets, the start checks and the conformance kit (``weir.run``; design 0034, phase 3).

* **Secrets**: a canary given as a key is in no file, log, exception or ``repr``, through a run whose connector fails and
  says it out loud; where a file may be, and who may read it.
* **The start checks** (§3.6): what a venue can't express is refused before a file is written.
* **The kit**: ``SimExchange`` and ``PaperBroker`` pass it, and connectors with one fault each don't.
* **No network**: ``weir.run`` imports no client and opens no socket.
"""

import base64
import contextlib
import copy
import io
import logging
import os
import pickle
import socket
import subprocess
import sys
import traceback
import unittest
import warnings
from unittest import mock

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_paper_run import PYTHON, quiet  # noqa: E402
from test_sim_exchange import AtTheExchange, guarded, told, told_bars  # noqa: E402
from venue_cases import BAR, events_of, panel_bars, venue_portfolio  # noqa: E402
import weir  # noqa: E402
from weir import (Orders, Price, Weights, from_entry, limit, portfolio, strategy,  # noqa: E402
                  units)
from weir.run import (BarSource, Broker, BrokerError, Capabilities, CsvBars, InstrumentInfo, PaperBroker,  # noqa: E402
                      Refused, Runner, Secret, SimExchange)
from weir.account_rules import AccountRules, DailyLoss, MaxDrawdown  # noqa: E402
from weir.run import checks, config, secrets as secrets_module  # noqa: E402
from weir.run.testing import Rig, conformance  # noqa: E402

CANARY = "canary/7f3a+91=x"


class Leaky(SimExchange):
    """A connector that logs its key, and fails with it in the error, at the call ``at``."""
    secrets = ("token",)
    at = kind = None

    def connect(self, secrets, endpoint):
        self.key = secrets["token"]
        super().connect(secrets, endpoint)

    def _call(self, name, reach=True):
        logging.getLogger("http.client").debug("header: Authorization: Bearer %s", self.key.reveal()
                                               if hasattr(self, "key") else "")
        if name == self.at and hasattr(self, "key"):
            if self.kind is not ConnectionError:
                self.at = None
            raise (self.kind or RuntimeError)(f"401 for key {self.key.reveal()}")
        super()._call(name, reach)


class Secrets(AtTheExchange):
    def everything(self, fn):
        """Run ``fn`` and give all it leaves behind: logs, output, warnings, tracebacks."""
        out, log = io.StringIO(), io.StringIO()
        handler = logging.StreamHandler(log)
        root, level = logging.getLogger(), logging.getLogger().level
        root.addHandler(handler)
        root.setLevel(logging.DEBUG)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out), warnings.catch_warnings():
                warnings.simplefilter("always")
                try:
                    fn()
                except Exception:
                    traceback.print_exc()  # with the errors it came from
                    logging.exception("the run failed")
        finally:
            root.removeHandler(handler)
            root.setLevel(level)
        return out.getvalue() + log.getvalue()

    def test_a_canary(self):
        for at, kind in (("submit", None), ("submit", ConnectionError), ("poll", None), ("connect", None),
                         ("instrument", ValueError), ("account", None), ("open_orders", ConnectionError)):
            with self.subTest(at=at, kind=kind), mock.patch.dict(os.environ, {"WEIR_SIM_TOKEN": CANARY}):
                sim, d = Leaky(told_bars(20, {1: 1}, sl=90.0), bar=BAR), self.dir()
                sim.at, sim.kind = at, kind
                said = self.everything(lambda: Runner(
                    guarded, bars=sim, broker=sim, run_dir=d, bar=BAR, dedicated=at != "open_orders", limits=weir.run.Limits(max_loss=0.9)).until_end())
                self.assertIn("header: Authorization: Bearer ***", said)
                if kind is ConnectionError:
                    self.assertIn("401 for key ***", events_of(d, "notice")[0]["detail"])
                elif at in ("submit", "account"):
                    self.assertIn("***", said.replace("Bearer ***", ""))
                self.assertNotIn(CANARY, said + repr(sim.key) + str(sim.key) + f"{sim.key}" + repr(vars(sim)))
                for folder, _, files in os.walk(d):
                    for name in files:
                        with open(os.path.join(folder, name), "rb") as f:
                            self.assertNotIn(CANARY.encode(), f.read(), name)

    def test_a_failing_connector_can_be_gone_on_from(self):
        with mock.patch.dict(os.environ, {"WEIR_SIM_TOKEN": CANARY}):
            sim, d = Leaky(told_bars(20, {1: 1}, sl=90.0), bar=BAR), self.dir()
            sim.at = "submit"
            with self.assertRaisesRegex(BrokerError, r"failed in submit: RuntimeError: 401 for key \*\*\*") as e:
                self.go(guarded, sim, d)
            self.assertEqual(e.exception.code, 3)
            self.assertIsNone(e.exception.__context__)
            self.go(guarded, sim, d)
            self.assertEqual([o.reason for o in sim.received], ["entry", "stop"])

    def test_the_object(self):
        s = Secret(CANARY)
        self.assertEqual((s.reveal(), str(s), repr([s]), f"{s:>5}"), (CANARY, "***", "[***]", "***"))
        for take in (pickle.dumps, copy.copy, copy.deepcopy):
            with self.assertRaisesRegex(TypeError, "can't be pickled or copied"):
                take(s)
        self.assertFalse(hasattr(s, "__dict__"))
        for bad in ("", None, 5):
            with self.assertRaises(ValueError):
                Secret(bad)
        self.assertEqual(secrets_module.redact(f"x{CANARY}y canary%2F7f3a%2B91%3Dx"), "x***y ***")

    def test_a_key_with_quotes(self):
        """However an error writes it: ``repr`` inside a longer text, and the message of a ``KeyError``, which is a
        ``repr`` too."""
        for key in ("pa'ss\\word\"x9", "a'b'c12345", "back\\slash\\99", 'dq"dq"12345', "tab\tand\nline"):
            Secret(key)
            for before in ("no ", "it's ", 'say "x" ', "both ' and \" "):
                m = before + key
                for said in (str(KeyError(m)), repr(m), repr(KeyError(m)), repr(str(KeyError(m))), repr({"a": key}),
                             str(KeyError(repr(key))), repr([m])):
                    got = secrets_module.redact(said)
                    self.assertIn("***", got)
                    self.assertNotIn(key[-3:], got)

    def file(self, text, mode=0o600, folder=None):
        path = os.path.join(folder or self.tmp, "secrets.toml")
        with open(path, "w") as f:
            f.write(text)
        os.chmod(path, mode)
        return path

    def test_the_lookup(self):
        path = self.file('[sim]\ntoken = "from the file"\nother = "o1"\n')
        with mock.patch.dict(os.environ, {"WEIR_SIM_TOKEN": "from the environment"}):
            got = secrets_module.find("sim", ("token", "other"), path)
            self.assertEqual({k: v.reveal() for k, v in got.items()}, {"token": "from the environment", "other": "o1"})
        self.assertEqual(secrets_module.find("sim", ("token",), path)["token"].reveal(), "from the file")
        self.assertEqual(secrets_module.variable("my-venue", "key.id"), "WEIR_MY_VENUE_KEY_ID")
        self.assertEqual(secrets_module.find("sim", (), "nowhere"), {})
        with self.assertRaisesRegex(Refused, "`sim` needs `a`, `b`: set WEIR_SIM_A, WEIR_SIM_B"):
            secrets_module.find("sim", ("a", "b"), path)
        with self.assertRaisesRegex(Refused, "there is no secrets file"):
            secrets_module.find("sim", ("a",), path + "x")

    def test_where_the_file_may_be(self):
        text = f'[sim]\ntoken = "{CANARY}"\n'
        if os.name != "nt":
            for mode in (0o644, 0o640, 0o604):
                with self.assertRaisesRegex(Refused, f"can be read by others .mode {mode:04o}"):
                    secrets_module.find("sim", ("token",), self.file(text, mode))
        tree = os.path.join(self.tmp, "repo", "deep")
        os.makedirs(tree)
        os.makedirs(os.path.join(self.tmp, "repo", ".git"))
        inside = self.file(text, folder=tree)
        with self.assertRaisesRegex(Refused, "inside the git work tree"):
            secrets_module.find("sim", ("token",), inside)
        if os.name != "nt":
            link = os.path.join(self.tmp, "link.toml")
            os.symlink(inside, link)
            with self.assertRaisesRegex(Refused, "inside the git work tree"):
                secrets_module.find("sim", ("token",), link)
        run_dir = os.path.join(self.tmp, "run")
        os.makedirs(run_dir)
        with self.assertRaisesRegex(Refused, "inside the run's directory"):
            secrets_module.find("sim", ("token",), self.file(text, folder=run_dir), run_dir)
        for bad, says in ((f"[sim]\ntoken = {CANARY}\n", "isn't valid TOML"), ("sim = 1\n", "a line of its own"),
                          ("[sim]\ntoken = 5\n", "must be text")):
            with self.assertRaisesRegex(Refused, says) as e:
                secrets_module.find("sim", ("token",), self.file(bad))
            self.assertNotIn(CANARY, str(e.exception))

    def test_none_on_the_command_line(self):
        p = subprocess.run([sys.executable, "-m", "weir", "run", "x.py", "--token", "k"], capture_output=True, text=True,
                           env={**os.environ, "PYTHONPATH": PYTHON})
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("unrecognized arguments: --token", p.stderr)
        with open(os.path.join(self.tmp, "c.toml"), "w") as f:
            f.write('[broker]\ntoken = "k"\n')
        with self.assertRaisesRegex(ValueError, "no setting `token`"):
            config.read(os.path.join(self.tmp, "c.toml"))


def two_brackets(**kw):
    @strategy(size=units(100), **kw)
    def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
        return Orders(entry=1.0, stop=from_entry(-0.01), target=from_entry(0.01))
    return s


class StartChecks(AtTheExchange):
    def refused(self, s, says, caps=None, info=None, df=None, **kw):
        df = panel_bars(20) if df is None else df
        sim = SimExchange(df, bar=BAR, capabilities=Capabilities(**(caps or {})), info=info)
        d = self.dir()
        with self.assertRaisesRegex(Refused, says):
            self.go(s, sim, d, **kw)
        self.assertFalse(os.path.exists(os.path.join(d, "run.toml")))
        self.assertEqual(sim.received, [])

    def test_the_sizing(self):
        for size in (weir.percent_of_equity(10), weir.notional(1000), weir.risk(10)):
            @strategy(size=size)
            def s(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=1.0, stop=from_entry(-0.01))
            self.refused(s, "the next open, and a real broker needs it")
            self.run_it(s, panel_bars(20), bar=BAR)  # on paper it runs

        @strategy(size=weir.contracts(2))
        def c(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
        self.go(c, SimExchange(panel_bars(20), bar=BAR))

    def test_what_needs_the_close(self):
        @strategy(size=units(1))
        def moc(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, exit_on_close=open > weir.lag(close, 1))

        @strategy(size=units(1), sleeves=1)
        def sleeve(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, exit_on_close=open > weir.lag(close, 1))

        @strategy(size=units(1))
        def fast(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, stop=from_entry(-0.01), exits_on_fill_bar=True)
        self.refused(moc, "exit_on_close")
        self.refused(sleeve, "exit_on_close")
        self.refused(fast, "exits_on_fill_bar")
        for kw, policy, says in (
                (dict(max_contracts=5), "ignore", "sizes with 10 and its account rules hold 5 at most"),
                (dict(daily_loss=DailyLoss(50)), "ignore", "an account rule with a level .`daily_loss=`"),
                (dict(max_drawdown=MaxDrawdown(50)), "ignore", "an account rule with a level .`max_drawdown=`"),
                (dict(daily_loss=DailyLoss(50, basis="realized")), "reverse", "under a realized `daily_loss=`"),
                (dict(daily_loss=DailyLoss(50, basis="realized")), "ignore", None),
                (dict(max_contracts=10, max_trades_per_day=3), "reverse", None)):
            @strategy(size=units(10), bar="15min", account_rules=AccountRules("24/7", **kw))
            def ruled(open: Price, high: Price, low: Price, close: Price) -> Orders:
                return Orders(entry=1.0, when_in_position=policy)
            if says is None:
                checks.program_at_a_broker(ruled, ())
            else:
                self.refused(ruled, says)
        self.refused(two_brackets(bar=BAR, account_rules=AccountRules(daily_loss=DailyLoss(500), flat_by="15:50",
                                                                     calendar="24/7", tz="UTC")), "flat_by")
        self.go(two_brackets(sleeves=1), SimExchange(panel_bars(20), bar=BAR))
        self.refused(two_brackets(sleeves=1), "_delist", df=panel_bars(20).assign(_delist=0.0))
        self.refused(two_brackets(splits=True), "splits", df=panel_bars(20).assign(_split=1.0))

    def test_the_orders_a_venue_takes(self):
        @strategy(size=units(1))
        def rests(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0, entry_type=limit(close))
        s = two_brackets()
        self.refused(rests, "limit orders", {"order_types": ("market", "stop")})
        self.refused(s, "stop orders", {"order_types": ("market", "limit")})
        self.refused(s, "reduce-only", {"reduce_only": False})
        self.refused(rests, "reduce-only", {"reduce_only": False})
        self.refused(s, "can't link them", {"linked": False})
        self.refused(s, "good for 'gtc'", {"tifs": ("day",)})
        self.refused(s, "good for 'opg'", {"tifs": ("day", "gtc")},
                     df=panel_bars(20, start="2024-01-02 14:30"), calendar=weir.Calendar.session(
                         "America/New_York", "09:30", "16:00"))
        self.refused(s, "ids of 20 characters", {"max_id_len": 20})
        self.go(s, SimExchange(panel_bars(20), bar=BAR, capabilities=Capabilities(linked=False, attached_brackets=True)))

    def test_ticks_and_lots(self):
        @strategy(size=units(1))
        def ticked(open: Price(tick=0.5), high: Price(tick=0.5), low: Price(tick=0.5),
                   close: Price(tick=0.5)) -> Orders:
            return Orders(entry=1.0)

        def info(**kw):
            return {"A": InstrumentInfo("A", **kw)}
        self.refused(two_brackets(), r"declare `Price\(tick=0\.01\)`", info=info(tick="0.01"))
        self.refused(ticked, "trades A without one")
        self.refused(ticked, "in ticks of 0.01", info=info(tick="0.01"))
        df = panel_bars(20)
        df[["open", "high", "low", "close"]] = (df[["open", "high", "low", "close"]] * 2).round() / 2
        self.go(ticked, SimExchange(df, bar=BAR, info=info(tick="0.5")))
        self.refused(two_brackets(), "multiples of 1000", info=info(lot="1000"))
        self.go(two_brackets(), SimExchange(df, bar=BAR, info=info(lot="50")))

        @strategy(size=units(0.5))
        def half(open: Price, high: Price, low: Price, close: Price) -> Orders:
            return Orders(entry=1.0)
        self.refused(half, "multiples of 1", {"fractional": False})

    def test_portfolios(self):
        def book(lot=None, **kw):
            @portfolio(capital=100_000.0, **kw)
            def p(open: Price, close: Price) -> Weights:
                return Weights(0.3, **({} if lot is None else {"lot": lot}))
            return p
        lots = {"A": InstrumentInfo("A", lot="0.1", min_notional="5")}
        self.refused(book(min_notional=5.0), r"give `Weights\(lot=0\.1\)`", info=lots)
        self.refused(book(0.25, min_notional=5.0), "multiples of 0.1", info=lots)
        self.refused(book(0.5), "`min_notional=5`", info=lots)
        self.go(book(0.5, min_notional=5.0), SimExchange(panel_bars(20), bar=BAR, info=lots))
        self.refused(book(long_only=False), "sells short", {"short": False})
        self.refused(book(long_only=False), "sells short.* for A", info={"A": InstrumentInfo("A", shortable=False)})

    def test_what_the_runner_itself_needs(self):
        sim = SimExchange(panel_bars(20), bar=BAR)
        with self.assertRaisesRegex(TypeError, "with the methods"):
            quiet(Runner, two_brackets(), bars=sim, broker=object(), run_dir=self.dir(), bar=BAR)
        with self.assertRaisesRegex(ValueError, "same object"):
            quiet(Runner, two_brackets(), bars=CsvBars(panel_bars(20)), broker=sim, run_dir=self.dir(), bar=BAR)
        with self.assertRaisesRegex(ValueError, "are for a real broker"):
            self.run_it(two_brackets(), panel_bars(20), bar=BAR, dedicated=True)
        with self.assertRaisesRegex(ValueError, "on_divergence"):
            self.go(two_brackets(), sim, on_divergence="chase")
        d = self.go(two_brackets(), sim, send_cutoff="5s", dedicated=True).run_dir
        self.go(two_brackets(), sim, d)  # a setting left out is the run's
        for kw, says in (({"send_cutoff": "6s"}, "send_cutoff"), ({"on_divergence": "halt"}, "on_divergence"),
                         ({"dedicated": False}, "dedicated")):
            with self.assertRaisesRegex(Refused, says):
                self.go(two_brackets(), sim, d, **kw)
        with self.assertRaisesRegex(Refused, "the broker was 'sim' and is now 'paper'"):
            self.run_it(two_brackets(), panel_bars(20), run_dir=d)

    def test_a_short_on_a_venue_without_shorts(self):
        """Only the bars can tell whether a strategy sells short: the instrument then stands aside."""
        sim = SimExchange(told_bars(14, {1: -1, 6: 1}, out=[4]), bar=BAR, capabilities=Capabilities(short=False))
        run = self.go(told, sim)
        self.assertEqual([o.side for o in sim.received], ["buy"])
        self.assertIn("doesn't take short sales", events_of(run.run_dir, "apart")[0]["detail"])


class WallClock(AtTheExchange):
    """Connectors without a clock of their own: the run keeps the time of day."""

    def test_a_source_alone(self):
        """Its bars of the past are traded in order, on paper; the ones the run missed come from its history."""
        df = panel_bars(30)
        rows = [weir.run.Bar("A", int(t.value // 1000), {k: float(r[k]) for k in ("open", "high", "low", "close")})
                for t, r in df.iterrows()]

        class Source:
            name, asked = "mine", []

            def __init__(self, given, more=()):
                self.given, self.more, self.out = list(given), list(more), 0

            def subscribe(self, instruments, bar):
                self.asked.append((instruments, bar))

            def poll(self, timeout):
                self.out += 1
                if self.out == 3:
                    raise ConnectionError("no route")
                out, self.given = self.given[:7], self.given[7:]
                return out

            def history(self, instrument, start_us, end_us, bar):
                return [b for b in self.more if start_us <= b.t_us < end_us]

            def close(self):
                pass

            @property
            def ended(self):
                return not self.given
        d = self.dir()
        quiet(lambda: Runner(two_brackets(), bars=Source(rows[:20]), run_dir=d, bar=BAR, universe=["A"]).forever())
        self.assertEqual(Source.asked, [(["A"], "15min")])
        run = quiet(lambda: Runner(two_brackets(), bars=Source(rows[25:], rows[:25]), run_dir=d, bar=BAR).forever())
        want = self.run_it(two_brackets(), df, bar=BAR)
        self.assertEqual(self.model(d), self.model(want.run_dir))
        self.assertEqual(len(run.equity), 30)
        with self.assertRaisesRegex(Refused, "a feed can't say which instruments"):
            Runner(two_brackets(), bars=Source(rows), run_dir=self.dir(), bar=BAR)

    def test_a_broker_beside_a_file(self):
        """Replayed bars and a broker of its own: orders go out at the bars' own time."""
        class Notes(PaperBroker):
            name = "notes"
        broker = Notes()
        with mock.patch.object(weir.run.runner, "PaperBroker", type("Other", (), {})):
            run = self.run_it(guarded, told_bars(12, {1: 1}, sl=90.0), bar=BAR, broker=broker)
        self.assertEqual([o.reason for o in broker.received], ["entry"])  # it never fills, so nothing follows
        self.assertEqual([e["event"] for e in events_of(run.run_dir, "joined", "apart")], ["joined", "apart"])

    def test_a_venue_that_stays_away(self):
        """It is told once, not at every try, and tried again about once a second."""
        class Away(SimExchange):
            tries = 0

            def submit(self, order):
                self.tries += 1
                if self.now < 1_704_067_200_000_000 + 5 * 900_000_000:
                    raise ConnectionError("no route")
                super().submit(order)
        sim = Away(told_bars(14, {1: 1, 8: 1}, out=[5]), bar=BAR)
        run = self.go(told, sim)
        self.assertLess(sim.tries, 60)
        self.assertEqual(len(events_of(run.run_dir, "notice")), 1)
        self.assertEqual([o.reason for o in sim.received], ["entry"])  # the first one's time had passed


# --- the kit --------------------------------------------------------------------------------------------
class TheKit(unittest.TestCase):
    def rig(self, cls=SimExchange, **kw):
        sim = cls(panel_bars(60, freq="1min"), bar="1min", **kw)
        return Rig(broker=sim, received=lambda: sim.received, executed=lambda: [
            x for x in sim._reports if isinstance(x, weir.run.Execution)], price="900.25", patience=300,
            secrets={k: CANARY for k in sim.secrets}, cut=sim._on_drop, mend=sim._on_back)

    def test_ours_pass(self):
        names = conformance(self.rig)
        self.assertEqual(len(names), 12)
        self.assertFalse([n for n in names if "NOT CHECKED" in n])
        self.assertIsInstance(SimExchange(panel_bars(5), bar=BAR), (BarSource, Broker))

        def paper():
            broker = PaperBroker()
            return Rig(broker=broker, received=lambda: broker.received, executed=list, patience=0.3)
        self.assertEqual(conformance(paper), names[:-1] + [  # it has no venue to lose
            f"NOT CHECKED, for the rig has no `cut` and `mend`: {names[-1]}"])
        conformance(lambda: self.rig(capabilities=Capabilities(amend=False, order_types=("market",))))

    def test_an_end_told_before_a_fill(self):
        """An order that filled in part and was cancelled, on a fake that does that: its end comes last."""
        class Parts(SimExchange):
            """Fills one of three, and takes the rest back."""
            def _pieces(self, o):
                return [1] if o.order.type == "market" and not o.order.reduce_only else []

            def _pause(self):
                self._at(self.now, 3, ("cancel", self.received[-1].id))
                return 1000

        class EndFirst(Parts):
            held, late = (), ()

            def poll(self, timeout=0.0):
                got, late = super().poll(timeout), self.late
                fills = [x for x in got if isinstance(x, weir.run.Execution)]
                self.held, self.late = [*self.held, *fills], ()
                if any(isinstance(x, weir.run.OrderUpdate) for x in got):
                    self.held, self.late = (), self.held
                return [x for x in got if x not in fills] + list(late)
        from weir.run.testing import _Timed
        for cls in (Parts, EndFirst):
            sim = cls(panel_bars(10, freq="1min"), bar="1min")
            timed = _Timed(sim, [])
            timed.connect({}, "paper")
            timed.submit(weir.run.Order("w0000000000000.0", "A", "buy", "3"))
            with contextlib.nullcontext() if cls is Parts else self.assertRaisesRegex(
                    AssertionError, "an order's end comes last"):
                got = [x for _ in range(8) for x in timed.poll(20.0)]
            if cls is Parts:
                self.assertEqual([type(x).__name__ for x in got if not isinstance(x, weir.run.Bar)],
                                 ["Execution", "OrderUpdate"])

    def test_connectors_with_a_fault(self):
        real = SimExchange

        class Rounds(real):
            def submit(self, order):
                super().submit(weir.run.desk.replace(order, qty=str(float(order.qty))))

        class NewIds(real):
            def submit(self, order):
                self.n = getattr(self, "n", 0) + 1
                super().submit(weir.run.desk.replace(order, id=f"{order.id}{self.n}"))

        class Drops(real):
            def poll(self, timeout=0.0):
                return [x for x in super().poll(timeout) if not isinstance(x, weir.run.Execution)]

        class Merges(real):
            def poll(self, timeout=0.0):
                return [weir.run.desk.replace(x, price="1") if isinstance(x, weir.run.Execution) else x
                        for x in super().poll(timeout)]

        class TooSoon(real):
            def _read(self, source):
                super()._read(source)
                self._queue = [(when - 30_000_000 if what[0] == "bar" else when, phase, n, what)
                               for when, phase, n, what in self._queue]
                weir.run.sim.heapq.heapify(self._queue)

        class Tells(real):
            secrets = ("token",)

            def connect(self, secrets, endpoint):
                super().connect(secrets, endpoint)
                self.token = secrets["token"].reveal()

        class Boasts(real):
            def _on_arrive(self, o):
                if o.order.type == "stop":
                    return self._end(o, "reject")
                return super()._on_arrive(o)

        class NoCancel(real):
            def cancel(self, order_id):
                pass

        def change(**kw):
            return lambda self, order: real.submit(self, weir.run.desk.replace(order, **{
                k: v for k, v in kw.items() if getattr(order, k) is not None}))
        executions = (weir.run.Execution, weir.run.OrderUpdate)

        class TellsOnce(real):
            def connect(self, secrets, endpoint):
                real.connect(self, secrets, endpoint)
                self._out = [x for x in self._out if not isinstance(x, executions)]

        class Forgets(real):
            """It keeps the ids it sent itself, and no longer than its connection."""
            def connect(self, secrets, endpoint):
                real.connect(self, secrets, endpoint)
                self._ids = set()

        class Unlinked(real):
            submit = change(link=None)

        class OtherLimit(real):
            submit = change(limit="1")

        class NotReduceOnly(real):
            submit = change(reduce_only=False)

        class IgnoresReduceOnly(real):
            """It passes the word on, to a venue that doesn't know it."""
            def _fill(self, o, raw):
                o.order = weir.run.desk.replace(o.order, reduce_only=False)
                real._fill(self, o, raw)

        class Unsigned(real):
            def positions(self):
                return {i: abs(q) for i, q in real.positions(self).items()}

        class NoPositions(real):
            def positions(self):
                return {}

        class NoEquity(real):
            def account(self):
                return weir.run.Account("nan", "0")

        class CancelsStops(real):
            """Drops the stop as the position turns, and lets it open one."""
            def _on_cancel(self, order_id, note=""):
                o = self._orders.get(order_id)
                if note == "nothing left to reduce" and o is not None:
                    o.order = weir.run.desk.replace(o.order, reduce_only=False)
                    return real._fill(self, o, 0.01)
                return real._on_cancel(self, order_id, note)

        class KeepsPrice(real):
            def amend(self, order_id, *, qty=None, price=None):
                real.amend(self, order_id, qty=qty)

        class Ahead(real):
            def time(self):
                return real.time(self) + 3_600_000_000

        class Swallows(real):
            def positions(self):
                try:
                    return real.positions(self)
                except ConnectionError:
                    return {}

        class Quiet(real):
            def poll(self, timeout=0.0):
                return [x for x in real.poll(self, timeout) if not isinstance(x, weir.run.Notice)]

        class LogsBase64(real):
            secrets = ("token",)

            def connect(self, secrets, endpoint):
                real.connect(self, secrets, endpoint)
                key = base64.b64encode(b"user:" + secrets["token"].reveal().encode()).decode()
                self.header = f"Authorization: Basic {key}"

        class OpenBar(real):
            def history(self, instrument, start_us, end_us, bar):
                return [self._bar(instrument, i) for i, (t, _, _) in enumerate(self._bars[instrument])
                        if start_us <= t < end_us and t <= self.now]
        for cls, says in ((TellsOnce, "told again"), (Forgets, "already has"), (Unlinked, "the link"),
                          (OtherLimit, "the limit"), (NotReduceOnly, "the reduce_only"),
                          (IgnoresReduceOnly, "`positions` gives"), (Unsigned, "`positions` gives"),
                          (NoPositions, "`positions` gives"), (NoEquity, "isn't a number"),
                          (CancelsStops, "`positions` gives"), (KeepsPrice, "changes the order's price"),
                          (Ahead, "isn't the venue's"), (Swallows, "positions.. must raise"),
                          (Quiet, "poll.. must raise"), (LogsBase64, "secret"), (OpenBar, "hasn't closed"),
                          (Rounds, "changes nothing"), (NewIds, "already has"), (Drops, "none left out"),
                          (Merges, "as the venue made it"), (TooSoon, "before it closed"), (Tells, "secret"),
                          (Boasts, "its capabilities name"), (NoCancel, "told once")):
            with self.subTest(cls=cls.__name__), self.assertRaisesRegex(AssertionError, says):
                conformance(lambda: self.rig(cls))


class NoNetwork(AtTheExchange):
    def test_no_socket(self):
        def refuse(*args, **kwargs):
            raise AssertionError("a socket was opened")
        with mock.patch.object(socket.socket, "connect", refuse), mock.patch.object(socket, "create_connection", refuse):
            sim = SimExchange(panel_bars(40, "ABCD", 3), bar=BAR)
            run = self.go(venue_portfolio(3), sim)
            weir.run.halt(run.run_dir, broker=sim)
            conformance(TheKit().rig)

    def test_no_client_is_imported(self):
        code = ("import sys, weir, weir.run, weir.run.testing, weir.run.checks, weir.run.watchdog; "
                "print(sorted(m for m in sys.modules if m.split('.')[0] in ('ssl', 'http', 'urllib3', 'requests', "
                "'websocket', 'websockets', 'aiohttp', 'httpx') or m in ('socket', 'urllib.request')))")
        base = "import sys, weir; " + code[code.index("print"):]  # its workers import `socket`
        env = {**os.environ, "PYTHONPATH": PYTHON}
        got, was = (subprocess.run([sys.executable, "-c", c], capture_output=True, text=True, env=env, check=True).stdout
                    for c in (code, base))
        self.assertEqual(got, was)


if __name__ == "__main__":
    unittest.main()
