"""The tools that hold the public API still (design 0042, §4): ``scripts/python_api.py``, ``rust_api.py`` and
``c_api.py``.

What runs here with the whole suite tests the tools themselves, on small inputs. **Whether the API agrees with its
records in ``tests/api/`` is not tested here:** the ``api`` workflow does that, in jobs of its own, so that it doesn't
become part of a required check (that is the owner's decision).

``PlantedInPython`` changes Weir as a careless edit would (a name gone, a default changed, a column renamed...) and checks
that each one is reported and nothing else is. It builds the whole listing twice, so it runs only with
``WEIR_API_LISTING=1``, in that workflow.

The tests skip when ``scripts/`` isn't here (``scripts/run_installed_tests.py``).
"""

import contextlib
import functools
import io
import os
import re
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
PRESENT = os.path.exists(os.path.join(SCRIPTS, "python_api.py"))
if PRESENT:
    sys.path.insert(0, SCRIPTS)
    import c_api
    import python_api
    import rust_api

sys.path.insert(0, os.path.join(HERE, "..", "python"))


def said(main, *args):
    """(exit code, what it printed)."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = main(list(args))
    return code, out.getvalue()


@unittest.skipUnless(PRESENT, "scripts/ is not here")
class PythonListing(unittest.TestCase):
    OLD = {"weir.ema": "function", "weir.ema(x)": "argument 1, required", "weir.ema(span)": "argument 2, default None",
           "weir.Result.trades[pnl]": "column", "weir run": "command [provisional]",
           "weir run --bar": "option, default None [provisional]"}

    def compare(self, **changes):
        now = {**self.OLD, **{k: v for k, v in changes.pop("now", {}).items()}}
        for gone in changes.pop("gone", ()):
            del now[gone]
        return python_api.compare(self.OLD, now)

    def test_no_change(self):
        self.assertEqual(self.compare(), ([], []))

    def test_a_removal_and_a_change_break(self):
        broken, new = self.compare(gone=["weir.Result.trades[pnl]", "weir run --bar"],
                                   now={"weir.ema(span)": "argument 2, default 14"})
        self.assertEqual(broken, ["removed: weir.Result.trades[pnl] (column)",
                                  "changed: weir.ema(span): was 'argument 2, default None', "
                                  "is 'argument 2, default 14'",
                                  "removed: weir run --bar (option, default None [provisional])"])
        self.assertEqual(new, [])

    def test_an_addition_does_not(self):
        added = {"weir.ema(adjust)": "keyword, default True", "weir.hma": "function", "weir.hma(x)": "argument 1, required",
                 "weir.Result.trades[r]": "column", "weir run --live": "option, no value [provisional]",
                 "weir serve": "command", "weir serve --port": "option, required"}
        broken, new = self.compare(now=added)
        self.assertEqual((broken, len(new)), ([], len(added)))

    def test_a_new_argument_that_must_be_given_breaks_every_call(self):
        for name, what in (("weir.ema(adjust)", "keyword, required"),
                           ("weir run --live", "option, required [provisional]")):
            broken, new = self.compare(now={name: what})
            self.assertEqual((broken, new), ([f"new, and must be given: {name} ({what})"], []))

    def test_the_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "python.txt")
            python_api.write(self.OLD, path)
            self.assertEqual(python_api.read(path), self.OLD)

            def run(now, *args):
                with mock.patch.object(python_api, "build", lambda: now):
                    return said(python_api.main, "--file", path, *args)
            self.assertEqual(run(self.OLD)[0], 0)
            # an addition is refused until it is added, and adding it changes no other line
            more = {**self.OLD, "weir.hma": "function"}
            code, text = run(more)
            self.assertEqual(code, 1)
            self.assertIn("new: weir.hma (function)", text)
            self.assertIn("--add", text)
            self.assertEqual(run(more, "--add")[0], 0)
            self.assertEqual((python_api.read(path), run(more)[0]), (more, 0))
            # `--add` neither hides nor records a change
            less = {k: v for k, v in more.items() if not k.startswith("weir.ema")}
            for args in ((), ("--add",)):
                code, text = run(less, *args)
                self.assertEqual(code, 1, args)
                self.assertIn("removed: weir.ema(span)", text)
                self.assertIn("--rerecord", text)
                self.assertEqual(python_api.read(path), more)
            # `--rerecord` takes the named change, with what is under it, and no other
            less.pop("weir.hma")
            code, text = run(less, "--rerecord", "weir.ema")
            self.assertEqual(code, 1)
            self.assertIn("removed: weir.hma", text)
            self.assertNotIn("weir.ema", text)
            self.assertEqual(run(less, "--rerecord", "weir.hma")[0], 0)
            self.assertEqual(python_api.read(path), less)
            with self.assertRaises(SystemExit):
                run(less, "--rerecord", "weir.nothing")

    def test_a_line_that_would_differ_between_versions_is_refused(self):
        facts = python_api.Facts()
        with self.assertRaisesRegex(ValueError, "not a line"):
            facts.put("weir.f(x)", f"keyword, default {object()!r}")
        facts.put("weir.f(x)", "keyword, default 1")
        with self.assertRaisesRegex(ValueError, "both"):
            facts.put("weir.f(x)", "keyword, default 2")

    def test_what_is_provisional(self):
        facts = python_api.Facts()
        for name, provisional in (("weir.futures.Roll", True), ("weir run --bars", True), ("weir.run.Runner", True),
                                  ("weir.strategy(roll_costs)", True), ("weir.Signal.live(contracts)", True),
                                  ("weir.Margin.per_contract", True), ("weir.Strategy.futures", True),
                                  ("weir.contracts", False), ("weir.contracts(n)", False), ("weir check", False),
                                  ("weir.account_rules.AccountRules(max_contracts)", False),
                                  ("weir.Result.trades[pnl]", False)):
            facts.put(name, "x")
            self.assertEqual(facts[name].endswith("[provisional]"), provisional, name)


@unittest.skipUnless(PRESENT and os.environ.get("WEIR_API_LISTING") == "1", "set WEIR_API_LISTING=1 (slow)")
class PlantedInPython(unittest.TestCase):
    def test_each_planted_change_is_reported_and_nothing_else(self):
        import weir
        from weir import __main__ as command, checks, futures, orders, research
        before = python_api.build()

        def ema(x, span=14, *, t=None, halflife=None):
            return real_ema(x, span, t=t, halflife=halflife)

        real_ema, real_table, real_stats, real_parser = (weir.ema, orders.trades_from_bars, research._stats,
                                                         command.build_parser)

        def bfill(x, how):
            raise NotImplementedError

        def more(*args, **kw):
            trades, opened = real_table(*args, **kw)
            return trades.assign(money=trades["pnl"]), opened

        def fewer(*args, **kw):
            return {k: str(v) if k == "halves" else v for k, v in real_stats(*args, **kw).items() if k != "profit_factor"}

        def unfilled(v):   # one kind of row loses a key that the others keep
            return [{k: x for k, x in row.items() if k != "cut" or row["kind"] != "entry"} for row in real_unfilled(v)]

        def level(order):   # a stop entry under another name for its price
            if (order["type"], order["reason"]) == ("stop", "entry"):
                order["level"] = order.pop("price")

        def intents(v, cap=None, pyramiding=1):   # an order without its size
            out = real_intents(v, cap, pyramiding)
            for o in out:
                if (o["type"], o["reason"]) == ("market", "account"):
                    del o["qty"]
            return out

        def fills(v, capacity=False, adverse=False):
            out = real_fills(v, capacity, adverse)
            for f in out:
                if f["kind"] == "exit":
                    f.pop("adverse", None)
            return out

        @functools.wraps(orders.LiveStrategy.update)
        def update(self, *args, **kw):   # an order under another name for its level, once its id is made (0031)
            step = real_update(self, *args, **kw)
            for o in step.intents if self.signal.futures is None else ():   # a chain reads these itself: `chain_step`
                level(o)
            return step

        def chain_step(self, *args):   # the same edit in the orders a futures program lists
            step = real_chain_step(self, *args)
            for o in step.intents:
                level(o)
            return step

        real_intents, real_fills, real_chain_step = orders.intents, orders.fills, futures.LiveChain._step

        def warmup(self, data=None, **cols):   # another kind of object
            return real_warmup(self, data, **cols).equity

        def single_view(*args, **kw):   # a key that only some data brings
            view = real_view(*args, **kw)
            view.facts.pop("missing_times", None)
            return view

        real_unfilled, real_warmup, real_view = orders.unfilled, orders.LiveStrategy.warmup, checks._single_view
        real_update = orders.LiveStrategy.update

        def parser():
            p = real_parser()
            replay = p._subparsers._group_actions[0].choices["replay"]
            replay._actions = [a for a in replay._actions if "--against" not in a.option_strings]
            return p

        with contextlib.ExitStack() as stack:   # each line is one careless edit
            for patch in (mock.patch.object(weir, "ema", ema),
                          mock.patch.object(weir, "__all__", [n for n in weir.__all__ if n != "vwap"]),
                          mock.patch.object(weir, "bfill", bfill),
                          mock.patch.object(weir.Costs, "describe", property(lambda self: str)),
                          mock.patch.object(orders.LiveStrategy, "update", update),
                          mock.patch.object(orders, "trades_from_bars", more),
                          mock.patch.object(research, "_stats", fewer),
                          mock.patch.object(orders, "unfilled", unfilled),
                          mock.patch.object(orders, "intents", intents),
                          mock.patch.object(orders, "fills", fills),
                          mock.patch.object(futures.LiveChain, "_step", chain_step),
                          mock.patch.object(orders.LiveStrategy, "warmup", warmup),
                          mock.patch.object(checks, "_single_view", single_view),
                          mock.patch.object(command, "build_parser", parser)):
                stack.enter_context(patch)
            after = python_api.build()
        broken, new = python_api.compare(before, after)
        self.assertEqual({b.split(" (")[0].split(": was")[0] for b in broken if "profit_factor" not in b and "halves" not in b}, {
            "changed: weir.ema(span)", "removed: weir.vwap", "removed: weir.vwap(price)", "removed: weir.vwap(volume)",
            "changed: weir.Costs.describe", "removed: weir.Costs.describe()", "new, and must be given: weir.bfill(how)",
            "removed: weir replay --against",
            "removed: weir.vwap()", "removed: weir.Strategy.live().update().unfilled[entry][cut]",
            "removed: weir.Strategy.live().update().intents[stop entry][price]",
            "removed: weir.Strategy.live(contracts=...).update().intents[stop entry][price]",
            "removed: weir.Strategy.live().update().intents[market account][qty]",
            "removed: weir.Strategy.live().update().expected_fills[exit][adverse]",
            "removed: weir.CheckReport.facts[missing_times]", "changed: weir.Strategy.live().warmup()"})
        self.assertIn("removed: weir.Result.stats()[profit_factor] (key: number)", broken)
        self.assertIn("changed: weir.Result.stats()[halves]: was 'key: tuple', is 'key: str'", broken)
        self.assertEqual(new, ["new: weir.ChunkedResult.trades[money] (column)",
                               "new: weir.Result.trades[money] (column)",
                               "new: weir.Strategy.live().update().intents[stop entry][level] (key: number)",
                               "new: weir.Strategy.live(contracts=...).update().intents[stop entry][level] "
                               "(key: number [provisional])"])


SEMVER = """\
    Checking weir-signals v0.9.0 -> v0.9.1 (assume minor change)
     Checked [   0.018s] 208 checks: 206 pass, 2 fail, 0 warn, 71 skip

--- failure enum_marked_non_exhaustive: enum marked #[non_exhaustive] ---

Description:
A public enum has been marked #[non_exhaustive].
        ref: https://doc.rust-lang.org/cargo/reference/semver.html
       impl: https://github.com/obi1kenobi/cargo-semver-checks/tree/v0.52.0/src/lints/x.ron

Failed in:
  enum RollReason in /home/user/weir/engine/src/chain.rs:54

--- failure inherent_method_missing: pub method removed or renamed ---

Failed in:
  weir_signals::Program::load, previously in file /root/registry/weir-signals-0.9.0/src/lib.rs:75
  weir_signals::Program::name, previously in file C:\\registry\\weir-signals-0.9.0\\src\\lib.rs:80

     Summary semver requires new major version: 2 major and 0 minor checks failed
"""


@unittest.skipUnless(PRESENT, "scripts/ is not here")
class RustReport(unittest.TestCase):
    FOUND = ["enum_marked_non_exhaustive: enum RollReason", "inherent_method_missing: weir_signals::Program::load",
             "inherent_method_missing: weir_signals::Program::name"]

    def test_the_report_is_read(self):
        self.assertEqual(rust_api.parse(SEMVER), ("0.9.0", self.FOUND))

    def test_a_report_it_cannot_read_is_an_error(self):
        for text in ("error: could not find weir-signals", SEMVER.replace("--- failure", "=== failure"),
                     SEMVER.replace("Failed in:", "Found in:")):
            with self.assertRaises(ValueError):
                rust_api.parse(text)

    def test_only_what_is_accepted_since_that_release_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "accepted.txt")

            def run(accepted, *args, text=SEMVER, returncode=100):
                with open(path, "w", encoding="utf-8") as f:
                    f.write("".join(f"{line}\n" for line in accepted))
                done = mock.Mock(stdout=text, returncode=returncode)
                with mock.patch.object(rust_api.subprocess, "run", return_value=done), \
                        mock.patch.object(rust_api, "compare_listing", lambda add, accept: ""), \
                        mock.patch.object(rust_api, "FILE", path), \
                        mock.patch.object(rust_api.read, "__defaults__", (path,)):
                    return said(rust_api.main, *args)
            every = [f"0.9.0 {f}" for f in self.FOUND]
            self.assertEqual(run(every)[0], 0)
            code, text = run(every[:-1])
            self.assertEqual(code, 1)
            self.assertIn("1 change(s) since 0.9.0", text)
            self.assertIn("weir_signals::Program::name", text.split("1 change(s)")[1])
            self.assertEqual(run([f.replace("0.9.0", "0.8.1") for f in every])[0], 1)   # accepted for another release
            self.assertEqual(run([], "--accept")[0], 0)
            with open(path, encoding="utf-8") as f:
                self.assertEqual([line.strip() for line in f if not line.startswith("#")], every)
            clean = SEMVER.split("\n\n")[0].replace("206 pass, 2 fail", "208 pass, 0 fail")
            self.assertEqual(run([], text=clean, returncode=0)[0], 0)
            self.assertEqual(run([], text=clean, returncode=101)[0], 1)   # it stopped for another reason


def crate(**changes):
    """rustdoc's JSON of a crate with a struct, its method, a non-exhaustive enum and a constant."""
    number, text = {"primitive": "u32"}, {"borrowed_ref": {"lifetime": None, "is_mutable": False,
                                                           "type": {"primitive": "str"}}}
    path = lambda name, *args: {"resolved_path": {"path": name, "id": 99, "args": {"angle_bracketed": {   # noqa: E731
        "args": [{"type": a} for a in args], "constraints": []}} if args else None}}
    me = {"borrowed_ref": {"lifetime": None, "is_mutable": True, "type": {"generic": "Self"}}}
    given = {"argument": text, "output": path("Option", {"primitive": "usize"}), "field": number, "value": "7u32",
             "variant": number, "attrs": ["non_exhaustive"], "renamed": "Bar", "number": None, "bound": None, "item": number,
             **changes}
    bound = [{"trait_bound": {"trait": {"path": given["bound"], "args": None}}}] if given["bound"] else []
    typed = {"params": [{"name": "T", "kind": {"type": {"is_synthetic": False, "bounds": bound}}}], "where_predicates": []}
    none = {"params": [], "where_predicates": []}
    inner = [
        ("krate", {"module": {"items": [9, 5, 8, 10]}}, []),
        ("Bar", {"struct": {"kind": {"plain": {"fields": [2], "has_stripped_fields": True}}, "generics": typed,
                            "impls": [3, 13]}}, []),
        ("size", {"struct_field": given["field"]}, []),
        (None, {"impl": {"is_synthetic": False, "blanket_impl": None, "trait": None, "items": [4],
                        "generics": none}}, []),
        ("find", {"function": {"sig": {"inputs": [["self", me], ["name", given["argument"]]], "output": given["output"]},
                               "generics": none, "header": {"is_const": False, "is_async": False, "is_unsafe": False}}}, []),
        ("Why", {"enum": {"generics": none, "variants": [6], "impls": []}}, given["attrs"]),
        ("Late", {"variant": {"kind": {"struct": {"fields": [7]}}, "discriminant": None}}, []),
        ("by", {"struct_field": given["variant"]}, []),
        ("MOST", {"constant": {"type": number, "const": {"value": given["value"]}}}, []),
        (None, {"use": {"source": "inside::Bar", "name": given["renamed"], "id": 1, "is_glob": False}}, []),
        ("Side", {"enum": {"generics": none, "variants": [11, 12], "impls": []}}, []),
        ("Buy", {"variant": {"kind": "plain", "discriminant": None}}, []),
        ("Sell", {"variant": {"kind": "plain", "discriminant": given["number"] and {"value": given["number"]}}}, []),
        (None, {"impl": {"is_synthetic": False, "blanket_impl": None, "trait": {"path": "Iterator", "args": None},
                         "items": [14], "generics": none}}, []),
        ("Item", {"assoc_type": {"type": given["item"]}}, [])]
    return {"format_version": rust_api.FORMAT, "root": 0, "index": {str(i): {
        "name": n, "inner": x, "attrs": a, "docs": "**Provisional**, with futures." if n == "MOST" else None,
        "deprecation": None, "span": None} for i, (n, x, a) in enumerate(inner)}}


@unittest.skipUnless(PRESENT, "scripts/ is not here")
class RustListing(unittest.TestCase):
    def test_every_item_is_listed_with_its_types(self):
        self.assertEqual(rust_api.listing(crate()), {
            "krate::Bar": "struct<T>", "krate::Bar as Iterator": "impl", "krate::Bar as Iterator::Item": "type = u32",
            "krate::Side": "enum", "krate::Side::Buy": "variant, 0 as a number", "krate::Side::Sell": "variant, 1 as a number",
            "krate::Bar.size": "u32", "krate::Bar::find": "fn(&mut self, &str) -> Option<usize>",
            "krate::Why": "enum #[non_exhaustive]", "krate::Why::Late": "variant", "krate::Why::Late.by": "u32",
            "krate::MOST": "const u32 = 7u32 [provisional]"})

    def test_a_change_of_a_type_breaks(self):
        before = rust_api.listing(crate())
        for changed, name in (({"output": {"primitive": "f64"}}, "krate::Bar::find"), ({"output": None}, "krate::Bar::find"),
                              ({"argument": {"primitive": "u8"}}, "krate::Bar::find"),
                              ({"field": {"primitive": "u64"}}, "krate::Bar.size"),
                              ({"variant": {"primitive": "f64"}}, "krate::Why::Late.by"),
                              ({"attrs": []}, "krate::Why"), ({"value": "8u32"}, "krate::MOST"),
                              ({"number": "7"}, "krate::Side::Sell"), ({"bound": "Copy"}, "krate::Bar"),
                              ({"item": {"primitive": "u8"}}, "krate::Bar as Iterator::Item")):
            broken, new = python_api.compare(before, rust_api.listing(crate(**changed)))
            self.assertEqual((len(broken), new), (1, []), changed)
            self.assertIn(f"changed: {name}: was", broken[0])

    def test_a_type_goes_by_its_public_name(self):
        before = rust_api.listing(crate())
        now = rust_api.listing(crate(renamed="Rebar", output={"resolved_path": {"path": "Bar", "id": 1, "args": None}}))
        self.assertEqual(now["krate::Rebar::find"], "fn(&mut self, &str) -> Rebar")
        broken, new = python_api.compare(before, now)
        self.assertEqual((len(broken), len(new)), (5, 5))   # the type, its field, its method and its trait with a type
        self.assertTrue(all("krate::Bar" in b for b in broken), broken)

    def test_a_constant_that_is_not_a_number_is_read_from_the_source(self):
        span = {"filename": "engine/src/chain.rs", "begin": [38, 1], "end": [39, 114]}
        with mock.patch("builtins.open", mock.mock_open(read_data="\n" * 37 + 'pub const NAMES: [&str; 2] =\n    ["t",  "x"];\n')):
            self.assertEqual(rust_api.written({"span": span}), '["t", "x"]')

    def test_another_rust_is_a_message_not_a_traceback(self):
        for error in (ValueError("format 60"), rust_api.subprocess.CalledProcessError(101, ["cargo", "doc"]),
                      FileNotFoundError("cargo")):
            with mock.patch.object(rust_api, "compare_release", side_effect=error):
                code, text = said(rust_api.main)
            self.assertEqual(code, 1)
            self.assertTrue(text.startswith("scripts/rust_api.py: "), text)

    def test_what_it_cannot_write_is_an_error(self):
        for changed in ({"field": {"function_pointer": {}}}, {"output": {"pat": {}}}):
            with self.assertRaisesRegex(ValueError, "can't write"):
                rust_api.listing(crate(**changed))
        with self.assertRaisesRegex(ValueError, "RUSTUP_TOOLCHAIN"):
            rust_api.listing({**crate(), "format_version": 1})


@unittest.skipUnless(PRESENT, "scripts/ is not here")
class CHeader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.header = c_api.public_part(c_api.text_of(c_api.HEADER))
        cls.now = c_api.declarations(cls.header)

    def edited(self, *edits):
        text = self.header
        for old, new in edits:
            self.assertEqual(text.count(old), 1, old)
            text = text.replace(old, new)
        return c_api.compare(self.now, c_api.declarations(text))

    def test_every_public_declaration_is_read_and_no_private_one(self):
        def named(header):
            return set(re.findall(r"\b(weir_\w+)\(", re.sub(r"/\*.*?\*/", "", header, flags=re.S)))
        full = c_api.text_of(c_api.HEADER)
        private = named(full[full.index(c_api.PRIVATE):])
        self.assertIn("weir_compile", private)   # engine-capi/tests/header.rs has the whole list
        self.assertEqual({n[:-2] for n in self.now if n.endswith("()")}, named(full) - private)
        futures = {n for n, (_, provisional) in self.now.items() if provisional}
        self.assertIn("weir_chain_run()", futures)
        self.assertNotIn("weir_batch()", futures)

    def test_each_kind_of_change_breaks(self):
        for edit, message, provisional in (
                (("double weir_stream_event_end(const WeirStream *s);", ""), "removed: weir_stream_event_end()", False),
                (("uint64_t weir_stream_ticks(", "uint32_t weir_stream_ticks("), "changed: weir_stream_ticks()", False),
                (("void weir_stream_free(WeirStream *s);", "void weir_stream_free(WeirStream *s, int now);"),
                 "changed: weir_stream_free()", False),
                (("#define WEIR_REJECTED 1", "#define WEIR_REJECTED 3"), "changed: WEIR_REJECTED", False),
                (("    size_t first_lane;\n", ""), "changed: struct WeirPanelOverflow", False),
                (("    size_t first_lane;\n", "    size_t first_lane;\n    double at;\n"),
                 "changed: struct WeirPanelOverflow", False),
                (("#define WEIR_ROLL_FIELDS 11", "#define WEIR_ROLL_FIELDS 12"), "changed: WEIR_ROLL_FIELDS", True)):
            broken, new = self.edited(edit)
            self.assertEqual((len(broken), new), (1, []), edit)
            self.assertTrue(broken[0][0].startswith(message), broken)
            self.assertEqual(broken[0][1], provisional)

    def test_what_breaks_nobody(self):
        self.assertEqual(self.edited(("void weir_stream_free(WeirStream *s);",
                                      "void  weir_stream_free( WeirStream* stream );")), ([], []))
        broken, new = self.edited(("void weir_stream_free(WeirStream *s);",
                                   "void weir_stream_free(WeirStream *s);\nint weir_stream_reset(WeirStream *s);"))
        self.assertEqual((broken, new), ([], ["new: weir_stream_reset(): int (WeirStream *)"]))

    def test_from_1_0_only_a_provisional_change_can_be_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            header, smoke, kept = (os.path.join(tmp, n) for n in ("weir.h", "smoke.c", "kept.c"))
            private = c_api.PRIVATE + "\n */\n"

            def run(version, edit, *args):
                text = self.header.replace(*edit)
                at = text.rindex("#ifdef __cplusplus")
                self.write(header, text[:at] + private + text[at:])
                self.write(smoke, version)
                with mock.patch.multiple(c_api, HEADER=header, SMOKE=smoke, FROZEN_SMOKE=kept, version=lambda: version,
                                         FROZEN_HEADER=os.path.join(tmp, "include", "weir.h")):
                    return said(c_api.main, *args)[0]
            same, real = ("", ""), ("#define WEIR_REJECTED 1", "#define WEIR_REJECTED 3")
            futures = ("#define WEIR_ROLL_FIELDS 11", "#define WEIR_ROLL_FIELDS 12")
            self.assertEqual(run("0.9.0", same, "--rerecord"), 0)
            self.assertEqual(c_api.text_of(kept), "0.9.0")
            self.assertEqual([run("0.9.0", real), run("0.9.0", real, "--add"), run("0.9.0", real, "--rerecord"),
                              run("0.9.0", real)], [1, 1, 0, 0])
            self.assertEqual(run("0.9.0", same, "--rerecord"), 0)
            self.assertEqual([run("1.0.0", real, "--rerecord"), run("1.2.0", futures),
                              run("1.2.0", futures, "--rerecord"), run("1.2.0", futures)], [1, 1, 0, 0])
            self.assertEqual(c_api.text_of(kept), "0.9.0")   # 1.x never replaces the kept smoke.c

    def write(self, path, text):
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    unittest.main()
