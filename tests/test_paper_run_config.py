"""``weir run --config FILE`` (design 0034, phase 2): the settings of a run from a TOML file.

A run from the file is the run of the same command line, byte for byte; an option wins over the file; paths are the
file's; and whatever the file has that isn't a setting, is of another kind or isn't built yet is an error, before
anything is written."""

import os
import re
import shlex
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from test_paper_run import CommandLine as _CommandLine  # noqa: E402
from test_paper_run import bars, cells, day_files  # noqa: E402
from test_paper_run_restarts import record  # noqa: E402
from weir.run import config  # noqa: E402


class Config(_CommandLine):
    def write(self, text, name="live.toml"):
        path = os.path.join(self.tmp, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def ok(self, *args):
        code, out, err = self.weir("run", *args)
        self.assertEqual((code, err), (0, ""), out)
        return out

    def manifest(self, d):
        with open(os.path.join(d, "run.toml"), encoding="utf-8") as f:
            return f.read()

    def test_the_file_is_the_command_line(self):
        old = os.path.join(self.tmp, "old.csv")
        df = bars(150)
        df.iloc[:60].rename_axis("when").to_csv(old)
        df.iloc[60:].rename_axis("when").to_csv(self.bars)
        a, b = self.dir(), self.dir()
        path = self.write(f"""
            strategy = "mine.py:cross"
            run = "{os.path.basename(b)}"
            bar = "15min"
            calendar = "24/7"
            instrument = "EUR_USD"
            engine = "python"
            [bars]
            source = "csv"
            path = "bars.csv"
            time = "when"
            tz = "UTC"
            [broker]
            name = "paper"
            [warmup]
            path = "old.csv"
        """)
        # `when` isn't a name a bars file's time column is looked for by, and has no option of its own
        df.iloc[:60].to_csv(old + "2", index_label="t")
        df.iloc[60:].to_csv(self.bars + "2", index_label="t")
        self.ok(self.file, "--bars", self.bars + "2", "--run", a, "--bar", "15min", "--calendar", "24/7", "--tz", "UTC",
                "--instrument", "EUR_USD", "--engine", "python", "--warmup", old + "2")
        self.ok("--config", path)
        self.assertEqual(record(a), record(b))
        x = self.manifest(a).replace(".csv2", ".csv")
        self.assertEqual(x, self.manifest(b).replace('time = "when"\n', ""))
        self.assertIn("(0 new)", self.ok("--config", path))  # and the same command continues it

    def test_a_byte_order_mark(self):
        """At the file's beginning, as Windows programs write it, and in a bars file; anywhere else it is refused."""
        with open(self.bars, encoding="utf-8") as f:
            text = f.read()
        with open(self.bars, "w", encoding="utf-8") as f:
            f.write("\ufeff" + text)
        d = self.dir()
        settings = f'strategy = "mine.py:cross"\nrun = "{os.path.basename(d)}"\nbar = "15min"\n[bars]\npath = "bars.csv"\n'
        self.ok("--config", self.write("\ufeff" + settings))
        code, _, err = self.weir("run", "--config", self.write(settings + "\ufeff"))
        self.assertEqual(code, 4)
        self.assertIn("isn't valid TOML", err)

    def test_an_option_wins_and_paths_are_the_files(self):
        d = self.dir()
        path = self.write(f"""
            strategy = "../mine.py"
            run = "../{os.path.basename(d)}"
            bar = "5min"
            universe = ["A"]
            clock_tolerance = "1s"
            until_end = true
            [bars]
            source = "follow"
            path = "../feed.jsonl"
            format = "jsonl"
            [assembler]
            deadline = "5s"
        """, "settings/live.toml")
        self.assertEqual(config.read(path), {
            "strategy": os.path.join(self.tmp, "mine.py"), "run": d, "bar": "5min", "universe": ["A"],
            "clock_tolerance": "1s", "until_end": True, "bars": "follow:" + os.path.join(self.tmp, "feed.jsonl"),
            "format": "jsonl", "deadline": "5s"})
        path = self.write(f'strategy = "mine.py"\nrun = "{os.path.basename(d)}"\nbar = "5min"\nclock_tolerance = "1s"\n'
                          '[bars]\nsource = "follow"\npath = "feed.jsonl"\nformat = "jsonl"')
        other = self.dir()
        self.ok("--config", path, "--bar", "15min", "--bars", self.bars, "--run", other)
        self.assertFalse(os.path.exists(d))
        self.assertIn("bar_us = 900000000\n", self.manifest(other))
        self.assertIn("clock_tolerance_us = 1000000\n", self.manifest(other))
        self.assertEqual(len(day_files(other, "bars", "# weir-bars 1")), 150)

    def test_a_feed(self):
        feed = os.path.join(self.tmp, "feed.csv")
        bars(60).iloc[:40].to_csv(feed, index_label="t")
        path = self.write('strategy = "mine.py"\nrun = "live"\nbar = "15min"\nuntil_end = true\n'
                          '[bars]\nsource = "follow"\npath = "feed.csv"')
        self.assertIn("cross: 40 steps", self.ok("--config", path))
        self.assertIn('source = "follow"', self.manifest(os.path.join(self.tmp, "live")))
        bars(60).to_csv(feed, index_label="t")
        self.assertIn("cross: 60 steps (20 new)", self.ok("--config", path))
        self.assertEqual([e["event"] for e in cells(os.path.join(self.tmp, "live", "events.csv"))],
                         ["start", "stop", "restart", "stop"])

    def test_the_guides_example(self):
        guide = os.path.join(HERE, "..", "docs", "guides", "paper-trading.md")
        if not os.path.exists(guide):
            self.skipTest("the docs aren't here")
        with open(guide, encoding="utf-8") as f:
            text = f.read().partition("```toml\n")[2].partition("```")[0]
        got = config.read(self.write(text))
        self.assertEqual(got["bars"], "follow:" + os.path.join(self.tmp, "feed.csv"))
        self.assertEqual((got["instrument"], got["calendar"]), ("EUR_USD", "FX"))

    def test_the_guides_commands_one_after_another(self):
        """Every `weir` command of the guide's shell blocks, in its order, in one folder with the files it names. A feed
        has no writer here, so what it has is taken and the command ends."""
        guide = os.path.join(HERE, "..", "docs", "guides", "paper-trading.md")
        if not os.path.exists(guide):
            self.skipTest("the docs aren't here")
        with open(guide, encoding="utf-8") as f:
            text = f.read()
        commands = [c for block in re.findall(r"```bash\n(.*?)```", text, re.S) for c in block.splitlines()
                    if c.startswith("weir ")]
        commands += ["weir run runs/shell", "weir run --config live.toml", "weir run --config live.toml --until-end"]
        self.assertGreaterEqual(len(commands), 9)
        scope = {}
        old = os.getcwd()
        self.addCleanup(os.chdir, old)
        os.chdir(self.tmp)
        for block in re.findall(r"```python\n(.*?)```", text, re.S)[:2]:  # trend.py and bars.csv
            exec(compile(block, "guide", "exec"), scope)
        self.write(text.partition("```toml\n")[2].partition("```")[0])
        scope["bars"].iloc[:400].to_csv("last_month.csv", index_label="t")  # Monday and Tuesday
        scope["bars"].iloc[400:1000].to_csv("feed.csv", index_label="t")
        for c in commands:
            args = shlex.split(c)[1:]
            if ("follow:" in c or "live.toml" in c) and "--until-end" not in c:
                args.append("--until-end")
            with self.subTest(command=c):
                code, out, err = self.weir(*args)
                self.assertEqual((code, err), (0, ""), out)

    def test_what_is_wrong_with_a_file(self):
        for text, why in (
                ("bars = 1", r"`bars` is a table"), ('barr = "1min"', r"no setting `barr`. The file's top has: strategy"),
                ('[bars]\npth = "x"', r"no setting `pth` in \[bars\]. \[bars\] has: source, path"),
                ('[brokr]\nname = "x"', r"no setting `brokr`"), ("bar = 5", "`bar` must be text in quotes, not 5"),
                ('universe = "A,B"', "must be a list of names"), ("universe = [1]", "must be a list of names"),
                ('until_end = "yes"', "must be true or false"), ("bar = ", "isn't valid TOML"),
                ('[limits]\nmax_loss = "10%"', r"`max_loss` in \[limits\] must be a number, not '10%'"),
                ("[limits]\nmax_los = 0.1", r"no setting `max_los` in \[limits\]"),
                ('send_cutoff = "6s"', "`send_cutoff` isn't built yet"),
                ('[broker]\nname = "oanda"', 'only broker so far is "paper"'),
                ('[broker]\nendpoint = "live"', "isn't built yet"), ('[bars]\nsource = "oanda"', "connectors aren't built"),
                ('[warmup]\nhistory = "60d"', "give the earlier bars as `path`"), ("skip_refused = true", "no setting"),
                ('[bars]\nsource = "follow"', "needs the feed's `path`"), ('bar = "5min"', "say what to run"),
                ('strategy = "mine.py"', "needs `--bars` and `--run`")):
            with self.subTest(text=text):
                code, _, err = self.weir("run", "--config", self.write(text))
                self.assertEqual(code, 4, err)
                self.assertRegex(err, why)
        self.assertEqual(self.weir("run", "--config", os.path.join(self.tmp, "no.toml"))[0], 4)
        self.assertEqual(self.weir("run")[0], 4)
        d = self.dir()
        self.ok(self.file, "--bars", self.bars, "--run", d)
        code, _, err = self.weir("run", "--config", os.path.join(d, "run.toml"))
        self.assertEqual(code, 4)
        self.assertIn("is the record of a run", err)


for _name in [n for n in dir(_CommandLine) if n.startswith("test_")]:
    setattr(Config, _name, None)
del _CommandLine

if __name__ == "__main__":
    unittest.main()
