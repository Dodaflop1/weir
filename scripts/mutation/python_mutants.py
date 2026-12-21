"""Mutation testing of the Python package with mutmut: do the tests notice a planted bug?

    python scripts/mutation/python_mutants.py <scope> [--shard K/N] [--minutes M] [--out DIR]
    python scripts/mutation/python_mutants.py merge <results.json>...     # one summary per scope

mutmut copies the code into ``mutants/`` and plants one small change at a time (``<`` for
``<=``, ``+ 1`` for ``+ 2``, ``and`` for ``or``, a constant changed, a call's argument dropped).
A mutant is *killed* when a test fails, and *survives* when every test still passes: a real
bug of that shape would go unnoticed too. Changes to the wording of messages are left out. The weekly ``mutation`` workflow
(``.github/workflows/mutation.yml``) runs every scope below and reports the survivors.

The scopes are the code where a wrong answer is silent, each with the tests written for it:

- ``checks``: the unit algebra (``units.py``) and the compile-time lookahead checks
  (``expr.py``'s ``_lookahead*``): mutants there let a unit mismatch or a lookahead through.
- ``fills``: the reference broker's fills (``engine_py.py``: ``tv_exit_fill`` and the
  ``Broker`` methods that open, close, size, price and charge a fill). Not ``Broker.step``
  or ``Broker.__init__`` (1750 mutants that mostly re-plumb arguments): too slow for the
  value they add.
- ``live``: the live path (``live.py``) and the reference stream (``engine_py.PyStream``),
  checked by the live == backtest tests.

mutmut wants the package under ``src/`` (or at the root) and imported by its own name, and
Weir's sources are under ``python/``. So this copies the repository into a staging
directory (``--stage``, default ``build/mutation/<scope>``) with ``python/weir`` moved to
``src/weir``, writes mutmut's configuration there, and runs mutmut in it; the repository
itself is not touched. ``mutmut_weir_shim.py``, next to this file, is loaded into the tests
there (see its docstring for why). Build the engine first (``python scripts/build_engine.py``): the
copy takes ``python/weir/_lib`` with it.

``--shard K/N`` runs every N-th mutant of the scope, starting at the K-th (0-based), so N
jobs share one scope. ``--minutes`` stops mutmut after that long (default: no limit) and
reports what it finished. ``--out`` gets ``summary.md`` (counts and the survivors: file,
line, and the change), ``survivors.md`` (each survivor's full diff) and ``results.json``.
Surviving mutants never make this exit non-zero; a broken setup (mutmut's clean run
fails) does.
"""

import argparse
import fnmatch
import json
import os
import shutil
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Fill methods of the reference broker (engine_py.Broker): where an order becomes a position.
_FILLS = ["_open", "_close", "_base_exit", "_fill_bar_decide", "_fill_bar_exits", "_rest_fill", "_adverse",
          "_impact", "_impact_price", "_entry_stop", "_trail_level", "_post_fill", "_size_units", "_size",
          "_comm", "_reached", "_flat_close", "_level", "_tighter", "_trailed"]

SCOPES = {
    "checks": {
        "files": ["units.py", "expr.py"],
        "mutants": ["weir.units.*", "weir.expr.x__lookahead*"],
        "tests": ["tests/test_compiler.py", "tests/test_operators.py", "tests/test_diagnostic_messages.py",
                  "tests/test_kernels.py", "tests/test_sessions.py", "tests/test_time.py", "tests/test_adjusted.py",
                  "tests/test_scan.py"],
    },
    "fills": {
        "files": ["engine_py.py"],
        "mutants": ["weir.engine_py.x_tv_exit_fill__*"] + [f"weir.engine_py.xǁBrokerǁ{m}__*" for m in _FILLS],
        # the order tests, and each broker feature's tests that run the reference engine
        "tests": ["tests/test_orders.py", "tests/test_ticked_orders.py", "tests/test_two_exits.py",
                  "tests/test_trade_management.py", "tests/test_entry_orders.py", "tests/test_capacity.py",
                  "tests/test_percent_costs.py", "tests/test_margin.py", "tests/test_cost_series.py"],
    },
    "live": {
        "files": ["live.py", "engine_py.py"],
        "mutants": ["weir.live.*", "weir.engine_py.xǁPyStreamǁ*"],
        "tests": ["tests/test_live_fast_paths.py", "tests/test_guarantees.py", "tests/test_events_live.py",
                  "tests/test_live_panel.py", "tests/test_portfolio_live.py"],
    },
}

# What the staging copy leaves out: build output, VCS data, and the package (moved to src/).
_SKIP = {".git", "target", "build", "dist", "mutants", "python", ".venv"}


def _status(code) -> str:
    """mutmut's name for a mutant's exit code (its own table, so the two never disagree)."""
    if code is None:
        return "not checked"
    from mutmut.stats import status_by_exit_code
    return status_by_exit_code[code]


def _toml_list(items) -> str:
    return "[" + ", ".join(json.dumps(i) for i in items) + "]"


def stage(scope: dict, where: str) -> None:
    """Copy the repository to ``where`` with the package under ``src/`` and mutmut's configuration."""
    if os.path.exists(where):
        shutil.rmtree(where)
    os.makedirs(where)
    for name in os.listdir(ROOT):
        if name in _SKIP:
            continue
        src = os.path.join(ROOT, name)
        if os.path.isdir(src):
            shutil.copytree(src, os.path.join(where, name),
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "_build", "target"))
        elif name != "pyproject.toml":
            shutil.copy2(src, os.path.join(where, name))
    shutil.copytree(os.path.join(ROOT, "python", "weir"), os.path.join(where, "src", "weir"),
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    lib = os.path.join(where, "src", "weir", "_lib")
    if not (os.path.isdir(lib) and os.listdir(lib)):
        print("note: python/weir/_lib is empty, so the tests run on the Python engine only "
              "(python scripts/build_engine.py builds the Rust one)", file=sys.stderr)
    shutil.copy2(os.path.join(ROOT, "scripts", "mutation", "mutmut_weir_shim.py"), os.path.join(where, "src"))
    copied = sorted(n for n in os.listdir(where) if n not in ("src", "tests"))
    with open(os.path.join(where, "pyproject.toml"), "w", encoding="utf-8") as f:
        f.write("# written by scripts/mutation/python_mutants.py\n[tool.mutmut]\n")
        f.write(f"source_paths = {_toml_list('src/weir/' + p for p in scope['files'])}\n")
        f.write(f"also_copy = {_toml_list(['src/weir', 'src/mutmut_weir_shim.py'] + copied)}\n")
        f.write('pytest_add_cli_args = ["-p", "no:cacheprovider", "-p", "no:xdist", "-p", "mutmut_weir_shim"]\n')
        # the wording of messages is not what these scopes test: no "XXtextXX", no case changes
        f.write('disable_mutation_types = ["string.wrap", "string.lower", "string.upper"]\n')
        f.write(f"pytest_add_cli_args_test_selection = {_toml_list(scope['tests'])}\n")


def _metas(where: str) -> dict:
    """mutmut's per-file results: mutant name -> (status, line, file)."""
    out = {}
    base = os.path.join(where, "mutants")
    for dirpath, _, files in os.walk(os.path.join(base, "src")):
        for name in files:
            if not name.endswith(".py.meta"):
                continue
            with open(os.path.join(dirpath, name), encoding="utf-8") as f:
                meta = json.load(f)
            rel = os.path.relpath(os.path.join(dirpath, name[:-5]), base)
            path = "python/" + rel[len("src/"):]
            spans = meta.get("source_span_by_key", {})
            for key, code in meta["exit_code_by_key"].items():
                span = spans.get(key)
                out[key] = {"status": _status(code),
                            "file": path, "line": span[0] if span else None,
                            "seconds": round(meta.get("durations_by_key", {}).get(key, 0.0), 1)}
    return out


def _in_scope(names, patterns) -> list:
    return sorted(n for n in names if any(fnmatch.fnmatchcase(n, p) for p in patterns))


def _diff(where: str, key: str) -> str:
    r = subprocess.run(["mutmut", "show", key], cwd=where, capture_output=True, text=True)
    lines = r.stdout.splitlines()
    # drop mutmut's header lines; keep the unified diff
    while lines and not lines[0].startswith("---"):
        lines.pop(0)
    return "\n".join(lines)


def _change(diff: str) -> str:
    """The one-line gist of a mutant's diff: its removed and added lines."""
    minus = [ln[1:].strip() for ln in diff.splitlines() if ln.startswith("-") and not ln.startswith("---")]
    plus = [ln[1:].strip() for ln in diff.splitlines() if ln.startswith("+") and not ln.startswith("+++")]
    if not minus and not plus:
        return "(see survivors.md)"
    gist = f"`{' / '.join(minus)[:110]}` → `{' / '.join(plus)[:110]}`"
    return gist.replace("|", "\\|")


def run(scope_name: str, shard: str, minutes: float | None, where: str, out: str, children: int) -> int:
    scope = SCOPES[scope_name]
    stage(scope, where)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("WEIR_ENGINE", None)
    # Pass 1: generate the mutants and record which tests reach which function (a pattern
    # that matches no mutant runs nothing else), so that the scope can be listed and sharded.
    first = subprocess.run(["mutmut", "run", "weir.none_matches_this"], cwd=where, env=env,
                           capture_output=True, text=True)
    said = first.stdout + first.stderr
    if first.returncode != 0 and "nothing matches" not in said:   # (that is the pattern's doing: fine)
        print(said[-6000:], file=sys.stderr)
        print(f"mutmut could not start (exit {first.returncode}): see its output above", file=sys.stderr)
        return 1
    names = _in_scope(_metas(where), scope["mutants"])
    k, n = (int(x) for x in shard.split("/"))
    mine = names[k::n]
    print(f"{scope_name}: {len(names)} mutants in scope, shard {k}/{n} runs {len(mine)}", flush=True)
    started = time.time()
    stopped = False
    if mine:
        # mutmut takes the names on its command line; chunks keep each command short
        chunk = 400
        for i in range(0, len(mine), chunk):
            left = None if minutes is None else minutes * 60 - (time.time() - started)
            if left is not None and left <= 0:
                stopped = True
                break
            p = subprocess.Popen(["mutmut", "run", "--max-children", str(children)] + mine[i:i + chunk],
                                 cwd=where, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 start_new_session=True)
            try:
                _, err = p.communicate(timeout=left)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGINT)
                try:
                    p.communicate(timeout=120)
                except subprocess.TimeoutExpired:
                    os.killpg(p.pid, signal.SIGKILL)
                    p.communicate()
                stopped = True
                break
            if p.returncode not in (0, None):
                print((err or "")[-6000:], file=sys.stderr)
                print(f"mutmut failed (exit {p.returncode}): see its output above", file=sys.stderr)
                return 1
    results = _metas(where)
    if mine and not stopped and all(results.get(m, {}).get("status") == "not checked" for m in mine):
        print("mutmut checked none of the mutants", file=sys.stderr)
        return 1
    report(scope_name, shard, where, out, {m: results[m] for m in mine if m in results}, stopped,
           time.time() - started)
    return 0


def report(scope_name, shard, where, out, results, stopped, seconds) -> None:
    os.makedirs(out, exist_ok=True)
    counts = {}
    for r in results.values():
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    survivors = sorted((k for k, r in results.items() if r["status"] == "survived"),
                       key=lambda k: (results[k]["file"], results[k]["line"] or 0, k))
    diffs = {k: _diff(where, k) for k in survivors}
    for k in survivors:
        results[k]["diff"] = diffs[k]
    with open(os.path.join(out, "results.json"), "w", encoding="utf-8") as f:
        json.dump({"scope": scope_name, "shard": shard, "stopped_early": stopped, "seconds": round(seconds),
                   "counts": counts, "mutants": results}, f, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "survivors.md"), "w", encoding="utf-8") as f:
        f.write(f"# Surviving mutants: Python, scope `{scope_name}`, shard {shard}\n\n")
        for k in survivors:
            r = results[k]
            f.write(f"## {r['file']}:{r['line']} ({k})\n\n```diff\n{diffs[k]}\n```\n\n")
    text = summary(f"Python mutants: `{scope_name}`, shard {shard}", results, stopped, seconds)
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text, end="")


def summary(title, results, stopped=False, seconds=0.0) -> str:
    """Markdown: the counts, then one row per surviving mutant (file, line, function, change)."""
    counts = {}
    for r in results.values():
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    tried = sum(v for s, v in counts.items() if s not in ("not checked", "no tests", "skipped"))
    lines = [f"### {title}", ""]
    if stopped:
        lines += [f"Stopped at the time limit after {seconds / 60:.0f} minutes: "
                  f"{counts.get('not checked', 0)} mutants were not checked.", ""]
    lines += ["| tried | killed | survived | timed out | no tests reach it | not checked |",
              "|---:|---:|---:|---:|---:|---:|",
              f"| {tried} | {counts.get('killed', 0)} | {counts.get('survived', 0)} | {counts.get('timeout', 0)} "
              f"| {counts.get('no tests', 0)} | {counts.get('not checked', 0)} |", ""]
    other = {s: v for s, v in counts.items()
             if s not in ("killed", "survived", "timeout", "no tests", "not checked")}
    if other:
        lines += ["Other outcomes: " + ", ".join(f"{s}: {v}" for s, v in sorted(other.items())), ""]
    survivors = sorted((k for k, r in results.items() if r["status"] == "survived"),
                       key=lambda k: (results[k]["file"], results[k]["line"] or 0, k))
    if survivors:
        lines += ["| where | function | change |", "|---|---|---|"]
        for k in survivors:
            r = results[k]
            func = k.split(".")[-1].split("__mutmut_")[0].replace("xǁ", "").replace("ǁ", ".")
            if func.startswith("x_"):
                func = func[2:]
            lines.append(f"| `{r['file']}:{r['line']}` | `{func}` | {_change(r.get('diff', ''))} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def merge(paths) -> int:
    """Print one summary per scope from the shards' ``results.json`` files."""
    by_scope, stopped = {}, {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            data = json.load(f)
        by_scope.setdefault(data["scope"], {}).update(data["mutants"])
        stopped[data["scope"]] = stopped.get(data["scope"], False) or data.get("stopped_early", False)
    for scope in sorted(by_scope):
        note = " (a shard stopped at its time limit)" if stopped[scope] else ""
        sys.stdout.write(summary(f"Python mutants: `{scope}`, all shards{note}", by_scope[scope]))
        sys.stdout.write("\n")
    return 0


def main() -> int:
    if sys.argv[1:2] == ["merge"]:
        return merge(sys.argv[2:])
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scope", choices=sorted(SCOPES))
    ap.add_argument("--shard", default="0/1", help="K/N: run every N-th mutant from the K-th (default 0/1)")
    ap.add_argument("--minutes", type=float, default=None, help="stop mutmut after this long and report")
    ap.add_argument("--children", type=int, default=os.cpu_count() or 2, help="mutants tested at once")
    ap.add_argument("--stage", default=None, help="staging directory (default build/mutation/<scope>)")
    ap.add_argument("--out", default=None, help="report directory (default build/mutation/<scope>-report)")
    a = ap.parse_args()
    where = os.path.abspath(a.stage or os.path.join(ROOT, "build", "mutation", a.scope))
    out = os.path.abspath(a.out or os.path.join(ROOT, "build", "mutation", f"{a.scope}-report"))
    return run(a.scope, a.shard, a.minutes, where, out, a.children)


if __name__ == "__main__":
    sys.exit(main())
