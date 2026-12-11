"""Run the test suite against an installed Weir (a wheel or an sdist install), not the source tree.

    python scripts/run_installed_tests.py [--smoke] [--serial] [PROJECT_DIR]

The tests put ``../python`` on ``sys.path`` so they work from a checkout. This
copies ``tests/`` (and ``case-studies/``, which ``test_orders.py`` imports) into
an empty temporary directory, where that path doesn't exist, so ``import weir``
finds the installed package. It fails unless the installed package is the one
under test and its bundled Rust engine loads.

The whole suite runs in parallel on every core (pytest with pytest-xdist,
``-n auto``) when both are installed, else serially with unittest. ``--serial``
forces unittest.

``--smoke`` runs the same install checks, then a single backtest on each engine
(Rust and the Python reference), which must agree, instead of the suite. CI uses it
on pull requests for a wheel whose platform already gets a full run in the same
workflow (see .github/workflows/wheels.yml).
"""

import argparse
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile

CHECK = (
    "import os, sys, weir\n"
    "src = os.path.realpath(sys.argv[1])\n"
    "pkg = os.path.realpath(weir.__file__)\n"
    "print('weir from', pkg)\n"
    "assert not pkg.startswith(src + os.sep), f'imported the source tree, not the install: {pkg}'\n"
    "assert weir.engine() == 'rust', 'bundled engine did not load: ' + str(weir.engine_rust._load_error)\n"
)

# One backtest on each engine, and live on Rust: all three must agree bit for bit.
SMOKE = (
    "import numpy as np, weir\n"
    "from weir import Price, Ratio, Volume, ema, rolling_mean, rolling_std, signal\n"
    "@signal\n"
    "def mean_rev(close: Price, vol: Volume) -> Ratio:\n"
    "    z = (close - ema(close, 20)) / rolling_std(close, 20)\n"
    "    return z.where(vol > rolling_mean(vol, 50))\n"
    "rng = np.random.default_rng(0)\n"
    "close = 100 * np.exp(np.cumsum(rng.normal(0, 1e-3, 2_000)))\n"
    "vol = rng.lognormal(5, 1, 2_000)\n"
    "rust = mean_rev.backtest(close=close, vol=vol, engine='rust')\n"
    "ref = mean_rev.backtest(close=close, vol=vol, engine='python')\n"
    "live = mean_rev.live(engine='rust')\n"
    "ticks = np.array([live.update(close=c, vol=v) for c, v in zip(close, vol)])\n"
    "assert np.isfinite(rust).sum() > 500, 'too few values to compare'\n"
    "assert np.array_equal(rust, ref, equal_nan=True), 'the Rust and Python engines disagree'\n"
    "assert np.array_equal(rust, ticks, equal_nan=True), 'backtest and live disagree'\n"
    "print('smoke: one backtest on each engine, and live, agree on', len(rust), 'ticks')\n"
)


def parallel_available() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("pytest", "xdist"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("project", nargs="?", default=os.path.join(os.path.dirname(__file__), ".."))
    ap.add_argument("--smoke", action="store_true", help="install checks and one backtest per engine, not the suite")
    ap.add_argument("--serial", action="store_true", help="run the suite with unittest on one core")
    args = ap.parse_args()
    project = os.path.abspath(args.project)
    with tempfile.TemporaryDirectory() as tmp:
        for d in ("tests", "case-studies"):
            shutil.copytree(os.path.join(project, d), os.path.join(tmp, d),
                            ignore=shutil.ignore_patterns("__pycache__"))
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "WEIR_ENGINE", "WEIR_ENGINE_LIB")}
        subprocess.run([sys.executable, "-c", CHECK, project], cwd=tmp, env=env, check=True)
        if args.smoke:
            subprocess.run([sys.executable, "-c", SMOKE], cwd=tmp, env=env, check=True)
        elif args.serial or not parallel_available():
            if not args.serial:
                print("pytest-xdist is not installed: running the suite serially with unittest", flush=True)
            subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                           cwd=tmp, env=env, check=True)
        else:
            # --dist loadscope: a test class runs on one worker, so its setUpClass runs once.
            # -p no:randomly: a fixed order even where pytest-randomly is installed.
            # --disable-warnings: hides only pytest's summary of the (many, expected) warnings.
            subprocess.run([sys.executable, "-m", "pytest", "tests", "-n", "auto", "--dist", "loadscope",
                            "-p", "no:cacheprovider", "-p", "no:randomly", "-ra", "-q", "--durations=20",
                            "--disable-warnings"],
                           cwd=tmp, env=env, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
