"""Save a release's fixtures with its wheel from PyPI (design 0042, §4), for every later version to reproduce.

    python scripts/release_fixtures.py 0.9.0            # writes tests/release/0.9.0/
    python scripts/release_fixtures.py 0.9.0 --out DIR  # somewhere else, to look at first

Downloads ``weir-signals==VERSION`` from PyPI into an empty virtual environment (never this checkout) and runs the
programs of ``tests/release/programs.py`` with it, on both engines, which must agree. It saves, for each program, the
saved file, its data and outputs, and a snapshot taken part of the way through, and refuses to write over a release
that already has its fixtures. Run it once, after the release is on PyPI: the files are never edited or made again
(``tests/release/README.md``).
"""

import argparse
import hashlib
import os
import platform
import re
import subprocess
import sys
import tempfile
import venv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASES = os.path.join(ROOT, "tests", "release")
PYPI = "https://pypi.org/simple"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("version", help="the published version, such as 0.9.0")
    ap.add_argument("--out", help="the directory to create (default: tests/release/VERSION)")
    ap.add_argument("--programs", default=os.path.join(RELEASES, "programs.py"), help=argparse.SUPPRESS)
    ap.add_argument("--in-wheel", help=argparse.SUPPRESS)  # the second step, run by the wheel's own Python
    args = ap.parse_args()
    if not re.fullmatch(r"\d+\.\d+\.\d+", args.version):
        ap.error(f"a published version is three numbers, such as 0.9.0, not {args.version!r}")
    out = os.path.abspath(args.out or os.path.join(RELEASES, args.version))
    if args.in_wheel:
        return save(args.version, args.programs, out, args.in_wheel)
    if os.path.exists(out):
        sys.exit(f"{out} exists: a release's fixtures are saved once and never written again")
    with tempfile.TemporaryDirectory() as tmp:
        pip = [sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check"]
        got = subprocess.run([*pip, "download", "--quiet", "--no-deps", "--only-binary", ":all:", "--index-url", PYPI,
                              "--dest", os.path.join(tmp, "wheel"), f"weir-signals=={args.version}"])
        if got.returncode:
            sys.exit(f"no wheel of weir-signals {args.version} for this machine could be downloaded from PyPI (pip's "
                     "message is above): is the version published?")
        name, = os.listdir(os.path.join(tmp, "wheel"))
        wheel = os.path.join(tmp, "wheel", name)
        env = os.path.join(tmp, "env")
        venv.create(env, with_pip=False)
        python = os.path.join(env, "Scripts" if os.name == "nt" else "bin", "python")
        installed = subprocess.run([*pip, "--python", python, "install", "--quiet", "--index-url", PYPI, wheel])
        if installed.returncode:
            sys.exit("the wheel could not be installed (pip's message is above)")
        # -I: neither this checkout nor PYTHONPATH can stand in for the wheel
        clean = {k: v for k, v in os.environ.items() if not k.startswith("WEIR_")}
        ran = subprocess.run([python, "-I", os.path.abspath(__file__), args.version, "--out", out,
                        "--programs", os.path.abspath(args.programs), "--in-wheel", wheel], cwd=tmp, env=clean)
        if ran.returncode:
            sys.exit(ran.returncode)
    print(f"saved {out}")


def save(version, programs, out, wheel) -> None:
    sys.path.insert(0, RELEASES)
    import fixtures
    import numpy
    import pandas
    import weir
    if weir.__version__ != version or not os.path.realpath(weir.__file__).startswith(os.path.realpath(sys.prefix)):
        sys.exit(f"this isn't the {version} wheel: weir {weir.__version__} from {weir.__file__}")
    with open(wheel, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    fixtures.record(programs, out, {"version": version, "wheel": os.path.basename(wheel), "wheel_sha256": digest,
                                    "python": platform.python_version(), "numpy": numpy.__version__,
                                    "pandas": pandas.__version__})


if __name__ == "__main__":
    main()
