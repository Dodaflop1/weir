"""Run the test suite against an installed Weir (a wheel or an sdist install), not the source tree.

    python scripts/run_installed_tests.py [PROJECT_DIR]

The tests put ``../python`` on ``sys.path`` so they work from a checkout. This
copies ``tests/`` (and ``case-studies/``, which ``test_orders.py`` imports) into
an empty temporary directory, where that path doesn't exist, so ``import weir``
finds the installed package. It fails unless the installed package is the one
under test and its bundled Rust engine loads.
"""

import os
import shutil
import subprocess
import sys
import tempfile


def main() -> int:
    project = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), ".."))
    with tempfile.TemporaryDirectory() as tmp:
        for d in ("tests", "case-studies"):
            shutil.copytree(os.path.join(project, d), os.path.join(tmp, d),
                            ignore=shutil.ignore_patterns("__pycache__"))
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "WEIR_ENGINE", "WEIR_ENGINE_LIB")}
        check = (
            "import os, sys, weir\n"
            "src = os.path.realpath(sys.argv[1])\n"
            "pkg = os.path.realpath(weir.__file__)\n"
            "print('weir from', pkg)\n"
            "assert not pkg.startswith(src + os.sep), f'imported the source tree, not the install: {pkg}'\n"
            "assert weir.engine() == 'rust', 'bundled engine did not load: ' + str(weir.engine_rust._load_error)\n"
        )
        subprocess.run([sys.executable, "-c", check, project], cwd=tmp, env=env, check=True)
        subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], cwd=tmp, env=env, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
