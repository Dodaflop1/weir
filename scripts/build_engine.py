"""Build the Rust engine and copy the shared library next to the Python package.

    python scripts/build_engine.py
"""

import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "engine")
DEST = os.path.join(ROOT, "python", "weir", "_lib")
NAME = {"win32": "weir_engine.dll", "darwin": "libweir_engine.dylib"}.get(sys.platform, "libweir_engine.so")


def target_dir() -> str:
    if os.environ.get("CARGO_TARGET_DIR"):
        return os.environ["CARGO_TARGET_DIR"]
    # The MinGW linker cannot open paths longer than Windows' MAX_PATH (260),
    # and cargo's intermediate paths add ~100 characters, so deep checkouts
    # build in a short directory under %TEMP% instead.
    if sys.platform == "win32" and len(ENGINE) > 120:
        return os.path.join(tempfile.gettempdir(), "weir-target")
    return os.path.join(ENGINE, "target")


def main() -> int:
    cargo = shutil.which("cargo") or os.path.expanduser(os.path.join("~", ".cargo", "bin", "cargo"))
    target = target_dir()
    env = dict(os.environ, CARGO_TARGET_DIR=target)
    subprocess.run([cargo, "build", "--release"], cwd=ENGINE, check=True, env=env)
    src = os.path.join(target, "release", NAME)
    os.makedirs(DEST, exist_ok=True)
    shutil.copy2(src, os.path.join(DEST, NAME))
    print(f"copied {NAME} -> {os.path.relpath(DEST, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
