"""Build the Rust engine's C ABI and copy the shared library next to the Python package.

    python scripts/build_engine.py

``setup.py`` imports :func:`build` from here, so a wheel or an sdist install
builds the engine the same way.

Environment variables:

The Cargo workspace at the repository root holds two crates: ``weir-signals``
(``engine/``, the engine and its Rust API) and ``weir-capi`` (``engine-capi/``,
the C ABI over that API). This builds ``weir-capi``, whose library keeps the
engine's historical file name (``libweir_engine.so`` and so on).

- ``CARGO_TARGET_DIR``: cargo's build directory (default ``target``).
- ``CARGO_BUILD_TARGET``: a Rust target triple to cross-compile for, e.g.
  ``x86_64-apple-darwin`` on an arm64 Mac. The library name follows the target.
"""

import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAPI_PACKAGE = "weir-capi"
DEST = os.path.join(ROOT, "python", "weir", "_lib")


def lib_name(triple: str | None = None) -> str:
    """File name of the engine library for a Rust target triple (default: this machine)."""
    if triple:
        if "windows" in triple:
            return "weir_engine.dll"
        if "apple" in triple:
            return "libweir_engine.dylib"
        return "libweir_engine.so"
    return {"win32": "weir_engine.dll", "darwin": "libweir_engine.dylib"}.get(sys.platform, "libweir_engine.so")


def target_dir() -> str:
    if os.environ.get("CARGO_TARGET_DIR"):
        return os.environ["CARGO_TARGET_DIR"]
    # The MinGW linker cannot open paths longer than Windows' MAX_PATH (260),
    # and cargo's intermediate paths add ~100 characters, so deep checkouts
    # build in a short directory under %TEMP% instead.
    if sys.platform == "win32" and len(ROOT) > 120:
        return os.path.join(tempfile.gettempdir(), "weir-target")
    return os.path.join(ROOT, "target")


def find_cargo() -> str | None:
    if shutil.which("cargo"):
        return shutil.which("cargo")
    # rustup installs here but doesn't always put it on PATH (e.g. in a fresh shell).
    home = os.path.expanduser(os.path.join("~", ".cargo", "bin"))
    return shutil.which("cargo", path=home)


def build(dest: str = DEST) -> str:
    """Run ``cargo build --release`` and copy the library into ``dest``. Returns the copied path."""
    cargo = find_cargo()
    if cargo is None:
        raise RuntimeError(
            "cargo not found: building Weir's engine needs a Rust toolchain (https://rustup.rs). "
            "To install without the engine (pure-Python reference engine, slow), set WEIR_BUILD_ENGINE=0."
        )
    target = target_dir()
    triple = os.environ.get("CARGO_BUILD_TARGET") or None
    env = dict(os.environ, CARGO_TARGET_DIR=target)
    cmd = [cargo, "build", "--release", "--locked", "--package", CAPI_PACKAGE]
    if triple:
        cmd += ["--target", triple]
    subprocess.run(cmd, cwd=ROOT, check=True, env=env)
    name = lib_name(triple)
    src = os.path.join(target, triple, "release", name) if triple else os.path.join(target, "release", name)
    os.makedirs(dest, exist_ok=True)
    out = os.path.join(dest, name)
    shutil.copy2(src, out)
    return out


def main() -> int:
    out = build()
    print(f"copied {os.path.basename(out)} -> {os.path.relpath(os.path.dirname(out), ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
