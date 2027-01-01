"""Build hook: compile the Rust engine into the package.

Project metadata lives in pyproject.toml. This file only makes ``build_py``
run cargo and copy the engine library into ``weir/_lib/``, and tags the wheel
``py3-none-<platform>``: the engine is loaded with ctypes, not as a CPython
extension, so one wheel per platform serves every Python version.

Set ``WEIR_BUILD_ENGINE=0`` to skip the engine (a pure-Python wheel that uses
the slow reference engine).
"""

import os
import sys
import tomllib

from setuptools import setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py
from setuptools.dist import Distribution

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "scripts"))
import build_engine  # noqa: E402
import pypi_readme  # noqa: E402

WITH_ENGINE = os.environ.get("WEIR_BUILD_ENGINE", "1") != "0"

with open(os.path.join(HERE, "pyproject.toml"), "rb") as f:
    VERSION = tomllib.load(f)["project"]["version"]


class BuildPyWithEngine(build_py):
    def run(self):
        super().run()
        if not WITH_ENGINE:
            return
        if getattr(self, "editable_mode", False):
            # Editable installs import from the source tree.
            dest = build_engine.DEST
        else:
            dest = os.path.join(self.build_lib, "weir", "_lib")
        out = build_engine.build(dest)
        print(f"bundled {os.path.basename(out)} -> {dest}")


class PlatformWheel(bdist_wheel):
    def get_tag(self):
        _, _, plat = super().get_tag()
        return ("py3", "none", plat) if WITH_ENGINE else ("py3", "none", "any")


class EngineDistribution(Distribution):
    def has_ext_modules(self):
        # Makes the wheel platform-specific and install into platlib.
        return WITH_ENGINE


setup(
    long_description=pypi_readme.build(VERSION),
    long_description_content_type="text/markdown",
    cmdclass={"build_py": BuildPyWithEngine, "bdist_wheel": PlatformWheel},
    distclass=EngineDistribution,
)
