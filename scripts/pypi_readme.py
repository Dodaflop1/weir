"""The README as PyPI shows it: links that work outside the repository.

PyPI shows README.md on the project's page, but it doesn't know the repository, so
`[the guide](docs/getting-started.md)` and `<img src="docs/chart.svg">` lead nowhere there.
setup.py passes the README through here: every relative link becomes one to the same file on
GitHub, at the tag of the version being built, and so does a link to a heading, which
PyPI doesn't number. README.md itself keeps its relative links.

    python scripts/pypi_readme.py        # print it
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "Dodaflop1/weir"

_CODE = re.compile(r"(^```.*?^```[^\S\n]*$|``[^\n]+?``|`[^`\n]+`)", re.M | re.S)
_LINK = re.compile(r"(\]\()([^()\s]+)(\))")
_SRC = re.compile(r"(<img\b[^>]*?\bsrc=\")([^\"]+)(\")")
_ABSOLUTE = re.compile(r"[a-z][a-z0-9+.-]*:|//", re.I)


def _target(link: str, base: str) -> str:
    if _ABSOLUTE.match(link):
        return link
    return f"{base}/README.md{link}" if link.startswith("#") else f"{base}/{link}"


def pypi_readme(text: str, version: str) -> str:
    """``text`` with its relative links made absolute, at the tag ``v<version>``."""
    page = f"https://github.com/{REPO}/blob/v{version}"
    raw = f"https://raw.githubusercontent.com/{REPO}/v{version}"
    # A link's own text may hold code (`[`demo.py`](examples/demo.py)`), so code is set aside
    # while the links are changed, not used to split the text.
    held: list[str] = []

    def hold(m):
        held.append(m[0])
        return f"\0{len(held) - 1}\0"

    text = _CODE.sub(hold, text)
    text = _LINK.sub(lambda m: m[1] + _target(m[2], page) + m[3], text)
    text = _SRC.sub(lambda m: m[1] + _target(m[2], raw) + m[3], text)
    return re.sub("\0(\\d+)\0", lambda m: held[int(m[1])], text)


def build(version: str) -> str:
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        return pypi_readme(f.read(), version)


if __name__ == "__main__":
    import tomllib
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdout.write(build(tomllib.load(f)["project"]["version"]))
