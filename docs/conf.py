"""Sphinx configuration for Weir's docs site (design 0035).

Build with ``python -m sphinx -W --keep-going -b html docs docs/_build/html``
after ``pip install -r docs/requirements.txt``. Warnings are errors.
"""

import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "_ext"))

with open(os.path.join(HERE, "..", "python", "weir", "__init__.py"), encoding="utf-8") as f:
    release = re.search(r'^__version__ = "([^"]+)"', f.read(), re.M).group(1)

project = "Weir"
author = "Luca Bonnici"
copyright = "Luca Bonnici"
version = release

extensions = ["myst_parser", "repo_links"]
source_suffix = {".md": "markdown"}
root_doc = "index"
exclude_patterns = ["_build", "_ext", "requirements.txt", "**/.*"]

myst_enable_extensions = ["html_image"]
# Anchors on every heading, spelled as GitHub spells them, so the links the
# documents already use for GitHub (`file.md#some-heading`) work on the site.
myst_heading_anchors = 6
myst_heading_slug_func = "github"

html_theme = "pydata_sphinx_theme"
html_title = f"Weir {release}"
html_theme_options = {
    "github_url": "https://github.com/Dodaflop1/weir",
    "navigation_with_keys": False,
}
html_show_sourcelink = False
html_copy_source = False


def setup(app):
    # Design 0033's examples are Pine Script, which Pygments doesn't know: show them as text.
    from pygments.lexers.special import TextLexer
    app.add_lexer("pine", TextLexer)
