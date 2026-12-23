"""Settings the published site adds to a tree's own ``docs/conf.py`` (design 0035, phase 4).

``scripts/build_site.py`` builds each tree with ``sphinx -c`` pointing here. The
tree may be a release's tag, older than this file, so nothing here relies on the
tree having it: its own ``conf.py`` runs first, then the site's address, the
version label and the link to the other version are added. The script passes:

* ``WEIR_SITE_CONF``: the tree's ``docs/conf.py``;
* ``WEIR_SITE_KIND``: ``release`` (the site's root) or ``dev`` (``/dev/``);
* ``WEIR_SITE_RELEASE``: the release at the root, e.g. ``0.9.0``.
"""

import os

_here = os.path.dirname(os.path.abspath(__file__))
_tree_conf = os.environ["WEIR_SITE_CONF"]
_kind = os.environ["WEIR_SITE_KIND"]
_latest = os.environ["WEIR_SITE_RELEASE"]

__file__ = _tree_conf  # the tree's conf.py finds its extension and its version from its own path
with open(_tree_conf, encoding="utf-8") as _f:
    exec(compile(_f.read(), _tree_conf, "exec"))

# Both trees name the release's page as the one search engines should list. The script
# corrects the pages that only /dev/ has.
html_baseurl = "https://dodaflop1.github.io/weir/"
templates_path = [os.path.join(_here, "_templates")]
html_context = {"weir_kind": _kind, "weir_latest": _latest}
html_theme_options = dict(html_theme_options, footer_start=["copyright", "weir-version"],
                          header_links_before_dropdown=4)  # with all six, the header takes two rows on a laptop
if _kind == "dev":
    # main still says the last release's number, so it is named, not numbered.
    version = release = "main"
    html_title = "Weir (unreleased)"
    html_theme_options["announcement"] = (
        "These pages describe <strong>unreleased</strong> code on Weir's <code>main</code> branch. "
        f'<a href="/weir/">Read the docs for {_latest}, the latest release</a>.')
else:
    html_title = f"Weir {_latest}"

_tree_setup = globals().get("setup")
_demo = ('<p><strong>Try it in your browser:</strong> <a href="/weir/lookahead-replay/">the lookahead replay demo</a>. '
         "Pick a cutoff and watch which past decisions change.</p>\n")


def _link_demo(app, pagename, templatename, context, doctree):
    """The home page links to the demo after its opening, before its first section."""
    if pagename == "index":
        start = context["body"].index("<section", context["body"].index("<section") + 1)
        context["body"] = context["body"][:start] + _demo + context["body"][start:]


def _unsearched(app, doctree):
    """Search leaves out the design documents and audits: they are long, and came before every guide."""
    name = app.env.docname
    if name.startswith(("design/", "audit-")):
        app.env.metadata[name]["nosearch"] = "true"


def setup(app):
    if _tree_setup:
        _tree_setup(app)
    app.connect("doctree-read", _unsearched)
    app.connect("html-page-context", _link_demo)
