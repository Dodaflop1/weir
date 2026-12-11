"""Repository files on the docs site (design 0035, D3 and D5).

The site shows files that live outside ``docs/`` without copying them:

* ``{readme-section}`` shows one part of the README, cut at its headings, so a
  guide page and the README hold the same text once. Its argument is the
  heading the part starts at; it runs to the next heading of the same or a
  higher level, or to the heading named by ``:end-before:``. ``:heading-level:``
  says which level the first heading gets on the page (default 1, the title).
  A heading that is reworded or removed fails the build, naming the heading.
* MyST's ``{include}`` shows a whole file (a case study's README, CONTRIBUTING).

Links in those files, and in the pages built in place under ``docs/``, are
written for GitHub: relative to the file they are in. They are rewritten as the
text is read:

* a link to a file the site shows becomes a link to its page, and a link to a
  heading in it a link to that heading (``README.md#benchmarks`` goes to
  whichever page holds the README's Benchmarks section);
* a link to another file under ``docs/`` stays on the site;
* any other file or directory of the repository becomes a GitHub URL at the
  commit built;
* a link to a file that doesn't exist is left alone, so the build fails on it.

The Sphinx source directory is a directory of the repository (``docs/``); the
repository is its parent. Everything that rewrites text is a plain function,
tested without Sphinx in ``tests/test_docs.py``; ``setup()`` connects them.
"""

from __future__ import annotations

import os
import posixpath
import re
import subprocess

REPO_URL = "https://github.com/Dodaflop1/weir"
README = "README.md"

FENCE = re.compile(r"^\s*(`{3,}|~{3,})")
HEADING = re.compile(r"^(#{1,6})[ \t]+(.*?)(?:[ \t]+#+)?[ \t]*$")
# [text](target "title") and ![alt](target). The text may hold one level of brackets.
LINK = re.compile(r"(!?)(\[(?:[^\[\]]|\[[^\[\]]*\])*\])\(([^()\s]+)((?:\s+\"[^\"]*\")?)\)")
IMG_SRC = re.compile(r'(<img\b[^>]*?\bsrc=")([^"]+)(")')
SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
DIRECTIVE = re.compile(r"^\s*(?:`{3,}|~{3,}|:{3,})\{(include|readme-section)\}[ \t]*(.*?)\s*$")
OPTION = re.compile(r"^\s*:([\w-]+):\s*(.*?)\s*$")
_SLUG_CLEAN = re.compile(r"[^\w一-鿿\- ]")


def github_slug(title: str) -> str:
    """GitHub's anchor for a heading (MyST's "github" preset, which conf.py also uses)."""
    return _SLUG_CLEAN.sub("", title.lower().replace(" ", "-"))


def label(path: str, slug: str = "") -> str:
    """The Sphinx label for a shown file (its page), or for one of its headings."""
    return f"repo:{path}" + (f":{slug}" if slug else "")


def code_mask(lines: list[str]) -> list[bool]:
    """For each line, whether it is inside (or delimits) a fenced block."""
    mask, fence = [], None
    for line in lines:
        m = FENCE.match(line)
        if fence is None:
            fence = m.group(1) if m else None
            mask.append(bool(m))
        else:
            mask.append(True)
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) \
                    and not line.strip()[len(m.group(1)):]:
                fence = None
    return mask


def headings(lines: list[str]) -> list[tuple[int, int, str]]:
    """(line index, level, text) of each Markdown heading outside fenced blocks."""
    out = []
    for i, (line, code) in enumerate(zip(lines, code_mask(lines))):
        m = None if code else HEADING.match(line)
        if m:
            out.append((i, len(m.group(1)), m.group(2)))
    return out


def readme_section(lines: list[str], heading: str, end_before: str | None = None,
                   level: int = 1) -> tuple[int, list[str]]:
    """The part of a Markdown file from ``heading`` (exactly its text), with headings moved.

    The part ends before the next heading of the same or a higher level, or
    before the heading ``end_before`` when given. The first heading is moved to
    ``level`` and every heading in the part by the same amount. Returns the
    0-based index of the first line and the part's lines. Raises ``ValueError``,
    naming the heading, when the file has no such heading or more than one.
    """
    found = headings(lines)
    starts = [(i, lvl) for i, lvl, text in found if text == heading]
    if len(starts) != 1:
        raise ValueError(f"{README} has {len(starts)} headings {heading!r}, not 1")
    start, start_level = starts[0]
    after = [(i, lvl, text) for i, lvl, text in found if i > start]
    if end_before is not None:
        ends = [i for i, _, text in after if text == end_before]
        if not ends:
            raise ValueError(f"{README} has no heading {end_before!r} after {heading!r}")
        end = ends[0]
    else:
        end = next((i for i, lvl, _ in after if lvl <= start_level), len(lines))
    shift = level - start_level
    part = lines[start:end]
    for i, lvl, text in found:
        if start <= i < end:
            if not 1 <= lvl + shift <= 6:
                raise ValueError(f"heading {text!r} would move to level {lvl + shift}")
            part[i - start] = "#" * (lvl + shift) + " " + text
    return start, part


def directives_in(site_dir: str) -> list[tuple[str, str, str, dict[str, str]]]:
    """Each ``{include}`` and ``{readme-section}`` in the site's pages.

    (page path relative to ``site_dir``, directive name, argument, options).
    """
    found = []
    for dirpath, dirnames, filenames in os.walk(site_dir):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(("_", ".")))
        for name in sorted(filenames):
            if not name.endswith(".md"):
                continue
            page = os.path.relpath(os.path.join(dirpath, name), site_dir).replace(os.sep, "/")
            with open(os.path.join(dirpath, name), encoding="utf-8") as f:
                lines = f.read().split("\n")
            for n, line in enumerate(lines):
                m = DIRECTIVE.match(line)
                if not m:
                    continue
                options = {}
                for opt in lines[n + 1:]:
                    o = OPTION.match(opt)
                    if not o:
                        break
                    options[o.group(1)] = o.group(2)
                found.append((page, m.group(1), m.group(2), options))
    return found


def shown_files(site_dir: str) -> set[str]:
    """The repository files the site's pages show, as paths relative to the repository."""
    root = os.path.dirname(os.path.abspath(site_dir))
    shown = set()
    for page, name, arg, _ in directives_in(site_dir):
        if name == "readme-section":
            shown.add(README)
        else:
            full = os.path.normpath(os.path.join(site_dir, posixpath.dirname(page), arg))
            shown.add(os.path.relpath(full, root).replace(os.sep, "/"))
    return shown


class Links:
    """Rewrites the links in a file's text for the site (see the module docstring).

    ``root`` is the repository; ``site_dir`` the Sphinx source directory in it
    (``"docs"``); ``shown`` the repository paths the site shows by including
    them; ``ref`` the commit or tag that GitHub URLs point at.
    """

    def __init__(self, root: str, site_dir: str, shown: set[str], ref: str):
        self.root, self.site_dir, self.shown, self.ref = root, site_dir, shown, ref

    def target(self, target: str, path: str, image: bool = False) -> str:
        """Where a link written in the file at ``path`` should point on the site."""
        if SCHEME.match(target) or target.startswith("/"):
            return target
        file, _, anchor = target.partition("#")
        if not file:  # a heading in the same file
            return "#" + label(path, anchor) if path in self.shown else target
        resolved = posixpath.normpath(posixpath.join(posixpath.dirname(path), file))
        full = os.path.join(self.root, resolved)
        if resolved.startswith("..") or not os.path.exists(full):
            return target  # outside the repository, or broken: Sphinx reports it
        if os.path.isdir(full) and posixpath.join(resolved, README) in self.shown:
            resolved = posixpath.join(resolved, README)
        if resolved in self.shown:
            return "#" + label(resolved, anchor)
        hash_anchor = f"#{anchor}" if anchor else ""
        if resolved.startswith(self.site_dir + "/") and os.path.isfile(full):
            return "/" + resolved[len(self.site_dir) + 1:] + hash_anchor
        kind = "raw" if image else "tree" if os.path.isdir(full) else "blob"
        return f"{REPO_URL}/{kind}/{self.ref}/{resolved}{hash_anchor}"

    def rewrite(self, lines: list[str], path: str, at_start: bool) -> list[str]:
        """The lines with their links rewritten; a shown file's headings also get labels.

        ``path`` is the file's path in the repository. ``at_start`` says the
        lines begin at the top of the file, where the file's own label goes.
        """
        def link(m: re.Match) -> str:
            return f"{m[1]}{m[2]}({self.target(m[3], path, bool(m[1]))}{m[4]})"

        def img(m: re.Match) -> str:
            return f"{m[1]}{self.target(m[2], path, True)}{m[3]}"

        shown = path in self.shown
        out = [f"({label(path)})=", ""] if shown and at_start else []
        for line, code in zip(lines, code_mask(lines)):
            if code:
                out.append(line)
                continue
            heading = HEADING.match(line)
            if heading and shown:
                out.append(f"({label(path, github_slug(heading[2]))})=")
            out.append(IMG_SRC.sub(img, LINK.sub(link, line)))
        return out


def git_ref(root: str) -> str:
    """The commit GitHub URLs point at: $WEIR_DOCS_REF, else the checkout's HEAD, else main."""
    if os.environ.get("WEIR_DOCS_REF"):
        return os.environ["WEIR_DOCS_REF"]
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "main"


def setup(app):
    from docutils.parsers.rst import directives
    from sphinx.util.docutils import SphinxDirective

    root = os.path.dirname(os.path.abspath(app.srcdir))
    site_dir = os.path.basename(os.path.abspath(app.srcdir))
    state = {}

    def links() -> Links:
        if "links" not in state:
            state["links"] = Links(root, site_dir, shown_files(app.srcdir), git_ref(root))
        return state["links"]

    def rewrite_file(docs_relative, content: list[str]) -> None:
        path = posixpath.normpath(posixpath.join(site_dir, str(docs_relative).replace(os.sep, "/")))
        content[0] = "\n".join(links().rewrite(content[0].split("\n"), path, at_start=True))

    def source_read(app, docname, source):
        rewrite_file(app.env.doc2path(docname, base=False), source)

    def include_read(app, relative_path, parent_docname, content):
        rewrite_file(relative_path, content)

    class ReadmeSection(SphinxDirective):
        required_arguments = 1
        final_argument_whitespace = True
        option_spec = {"end-before": directives.unchanged_required,
                       "heading-level": directives.positive_int}

        def run(self):
            readme = os.path.join(root, README)
            self.env.note_dependency(readme)
            with open(readme, encoding="utf-8") as f:
                lines = f.read().split("\n")
            try:
                start, part = readme_section(lines, self.arguments[0], self.options.get("end-before"),
                                             self.options.get("heading-level", 1))
            except ValueError as e:
                raise self.error(f"readme-section: {e}") from e
            text = "\n".join(links().rewrite(part, README, at_start=start == 0))
            renderer = self.state._renderer  # MyST renders the part, as its {include} does
            source = renderer.document["source"]
            try:
                renderer.document["source"] = readme
                renderer.nested_render_text(text, start)
            finally:
                renderer.document["source"] = source
            return []

    app.connect("source-read", source_read)
    app.connect("include-read", include_read)
    app.add_directive("readme-section", ReadmeSection)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
