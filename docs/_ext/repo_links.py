"""Repository files on the docs site (design 0035, D3 and D5).

The site shows files that live outside ``docs/`` without copying them:

* ``{readme-section}`` shows one part of the README, cut at its headings, so a
  guide page and the README hold the same text once. Its argument is the
  heading the part starts at; it runs to the next heading of the same or a
  higher level, or to the heading named by ``:end-before:``. ``:heading-level:``
  says which level the first heading gets on the page (default 1, the title).
  A heading that is reworded or removed fails the build, naming the heading.
* ``{file-section}`` does the same for another Markdown file of the repository,
  named by ``:file:`` (relative to the repository): the tutorial's pages show
  ``docs/getting-started.md`` by chapters (design 0035, phase 2). ``:to-end:``
  runs a part to the end of the file.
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
DIRECTIVE = re.compile(r"^\s*(?:`{3,}|~{3,})\{(include|readme-section|file-section)\}[ \t]*(.*?)\s*$")
SECTIONS = ("readme-section", "file-section")
CODE_SPAN = re.compile(r"(`+)(.+?)(?<!`)\1(?!`)")
OPTION = re.compile(r"^\s*:([\w-]+):\s*(.*?)\s*$")
_SLUG_CLEAN = re.compile(r"[^\w一-鿿\- ]")


def github_slug(title: str) -> str:
    """GitHub's anchor for a heading's text (MyST's "github" preset, which conf.py also uses)."""
    return _SLUG_CLEAN.sub("", title.lower().replace(" ", "-"))


def _plain(markdown: str) -> str:
    markdown = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", markdown)       # images: not part of the text
    markdown = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", markdown)   # links: their text
    markdown = re.sub(r"<[^>]+>", "", markdown)                      # inline HTML
    return re.sub(r"(?<!\w)_+|_+(?!\w)", "", markdown)              # _emphasis_, not snake_case


def heading_text(markdown: str) -> str:
    """A heading's text as rendered: no link, image, HTML or emphasis syntax; code spans' contents kept."""
    out, pos = [], 0
    for m in CODE_SPAN.finditer(markdown):
        out += [_plain(markdown[pos:m.start()]), m[2]]
        pos = m.end()
    return "".join(out + [_plain(markdown[pos:])])


def heading_slugs(lines: list[str]) -> dict[int, str]:
    """GitHub's anchor for each heading of a file, by line index.

    A repeated anchor gets ``-1``, ``-2``, ... in order, skipping any already
    taken (by a heading like "Usage 1"), as GitHub numbers them.
    """
    seen, slugs = {}, {}
    for i, _, text in headings(lines):
        base = slug = github_slug(heading_text(text))
        while slug in seen:
            seen[base] += 1
            slug = f"{base}-{seen[base]}"
        seen[slug] = 0
        slugs[i] = slug
    return slugs


def label(path: str, slug: str = "") -> str:
    """The Sphinx label for a shown file (its page), or for one of its headings."""
    return f"repo:{path}" + (f":{slug}" if slug else "")


def fences(lines: list[str]) -> list[tuple[int, int]]:
    """(opening line, closing line) of each fenced block that isn't inside another."""
    out, fence, first = [], None, 0
    for i, line in enumerate(lines):
        m = FENCE.match(line)
        if fence is None:
            if m:
                fence, first = m.group(1), i
        elif m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) \
                and not line.strip()[len(m.group(1)):]:
            out.append((first, i))
            fence = None
    if fence is not None:
        out.append((first, len(lines) - 1))  # unclosed: runs to the end, as in CommonMark
    return out


def code_mask(lines: list[str]) -> list[bool]:
    """For each line, whether it is inside (or delimits) a fenced block."""
    mask = [False] * len(lines)
    for first, last in fences(lines):
        mask[first:last + 1] = [True] * (last + 1 - first)
    return mask


def code_spans(line: str) -> list[tuple[int, int]]:
    """(start, end) of each inline code span in a line."""
    return [m.span() for m in CODE_SPAN.finditer(line)]


def headings(lines: list[str]) -> list[tuple[int, int, str]]:
    """(line index, level, text) of each Markdown heading outside fenced blocks."""
    out = []
    for i, (line, code) in enumerate(zip(lines, code_mask(lines))):
        m = None if code else HEADING.match(line)
        if m:
            out.append((i, len(m.group(1)), m.group(2)))
    return out


def readme_section(lines: list[str], heading: str, end_before: str | None = None,
                   level: int = 1, name: str = README, to_end: bool = False) -> tuple[int, list[str]]:
    """The part of a Markdown file from ``heading`` (exactly its text), with headings moved.

    The part ends before the next heading of the same or a higher level, or
    before the heading ``end_before`` when given, or at the end of the file
    with ``to_end``. The first heading is moved to
    ``level`` and every heading in the part by the same amount. Returns the
    0-based index of the first line and the part's lines. Raises ``ValueError``,
    naming the heading, when the file (``name`` in messages) has no such
    heading or more than one.
    """
    found = headings(lines)
    starts = [(i, lvl) for i, lvl, text in found if text == heading]
    if len(starts) != 1:
        raise ValueError(f"{name} has {len(starts)} headings {heading!r}, not 1")
    start, start_level = starts[0]
    after = [(i, lvl, text) for i, lvl, text in found if i > start]
    if end_before is not None and to_end:
        raise ValueError(f"a part of {name} can't both end before {end_before!r} and run to the end")
    if to_end:
        end = len(lines)
    elif end_before is not None:
        ends = [i for i, _, text in after if text == end_before]
        if not ends:
            raise ValueError(f"{name} has no heading {end_before!r} after {heading!r}")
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


def section_file(name: str, options: dict[str, str]) -> str:
    """The repository file a ``{readme-section}`` or ``{file-section}`` shows."""
    return README if name == "readme-section" else options.get("file", "")


def directives_in(site_dir: str) -> list[tuple[str, str, str, dict[str, str]]]:
    """Each ``{include}``, ``{readme-section}`` and ``{file-section}`` in the site's pages.

    (page path relative to ``site_dir``, directive name, argument, options).
    Only a directive that opens a fenced block counts: one shown as an example
    inside another block does not.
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
            for n, _ in fences(lines):
                m = DIRECTIVE.match(lines[n])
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
    for page, name, arg, options in directives_in(site_dir):
        if name in SECTIONS:
            shown.add(section_file(name, options))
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
        on_site = resolved.endswith(".md") or image  # pages, and images Sphinx copies
        if resolved.startswith(self.site_dir + "/") and os.path.isfile(full) and on_site:
            return "/" + resolved[len(self.site_dir) + 1:] + hash_anchor
        kind = "raw" if image else "tree" if os.path.isdir(full) else "blob"
        return f"{REPO_URL}/{kind}/{self.ref}/{resolved}{hash_anchor}"

    def rewrite(self, lines: list[str], path: str, start: int = 0,
                slugs: dict[int, str] | None = None) -> list[str]:
        """The lines with their links rewritten; a shown file's headings also get labels.

        ``path`` is the file's path in the repository. The lines are the
        file's from line ``start`` (0-based; the file's own label goes before
        line 0), and ``slugs`` is ``heading_slugs()`` of the whole file, so
        that a repeated heading is numbered as in the file; by default the
        lines are the whole file. Code blocks and code spans are not changed.
        """
        if slugs is None:
            slugs = heading_slugs(lines)
        shown = path in self.shown

        def rewritten(pattern: re.Pattern, sub, line: str) -> str:
            spans = code_spans(line)
            return pattern.sub(lambda m: m[0] if any(a <= m.start() < b for a, b in spans) else sub(m), line)

        def link(m: re.Match) -> str:
            return f"{m[1]}{m[2]}({self.target(m[3], path, bool(m[1]))}{m[4]})"

        def img(m: re.Match) -> str:
            return f"{m[1]}{self.target(m[2], path, True)}{m[3]}"

        out = [f"({label(path)})=", ""] if shown and start == 0 else []
        for i, (line, code) in enumerate(zip(lines, code_mask(lines))):
            if code:
                out.append(line)
                continue
            if shown and start + i in slugs:
                out.append(f"({label(path, slugs[start + i])})=")
            out.append(rewritten(IMG_SRC, img, rewritten(LINK, link, line)))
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
        content[0] = "\n".join(links().rewrite(content[0].split("\n"), path))

    def source_read(app, docname, source):
        rewrite_file(app.env.doc2path(docname, base=False), source)

    def include_read(app, relative_path, parent_docname, content):
        rewrite_file(relative_path, content)

    class ReadmeSection(SphinxDirective):
        required_arguments = 1
        final_argument_whitespace = True
        option_spec = {"end-before": directives.unchanged_required,
                       "heading-level": directives.positive_int,
                       "to-end": directives.flag}

        def file(self) -> str:
            return README

        def run(self):
            path = self.file()
            full = os.path.join(root, path)
            self.env.note_dependency(full)
            try:
                with open(full, encoding="utf-8") as f:
                    lines = f.read().split("\n")
                start, part = readme_section(lines, self.arguments[0], self.options.get("end-before"),
                                             self.options.get("heading-level", 1), name=path,
                                             to_end="to-end" in self.options)
            except (OSError, ValueError) as e:
                raise self.error(f"{self.name}: {e}") from e
            text = "\n".join(links().rewrite(part, path, start, heading_slugs(lines)))
            renderer = self.state._renderer  # MyST renders the part, as its {include} does
            source = renderer.document["source"]
            try:
                renderer.document["source"] = full
                renderer.nested_render_text(text, start)
            finally:
                renderer.document["source"] = source
            return []

    class FileSection(ReadmeSection):
        option_spec = dict(ReadmeSection.option_spec, file=directives.unchanged_required)

        def file(self) -> str:
            if "file" not in self.options:
                raise self.error("file-section: needs :file:, the file's path in the repository")
            return self.options["file"]

    app.connect("source-read", source_read)
    app.connect("include-read", include_read)
    app.add_directive("readme-section", ReadmeSection)
    app.add_directive("file-section", FileSection)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
