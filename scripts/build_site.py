"""Build the whole website, as GitHub Pages serves it at https://dodaflop1.github.io/weir/ (design 0035, phase 4).

    python -m pip install -r docs/requirements.txt -c docs/constraints.txt
    python scripts/build_site.py docs/_build/site

A Pages deploy replaces everything that was published before, so every part is
built into one directory each time:

    /                    the docs of the newest release, from its tag
    /dev/                the docs of this checkout (``main``, when published)
    /lookahead-replay/   the replay demo, copied unchanged from case-studies/lookahead-replay/site/
    /404.html            shown for any missing address

The newest release is the highest ``vX.Y.Z`` tag whose version is on PyPI: a tag
exists before its upload is approved, and the site's front page must describe
what ``pip install weir-signals`` gives. ``--release v0.9.0`` names one instead.

A release is built from its own tag, with its own docs, extension and package,
and in its own environment when its pinned tools differ from this checkout's.
What the site needs and an old tag lacks is in ``docs/_publish/``.

The result is checked before the script succeeds (``check()``): the demo is there
byte for byte, every link inside the site leads to a page and a heading that
exist, and no page loads anything from another host. Any failure stops the
workflow before it deploys, and the site already published stays.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

ROOT = Path(__file__).resolve().parent.parent
PUBLISH = ROOT / "docs" / "_publish"
HOST = "dodaflop1.github.io"
BASE = f"https://{HOST}/weir/"
PYPI = "https://pypi.org/pypi/weir-signals/json"
DEMO = "lookahead-replay"
DEMO_SOURCE = ROOT / "case-studies" / DEMO / "site"
DEMO_PAGES = ("index.html", "method.html")      # addresses the README and others link to
PINS = ("docs/requirements.txt", "docs/constraints.txt")


class SiteError(Exception):
    """The site can't be published as built."""


# ------------------------------------------------------------------ the release

def newest_release(tags: list[str], pypi: dict) -> str:
    """The highest ``vX.Y.Z`` tag that PyPI has, with at least one file that isn't yanked.

    When PyPI can't be read or no tag qualifies, the build fails: a version is never guessed.
    """
    def number(tag: str) -> tuple[int, ...]:
        return tuple(int(part) for part in tag[1:].split("."))

    for tag in sorted((t for t in tags if re.fullmatch(r"v\d+\.\d+\.\d+", t)), key=number, reverse=True):
        if any(not file["yanked"] for file in pypi["releases"].get(tag[1:], [])):
            return tag
    raise SiteError("no version tag is on PyPI")


def fetch_json(url: str) -> dict:
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                return json.load(response)
        except (OSError, ValueError) as e:
            if attempt == 2:
                raise SiteError(f"can't read {url}: {e}") from e
            time.sleep(5 * (attempt + 1))
    raise AssertionError("unreachable")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, stdout=subprocess.PIPE, text=True).stdout.strip()


def find_release() -> str:
    tags = [line.split("refs/tags/")[1] for line in git("ls-remote", "--tags", "--refs", "origin").splitlines()]
    return newest_release(tags, fetch_json(PYPI))


# ------------------------------------------------------------------ building

def python_for(tree: Path, work: Path) -> str:
    """This Python when the tree pins the same tools as this checkout, else one with the tree's own."""
    if all((tree / pin).read_bytes() == (ROOT / pin).read_bytes() for pin in PINS):
        return sys.executable
    env = work / "release-env"
    subprocess.run([sys.executable, "-m", "venv", str(env)], check=True)
    python = str(env / ("Scripts" if os.name == "nt" else "bin") / "python")
    subprocess.run([python, "-m", "pip", "install", "-q", "-r", str(tree / PINS[0]), "-c", str(tree / PINS[1])],
                   check=True)
    return python


def build_docs(tree: Path, kind: str, release: str, ref: str, out: Path, work: Path) -> None:
    """One tree's docs, warnings as errors. ``ref`` is where links to repository files point."""
    env = dict(os.environ, WEIR_SITE_CONF=str(tree / "docs" / "conf.py"), WEIR_SITE_KIND=kind,
               WEIR_SITE_RELEASE=release, WEIR_DOCS_REF=ref, WEIR_ENGINE="python")
    subprocess.run([python_for(tree, work), "-m", "sphinx", "-q", "-W", "--keep-going", "-b", "dirhtml",
                    "-c", str(PUBLISH), "-d", str(work / f"{kind}-doctrees"), str(tree / "docs"), str(out)],
                   cwd=tree, env=env, check=True)


# ------------------------------------------------------------------ assembling

IMG = re.compile(r'<img\b[^>]*?\bsrc="(https?://[^"]+)"[^>]*>')
ALT = re.compile(r'\balt="([^"]*)"')
REPO_IMAGE = re.compile(r"https://github\.com/Dodaflop1/weir/raw/[^/]+/(.+)")
BADGES = re.compile(r'<p>(?:\s*<a\b[^>]*>\s*<img\b[^>]*?\bsrc="https://github\.com/[^"]+/badge\.svg"[^>]*>\s*</a>)+\s*</p>')
CANONICAL = re.compile(r'<link rel="canonical" href="[^"]*"\s*/?>')


def own_images(docs: Path, tree: Path) -> None:
    """Make a built tree serve every image itself.

    An image the repository holds (a case study's chart, which ``repo_links``
    points at GitHub) is copied into the site. The README's build badge, which
    describes main at this moment and not the version shown, is left out. An
    image on any other host becomes its alt text.
    """
    for page in docs.rglob("*.html"):
        text = page.read_text(encoding="utf-8")

        def local(m: re.Match) -> str:
            repo = REPO_IMAGE.fullmatch(html.unescape(m[1]))
            if not repo:
                alt = ALT.search(m[0])
                return alt[1] if alt else ""
            name = unquote(repo[1])
            target = docs / "_images" / "repo" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(tree / name, target)
            return m[0].replace(m[1], html.escape(os.path.relpath(target, page.parent).replace(os.sep, "/")))

        new = IMG.sub(local, BADGES.sub("", text))
        if new != text:
            page.write_text(new, encoding="utf-8")


def unlist_dev_only(release: Path, dev: Path) -> None:
    """A /dev/ page the release doesn't have can't name the release's: ask search engines to skip it."""
    for page in dev.rglob("*.html"):
        if not (release / page.relative_to(dev)).exists():
            text, n = CANONICAL.subn('<meta name="robots" content="noindex" />', page.read_text(encoding="utf-8"))
            if n != 1:
                raise SiteError(f"{page}: {n} canonical links, not 1")
            page.write_text(text, encoding="utf-8")


def assemble(release: Path, dev: Path, out: Path, demo: Path = DEMO_SOURCE) -> None:
    """Lay out the site in ``out`` (which must not exist) from the two built trees and the demo."""
    for name in ("dev", DEMO, "404.html"):
        if (release / name).exists():
            raise SiteError(f"the release's docs have a page at /{name}, which the site uses for something else")
    unlist_dev_only(release, dev)
    ignore = shutil.ignore_patterns(".*", "webpack-macros.html")    # Sphinx's records; a template of the theme's
    shutil.copytree(release, out, ignore=ignore)
    shutil.copytree(dev, out / "dev", ignore=ignore)
    shutil.copytree(demo, out / DEMO)
    shutil.copyfile(PUBLISH / "404.html", out / "404.html")


# ------------------------------------------------------------------ checking

class Page(HTMLParser):
    """A page's anchors, its links, and what a browser loads to show it."""

    LOADS = {"script": ("src",), "img": ("src", "srcset"), "source": ("src", "srcset"), "iframe": ("src",),
             "video": ("src", "poster"), "audio": ("src",), "embed": ("src",), "object": ("data",),
             "form": ("action",), "image": ("href",), "use": ("href",)}
    LOADED_RELS = {"stylesheet", "icon", "preload", "modulepreload", "prefetch", "manifest"}

    def __init__(self, text: str):
        super().__init__()
        self.ids: set[str] = set()
        self.links: list[str] = []
        self.loads: list[str] = []
        self.canonical: str | None = None
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        a = {k: v or "" for k, v in attrs}
        self.ids.update(a[k] for k in ("id", "name") if a.get(k))
        for attr in self.LOADS.get(tag, ()):
            if a.get(attr):
                self.loads += [p.split()[0] for p in a[attr].split(",")] if attr == "srcset" else [a[attr]]
        if tag in ("a", "area") and "href" in a:
            self.links.append(a["href"])
        if tag == "link" and a.get("href"):
            rels = set(a.get("rel", "").split())
            (self.loads if rels & self.LOADED_RELS else self.links).append(a["href"])
            if "canonical" in rels:
                self.canonical = a["href"]


CSS_LOAD = re.compile(r"""url\(\s*['"]?([^'")]+)|@import\s+['"]([^'"]+)""")


def check_demo(site: Path, demo: Path = DEMO_SOURCE) -> list[str]:
    """The published demo is the repository's, byte for byte, with nothing missing or added."""
    def files(top: Path) -> dict[str, bytes]:
        return {p.relative_to(top).as_posix(): p.read_bytes() for p in top.rglob("*") if p.is_file()}

    want, got = files(demo), files(site / DEMO)
    problems = [f"the demo's source has no {page}" for page in DEMO_PAGES if page not in want]
    problems += [f"/{DEMO}/{name} is missing" for name in sorted(want.keys() - got.keys())]
    problems += [f"/{DEMO}/{name} isn't the demo's" for name in sorted(got.keys() - want.keys())]
    problems += [f"/{DEMO}/{name} differs from the repository's" for name in sorted(want.keys() & got.keys())
                 if want[name] != got[name]]
    for home in ("index.html", "dev/index.html"):
        page = site / home
        links = Page(page.read_text(encoding="utf-8")).links if page.is_file() else []
        if f"/weir/{DEMO}/" not in links:
            problems.append(f"{home} doesn't link to the demo")
    return problems


def check_links(site: Path) -> list[str]:
    """Every address inside the site exists, with its heading, and nothing is loaded from another host."""
    pages = {p.relative_to(site).as_posix(): Page(p.read_text(encoding="utf-8")) for p in site.rglob("*.html")}
    problems = []

    def check(source: str, target: str, load: bool) -> None:
        if target.startswith(("data:", "mailto:", "javascript:")):
            return
        url = urlsplit(urljoin(BASE + source, target))
        if url.netloc != HOST:
            if load:
                problems.append(f"{source} loads {target} from another host")
            return
        path = unquote(url.path)
        if not path.startswith("/weir/"):
            if load or not urlsplit(target).netloc:     # a full link to the owner's other pages is fine
                problems.append(f"{source}: {target} is outside /weir/")
            return
        name = path[len("/weir/"):]
        if name == "" or name.endswith("/"):
            name += "index.html"
        if not (site / name).is_file():
            problems.append(f"{source}: {target} leads nowhere")
        elif url.fragment and name in pages and unquote(url.fragment) not in pages[name].ids:
            problems.append(f"{source}: {target} names a heading that isn't on that page")

    for name, page in pages.items():
        # A page may be read at its directory's address or by its file name; both resolve alike.
        for target in page.loads:
            check(name, target, load=True)
        for target in page.links:
            check(name, target, load=False)
    for css in site.rglob("*.css"):
        for m in CSS_LOAD.finditer(css.read_text(encoding="utf-8")):
            check(css.relative_to(site).as_posix(), m[1] or m[2], load=True)
    return problems


def check_versions(site: Path, release: str) -> list[str]:
    """Every docs page says which version it describes, and /dev/ pages give way to the release's."""
    problems = []
    for path in site.rglob("*.html"):
        name = path.relative_to(site).as_posix()
        if name == "404.html" or name.startswith(DEMO + "/"):
            continue
        text = path.read_text(encoding="utf-8")
        dev = name.startswith("dev/")
        label = "Weir (unreleased)" if dev else f"Weir {release}"
        shown = re.search(r'<p class="title logo__title">(.*?)</p>', text)
        if not shown or shown[1] != label:
            problems.append(f"{name} isn't labelled {label!r}")
        page = name.removeprefix("dev/")
        address = BASE + (page.removesuffix("index.html") if posixpath.basename(page) == "index.html" else page)
        canonical = Page(text).canonical
        if dev and not (site / page).exists():
            if canonical or 'name="robots" content="noindex"' not in text:
                problems.append(f"{name} has no release page, and doesn't ask search engines to skip it")
        elif canonical != address:
            problems.append(f"{name} names {canonical} as the page to list, not {address}")
    return problems


def check(site: Path, release: str) -> None:
    problems = check_demo(site) + check_links(site) + check_versions(site, release)
    problems += [f"{name} is missing" for name in ("index.html", "dev/index.html", "404.html")
                 if not (site / name).is_file()]
    if problems:
        raise SiteError("the site can't be published:\n  " + "\n  ".join(problems))


# ------------------------------------------------------------------ the command

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the whole website into one directory and check it.")
    parser.add_argument("out", type=Path, help="the directory to write; replaced if this script made it")
    parser.add_argument("--release", metavar="TAG", help="the tag at the site's root (default: the newest on PyPI)")
    args = parser.parse_args(argv)

    out = args.out.resolve()
    if out.exists() and not (out / DEMO).is_dir():
        parser.error(f"{out} exists and isn't a built site")
    tag = args.release or find_release()
    release = tag.removeprefix("v")
    if not git("tag", "--list", tag):
        git("fetch", "--depth", "1", "origin", f"refs/tags/{tag}:refs/tags/{tag}")
    head = os.environ.get("WEIR_DOCS_REF") or git("rev-parse", "HEAD")
    print(f"building {tag} at / and {head[:12]} at /dev/", flush=True)

    with tempfile.TemporaryDirectory(prefix="weir-site-") as tmp:
        work = Path(tmp)
        tree = work / "release"
        git("worktree", "add", "--detach", str(tree), tag)
        try:
            with ThreadPoolExecutor(2) as pool:
                builds = [pool.submit(build_docs, tree, "release", release, tag, work / "root", work),
                          pool.submit(build_docs, ROOT, "dev", release, head, work / "dev", work)]
            for build in builds:
                build.result()
            own_images(work / "root", tree)
            own_images(work / "dev", ROOT)
            assemble(work / "root", work / "dev", work / "site")
            check(work / "site", release)
        finally:
            git("worktree", "remove", "--force", str(tree))
        if out.exists():
            shutil.rmtree(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(work / "site", out)
    print(f"{out}: {sum(1 for _ in out.rglob('*.html'))} pages, checked")


if __name__ == "__main__":
    try:
        main()
    except SiteError as e:
        sys.exit(f"error: {e}")
