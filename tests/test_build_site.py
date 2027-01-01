"""The published website (design 0035, phase 4): ``scripts/build_site.py`` and the workflow that deploys it.

A GitHub Pages deploy replaces the whole site. These tests fail if a deploy
could lose the lookahead replay demo: if the assembled site doesn't hold it byte
for byte, if the check that says so stops noticing, or if a second workflow could
deploy a site without it. They need no Sphinx: the docs are stand-in pages. The
docs workflow builds the real site with the same script.
"""

import importlib.util
import re
import shutil
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "build_site.py"
WORKFLOWS = ROOT / ".github" / "workflows"

if SCRIPT.exists() and WORKFLOWS.is_dir():
    spec = importlib.util.spec_from_file_location("build_site", SCRIPT)
    bs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bs)
else:
    bs = None


DEMO_LINK = '<a href="/weir/lookahead-replay/">demo</a>'


def docs_page(address: str, label: str, body: str = "") -> str:
    return (f'<html><head><link rel="canonical" href="{bs.BASE}{address}" /></head><body>'
            f'<p class="title logo__title">{label}</p><h1 id="top">x</h1>{body}</body></html>')


@unittest.skipIf(bs is None, "needs a checkout of the repository")
class SiteCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.root, self.dev, self.site = self.dir / "root", self.dir / "dev", self.dir / "site"
        for tree, label in ((self.root, "Weir 1.2.3"), (self.dev, "Weir (unreleased)")):
            self.write(tree, "index.html", docs_page("", label, '<a href="guide/#top">guide</a>' + DEMO_LINK))
            self.write(tree, "guide/index.html", docs_page("guide/", label, '<a href="../">home</a>'))
            self.write(tree, "search/index.html", docs_page("search/", label))
        self.write(self.dev, "new/index.html", docs_page("new/", "Weir (unreleased)"))

    @staticmethod
    def write(tree, name, text):
        (tree / name).parent.mkdir(parents=True, exist_ok=True)
        (tree / name).write_text(text, encoding="utf-8")

    def assemble(self):
        bs.assemble(self.root, self.dev, self.site)

    def assertRefused(self, message):
        with self.assertRaisesRegex(bs.SiteError, message):
            bs.check(self.site, "1.2.3")


class DemoSurvives(SiteCase):
    def test_the_assembled_site_holds_the_demo_byte_for_byte(self):
        self.assemble()
        bs.check(self.site, "1.2.3")
        source = ROOT / "case-studies" / "lookahead-replay" / "site"
        files = [p.relative_to(source) for p in source.rglob("*") if p.is_file()]
        self.assertIn(Path("index.html"), files)
        self.assertIn(Path("method.html"), files)
        for name in files:
            self.assertEqual((self.site / "lookahead-replay" / name).read_bytes(), (source / name).read_bytes(), name)

    def test_a_site_without_the_demo_is_refused(self):
        self.assemble()
        shutil.rmtree(self.site / "lookahead-replay")
        self.assertRefused("/lookahead-replay/index.html is missing")

    def test_a_missing_changed_or_added_demo_file_is_refused(self):
        self.assemble()
        demo = self.site / "lookahead-replay"
        (demo / "data.js").unlink()
        (demo / "style.css").write_bytes((demo / "style.css").read_bytes() + b"\n")
        (demo / "extra.txt").write_text("x")
        self.assertRefused(r"data\.js is missing\n.*extra\.txt isn't the demo's\n.*style\.css differs")

    def test_an_empty_demo_source_is_refused(self):
        self.assemble()
        empty = self.dir / "empty"
        empty.mkdir()
        self.assertEqual(len(bs.check_demo(self.site, empty)[:2]), 2)
        self.assertIn("has no index.html", bs.check_demo(self.site, empty)[0])

    def test_a_home_page_that_doesnt_link_to_the_demo_is_refused(self):
        self.write(self.root, "index.html", docs_page("", "Weir 1.2.3"))
        self.assemble()
        self.assertRefused("  index.html doesn't link to the demo")

    def test_docs_pages_at_the_demos_address_are_refused(self):
        self.write(self.root, "lookahead-replay/index.html", "x")
        with self.assertRaisesRegex(bs.SiteError, "/lookahead-replay"):
            self.assemble()

    def test_only_the_pages_workflow_can_deploy(self):
        def code(path):
            return re.sub(r"(?m)(^|\s)#.*$", "", path.read_text(encoding="utf-8"))

        deploys = re.compile(r"deploy-pages|upload-pages-artifact|pages:\s*write|write-all|gh-pages")
        found = [p.name for p in sorted(WORKFLOWS.glob("*.y*ml")) if deploys.search(code(p))]
        self.assertEqual(found, ["pages.yml"])
        text = code(WORKFLOWS / "pages.yml")
        self.assertIn("run: python scripts/build_site.py _site\n", text)
        self.assertRegex(text, r"upload-pages-artifact@v\d+\n\s+with:\n\s+path: _site\n")
        self.assertRegex(text, r"needs: build\n")
        self.assertNotIn("pull_request", text)
        self.assertNotIn("continue-on-error", text)
        self.assertNotIn("always()", text)
        # the build runs a tag's code, so no checkout that comes before it leaves a token behind
        for workflow in ("pages.yml", "docs.yml"):
            before = code(WORKFLOWS / workflow).split("scripts/build_site.py")[0]
            self.assertEqual(before.count("actions/checkout@"), before.count("persist-credentials: false"), workflow)
        self.assertEqual(text.count("if: github.ref == 'refs/heads/main'"), 2)
        self.assertEqual(re.findall(r"([\w-]+): (read|write)\b", text),
                         [("contents", "read"), ("pages", "write"), ("id-token", "write")])


class Checks(SiteCase):
    def test_broken_links_are_refused(self):
        self.assemble()
        for body, message in (('<a href="nope/">', "nope/ leads nowhere"),
                              ('<a href="guide/#nope">', "guide/#nope names a heading"),
                              ('<a href="/guide/">', "/guide/ is outside /weir/"),
                              ('<img src="x.png">', "x.png leads nowhere"),
                              ('<a href="https://dodaflop1.github.io/weir/nope.html">', "nope.html leads nowhere")):
            with self.subTest(body):
                self.write(self.site, "index.html", docs_page("", "Weir 1.2.3", body + DEMO_LINK))
                self.assertRefused(message)

    def test_loading_from_another_host_is_refused_but_linking_is_not(self):
        self.write(self.root, "index.html", docs_page("", "Weir 1.2.3", '<a href="https://github.com/">x</a>' + DEMO_LINK))
        self.assemble()
        bs.check(self.site, "1.2.3")
        for body in ('<script src="https://cdn.example/x.js"></script>', '<img src="//cdn.example/x.png">'):
            self.write(self.site, "index.html", docs_page("", "Weir 1.2.3", body + DEMO_LINK))
            self.assertRefused("from another host")
        self.write(self.site, "index.html", docs_page("", "Weir 1.2.3", DEMO_LINK))
        self.write(self.site, "x.css", "@import 'https://cdn.example/x.css'; a { b: url(https://cdn.example/f.woff) }")
        self.assertRefused("x.css .*from another host\n.*f.woff from another host")

    def test_each_page_says_its_version_and_dev_gives_way_to_the_release(self):
        self.assemble()
        dev = (self.site / "dev" / "guide" / "index.html").read_text()
        self.assertIn(f'<link rel="canonical" href="{bs.BASE}guide/" />', dev)
        only_dev = (self.site / "dev" / "new" / "index.html").read_text()
        self.assertNotIn("canonical", only_dev)
        self.assertIn("noindex", only_dev)
        self.write(self.site, "guide/index.html", docs_page("guide/", "Weir 1.2.4"))
        self.assertRefused("guide/index.html isn't labelled 'Weir 1.2.3'")

    def test_images_are_served_by_the_site(self):
        tree = self.dir / "tree"
        self.write(tree, "study/figure.png", "png")
        badge = '<p><a href="u"><img alt="tests" src="https://github.com/Dodaflop1/weir/actions/workflows/ci.yml/badge.svg" /></a></p>'
        body = (badge + '<img alt="c" src="https://github.com/Dodaflop1/weir/raw/v1.2.3/study/figure.png" />'
                '<img alt="other &amp; more" src="https://cdn.example/x.png" />')
        self.write(self.root, "guide/index.html", docs_page("guide/", "Weir 1.2.3", body))
        bs.own_images(self.root, tree)
        text = (self.root / "guide" / "index.html").read_text()
        self.assertNotIn("badge", text)
        self.assertIn('</h1><img alt="c" src="../_images/repo/study/figure.png" />other &amp; more</body>', text)
        self.assertEqual((self.root / "_images/repo/study/figure.png").read_text(), "png")


@unittest.skipIf(bs is None, "needs a checkout of the repository")
class NewestRelease(unittest.TestCase):
    def test_the_highest_tag_that_pypi_has(self):
        ok, yanked = [{"yanked": False}], [{"yanked": True}]
        pypi = {"releases": {"0.9.0": ok, "0.10.0": ok, "0.11.0": yanked, "0.12.0": []}}
        tags = ["v0.10.0", "v0.9.0", "v0.11.0", "v0.12.0", "v0.13.0", "v1.0.0rc1", "other"]
        self.assertEqual(bs.newest_release(tags, pypi), "v0.10.0")
        with self.assertRaises(bs.SiteError):
            bs.newest_release(["v0.13.0"], pypi)

    def test_pypi_out_of_reach_stops_the_build_and_leaves_the_old_site(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = Path(tmp) / "site" / "lookahead-replay" / "index.html"
            old.parent.mkdir(parents=True)
            old.write_text("old")
            down = mock.patch.object(bs.urllib.request, "urlopen", side_effect=urllib.error.URLError("down"))
            for case, pypi in (("down", down), ("no release", mock.patch.object(bs, "fetch_json", return_value={"releases": {}}))):
                with self.subTest(case), pypi, mock.patch.object(bs.time, "sleep"), \
                        mock.patch.object(bs, "git", return_value="abc\trefs/tags/v1.2.3"), \
                        mock.patch.object(bs, "build_docs") as build, \
                        self.assertRaisesRegex(bs.SiteError, "can't read|no version tag is on PyPI"):
                    bs.main([str(Path(tmp) / "site")])
                build.assert_not_called()
                self.assertEqual(old.read_text(), "old")


if __name__ == "__main__":
    unittest.main()
