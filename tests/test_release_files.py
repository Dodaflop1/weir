"""``scripts/release_files.py``: a tag publishes only the macOS arm64 wheel that ``main`` tested for the same commit, and
only a complete set of files. Every case answers for GitHub's API with made-up runs, jobs and artifacts.

The tests skip when ``scripts/`` isn't here (``scripts/run_installed_tests.py``).
"""

import contextlib
import copy
import datetime
import http.client
import io
import os
import sys
import tempfile
import unittest
import urllib.error
import urllib.parse
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
PRESENT = os.path.exists(os.path.join(SCRIPTS, "release_files.py"))
if PRESENT:
    sys.path.insert(0, SCRIPTS)
    import release_files as rf

REPO = "Someone/weir"
SHA = "a" * 40
NOW = datetime.datetime(2026, 1, 2, tzinfo=datetime.timezone.utc)


def a_run(**changes):
    return {"id": 7, "run_number": 70, "path": ".github/workflows/wheels.yml", "event": "push", "head_branch": "main",
            "head_sha": SHA, "status": "completed", "repository": {"full_name": REPO},
            "head_repository": {"full_name": REPO}, **changes}


def a_job(**changes):
    return {"name": "wheel / macos-arm64", "run_id": 7, "head_sha": SHA, "status": "completed",
            "conclusion": "success", "started_at": "2026-01-01T10:00:00Z", "completed_at": "2026-01-01T10:40:00Z",
            **changes}


def an_artifact(**changes):
    source = {"id": 7, "head_sha": SHA, "head_branch": "main", "repository_id": 1, "head_repository_id": 1}
    source.update(changes.pop("source", {}))
    return {"id": 99, "name": "wheel-macos-arm64", "expired": False, "created_at": "2026-01-01T10:39:00Z",
            "expires_at": "2026-04-01T10:00:00Z", "workflow_run": source, **changes}


class GitHub:
    """Answers as GitHub's API does, a page at a time."""

    def __init__(self, runs=None, jobs=None, artifacts=None):
        self.lists = {"workflow_runs": [a_run()] if runs is None else runs,
                      "jobs": [a_job()] if jobs is None else jobs,
                      "artifacts": [an_artifact()] if artifacts is None else artifacts}
        self.asked = []

    def __call__(self, url):
        self.asked.append(url)
        parts = urllib.parse.urlsplit(url)
        q = {k: int(v) for k, v in urllib.parse.parse_qsl(parts.query) if k in ("page", "per_page")}
        key = parts.path.rsplit("/", 1)[1].replace("runs", "workflow_runs")
        items = self.lists[key]
        start = (q["page"] - 1) * q["per_page"]
        return copy.deepcopy({"total_count": len(items), key: items[start:start + q["per_page"]]})


@unittest.skipUnless(PRESENT, "scripts/ is not here")
class Find(unittest.TestCase):
    def find(self, **lists):
        self.github = GitHub(**lists)
        return rf.find(REPO, SHA, fetch=self.github, now=NOW)

    def refuses(self, text, **lists):
        with self.assertRaisesRegex(rf.Refused, text):
            self.find(**lists)

    def test_the_tested_wheel_is_found(self):
        got = self.find()
        self.assertEqual((got["run-id"], got["artifact-id"]), (7, 99))
        self.assertTrue(any("filter=latest" in u for u in self.github.asked))

    def test_only_our_own_push_to_main_of_this_commit_counts(self):
        for name, change in {
            "a pull request": {"event": "pull_request"},
            "a manual run": {"event": "workflow_dispatch"},
            "a tag or another branch": {"head_branch": "v1.0.0"},
            "another commit": {"head_sha": "b" * 40},
            "another workflow": {"path": ".github/workflows/other.yml"},
            "a fork's code": {"head_repository": {"full_name": "Other/weir"}},
            "a deleted fork's code": {"head_repository": None},
            "another repository": {"repository": {"full_name": "Other/weir"}},
        }.items():
            with self.subTest(name):
                self.refuses("there is no wheels run for a push", runs=[a_run(**change)])
        self.refuses("there is no wheels run for a push", runs=[])

    def test_a_commit_without_a_run_names_auto_merge_and_the_way_out(self):
        self.refuses("auto-merge merged its pull request.*Merge another pull request by hand", runs=[])

    def test_a_short_commit_is_refused(self):
        for sha in ("aaaaaaa", "main", "", "A" * 40):
            with self.subTest(sha), self.assertRaisesRegex(rf.Refused, "not a full commit SHA"):
                rf.find(REPO, sha, fetch=GitHub(), now=NOW)

    def test_an_unfinished_run_says_to_wait(self):
        for status in ("queued", "in_progress", "waiting", "pending"):
            with self.subTest(status):
                self.refuses("hasn't finished.*Wait until it has", runs=[a_run(status=status)])

    def test_the_newest_run_counts_whatever_the_order(self):
        old, new = a_run(id=5, run_number=50), a_run()
        for runs in ([old, new], [new, old]):
            self.assertEqual(self.find(runs=runs)["run-id"], 7)
        self.refuses("hasn't finished", runs=[a_run(), a_run(id=8, run_number=80, status="queued")])

    def test_a_job_that_did_not_pass_says_what_to_re_run(self):
        for conclusion in ("failure", "cancelled", "skipped", "timed_out", "neutral", None):
            with self.subTest(conclusion):
                self.refuses("did not pass.*re-run its failed jobs.*when the tag's run has finished", jobs=[a_job(conclusion=conclusion)])
        self.refuses("did not pass", jobs=[a_job(status="in_progress", conclusion=None)])

    def test_exactly_one_job_of_this_run(self):
        self.refuses("0 jobs named", jobs=[])
        self.refuses("0 jobs named", jobs=[a_job(name="wheel / macos-x86_64")])
        self.refuses("2 jobs named", jobs=[a_job(), a_job()])
        self.refuses("another run or commit", jobs=[a_job(run_id=6)])
        self.refuses("another run or commit", jobs=[a_job(head_sha="b" * 40)])

    def test_the_artifact_is_the_passed_jobs_own(self):
        earlier = an_artifact(id=98, created_at="2026-01-01T08:00:00Z")
        self.assertEqual(self.find(artifacts=[earlier, an_artifact()])["artifact-id"], 99)
        self.refuses("0 artifacts", artifacts=[earlier])
        self.refuses("0 artifacts", artifacts=[an_artifact(created_at="2026-01-01T11:00:00Z")])
        self.refuses("0 artifacts", artifacts=[])
        self.refuses("0 artifacts", artifacts=[an_artifact(name="wheel-macos-x86_64")])
        self.refuses("2 artifacts", artifacts=[an_artifact(), an_artifact(id=100)])

    def test_the_artifact_is_from_this_run(self):
        for change in ({"id": 6}, {"head_sha": "b" * 40}, {"head_branch": "feature"}, {"head_repository_id": 2}):
            with self.subTest(change):
                self.refuses("not from main's run", artifacts=[an_artifact(source=change)])

    def test_an_expired_artifact(self):
        self.refuses("has expired", artifacts=[an_artifact(expired=True)])
        self.refuses("has expired", artifacts=[an_artifact(expires_at="2026-01-01T23:00:00Z")])

    def test_later_pages_are_read(self):
        other = [a_job(name=f"job {i}") for i in range(rf.PER_PAGE * 2)]
        self.assertEqual(self.find(jobs=other + [a_job()])["run-id"], 7)

    def test_an_incomplete_or_strange_answer_is_refused(self):
        def answers(change):
            github = GitHub()
            return lambda url: change(github(url))
        for name, change in {
            "fewer than it says": lambda a: {**a, "total_count": 2},
            "an empty page": lambda a: {k: [] if isinstance(v, list) else v for k, v in a.items()},
            "more than it says": lambda a: {**a, "total_count": 0},
            "no count": lambda a: {k: v for k, v in a.items() if k != "total_count"},
            "an error's body": lambda a: {"message": "Not Found"},
            "a list": lambda a: [],
        }.items():
            with self.subTest(name), self.assertRaises(rf.Refused):
                rf.find(REPO, SHA, fetch=answers(change), now=NOW)


@unittest.skipUnless(PRESENT, "scripts/ is not here")
class Answers(unittest.TestCase):
    """`get`, with the network mocked."""

    def get(self, *answers):
        with mock.patch.object(rf.urllib.request, "urlopen", side_effect=answers) as opened, \
                mock.patch.object(rf.time, "sleep"):
            try:
                return rf.get("https://api.example/x"), opened.call_count
            except rf.Refused as e:
                return str(e), opened.call_count

    @staticmethod
    def error(code):
        return urllib.error.HTTPError("https://api.example/x", code, "no", {}, None)

    def test_a_passing_failure_is_tried_again(self):
        self.assertEqual(self.get(self.error(502), TimeoutError("slow"), io.BytesIO(b'{"a": 1}')), ({"a": 1}, 3))

    def test_a_connection_that_breaks_off_is_tried_again(self):
        for problem in (http.client.IncompleteRead(b"{"), http.client.BadStatusLine("")):
            with self.subTest(problem):
                self.assertEqual(self.get(problem, io.BytesIO(b"{}")), ({}, 2))
                text, calls = self.get(*[problem] * 3)
                self.assertIn("did not answer", text)
                self.assertEqual(calls, 3)

    def test_the_token_is_sent_when_there_is_one(self):
        for env, want in (({"GH_TOKEN": "made-up"}, "Bearer made-up"), ({}, None)):
            with self.subTest(env), mock.patch.dict(os.environ, env), \
                    mock.patch.object(rf.urllib.request, "urlopen", return_value=io.BytesIO(b"{}")) as opened:
                if not env:
                    os.environ.pop("GH_TOKEN", None)
                rf.get("https://api.example/x")
                self.assertEqual(opened.call_args.args[0].get_header("Authorization"), want)

    def test_it_gives_up_and_refuses(self):
        text, calls = self.get(*[self.error(503)] * 3)
        self.assertIn("HTTP 503", text)
        self.assertEqual(calls, 3)
        self.assertIn("did not answer", self.get(*[io.BytesIO(b"<html>")] * 3)[0])

    def test_a_refusal_is_final(self):
        for code in (401, 403, 404):
            text, calls = self.get(self.error(code))
            self.assertIn(f"HTTP {code}", text)
            self.assertEqual(calls, 1)


@unittest.skipUnless(PRESENT, "scripts/ is not here")
class Files(unittest.TestCase):
    real_find = staticmethod(rf.find) if PRESENT else None
    ARM = "weir_signals-1.2.3-py3-none-macosx_11_0_arm64.whl"
    GOOD = [ARM, "weir_signals-1.2.3-py3-none-macosx_10_12_x86_64.whl",
            "weir_signals-1.2.3-py3-none-manylinux_2_28_aarch64.whl",
            "weir_signals-1.2.3-py3-none-manylinux_2_28_x86_64.whl",
            "weir_signals-1.2.3-py3-none-win_amd64.whl", "weir_signals-1.2.3.tar.gz"]

    def test_the_release(self):
        rf.check(self.GOOD, "1.2.3")
        rf.check([self.ARM], "1.2.3", only="macOS arm64")

    def test_each_missing_file(self):
        for name in self.GOOD:
            with self.subTest(name), self.assertRaisesRegex(rf.Refused, "missing"):
                rf.check([n for n in self.GOOD if n != name], "1.2.3")

    def test_anything_else(self):
        for extra in ("weir_signals-1.2.2.tar.gz", "weir_signals-1.2.3-py3-none-any.whl", "notes.txt",
                      "weir_signals-1.2.3-py3-none-linux_x86_64.whl", "weir_signals-1x2.3.tar.gz"):
            with self.subTest(extra), self.assertRaisesRegex(rf.Refused, "unexpected"):
                rf.check(self.GOOD + [extra], "1.2.3")
        with self.assertRaisesRegex(rf.Refused, "macosx_12_0_arm64"):
            rf.check(self.GOOD + ["weir_signals-1.2.3-py3-none-macosx_12_0_arm64.whl"], "1.2.3")
        with self.assertRaises(rf.Refused):
            rf.check(self.GOOD, "1.2.4")

    def test_a_wheel_for_both_chips_is_not_the_arm64_one(self):
        both = self.ARM.replace("arm64", "universal2")
        for names, only in (([both], "macOS arm64"), ([both] + self.GOOD[1:], None)):
            with self.subTest(only=only), self.assertRaisesRegex(rf.Refused, "arm64 wheel: missing.*unexpected"):
                rf.check(names, "1.2.3", only=only)

    def test_versions_are_spelled_as_in_the_files(self):
        for text, want in {"0.10.0": "0.10.0", "0.10.0-rc.1": "0.10.0rc1", "1.0.0-alpha.0": "1.0.0a0",
                           "1.0.0-beta.12": "1.0.0b12"}.items():
            self.assertEqual(rf.file_version(text), want)
        for text in ("1.0", "1.0.0rc1", "1.0.0-rc1", "1.0.0-rc.01", "01.0.0", "1.0.0-dev.1", "1.0.0+x", "v1.0.0", ""):
            with self.subTest(text), self.assertRaisesRegex(rf.Refused, "can't release version"):
                rf.file_version(text)

    def test_a_bad_version_stops_the_lookup(self):
        with mock.patch.object(rf, "version", side_effect=rf.Refused("can't release")), \
                mock.patch.object(rf, "find") as find:
            self.assertEqual(self.run_main("find", "--sha", SHA)[0], 1)
        find.assert_not_called()

    def test_this_version_can_be_released(self):
        """So that a pull request finds a version the release would refuse, not the tag."""
        rf.version()

    @staticmethod
    def run_main(*args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            return rf.main(list(args)), out.getvalue()

    def test_the_command_checks_one_platform(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(rf, "version", return_value="1.2.3"):
            open(os.path.join(d, self.ARM), "w").close()
            self.assertEqual(self.run_main("check", d, "--only", "macOS arm64")[0], 0)
            self.assertEqual(self.run_main("check", d, "--only", "macOS x86_64")[0], 1)
            self.assertEqual(self.run_main("check", d)[0], 1)

    def test_the_command_looks_up_the_commit_it_is_given(self):
        for sha, code in ((SHA, 0), ("b" * 40, 1)):
            github = GitHub()
            with self.subTest(sha), mock.patch.dict(os.environ, {"GITHUB_API_URL": "https://api.example"}), \
                    mock.patch.object(rf, "find", side_effect=lambda repo, sha, api: self.real_find(
                        repo, sha, fetch=github, now=NOW, api=api)):
                os.environ.pop("GITHUB_OUTPUT", None)
                self.assertEqual(self.run_main("find", "--sha", sha, "--repo", REPO)[0], code)
            self.assertIn(f"https://api.example/repos/{REPO}/", github.asked[0])
            self.assertIn(f"head_sha={sha}&", github.asked[0])

    def test_the_command(self):
        run = self.run_main
        with tempfile.TemporaryDirectory() as d, mock.patch.object(rf, "version", return_value="1.2.3"):
            for n in self.GOOD:
                open(os.path.join(d, n), "w").close()
            self.assertEqual(run("check", d)[0], 0)
            os.remove(os.path.join(d, self.ARM))
            code, text = run("check", d)
            self.assertEqual(code, 1)
            self.assertIn("the macOS arm64 wheel: missing", text)

    def test_find_writes_its_answer_only_when_there_is_one(self):
        found = {"run-id": 7, "artifact-id": 99}
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "out")
            with mock.patch.dict(os.environ, {"GITHUB_OUTPUT": out}), contextlib.redirect_stdout(io.StringIO()):
                with mock.patch.object(rf, "find", side_effect=rf.Refused("no")):
                    self.assertEqual(rf.main(["find", "--sha", SHA]), 1)
                self.assertFalse(os.path.exists(out))
                with mock.patch.object(rf, "find", return_value=found):
                    self.assertEqual(rf.main(["find", "--sha", SHA]), 0)
            with open(out) as f:
                self.assertEqual(f.read(), "run-id=7\nartifact-id=99\n")


if __name__ == "__main__":
    unittest.main()
