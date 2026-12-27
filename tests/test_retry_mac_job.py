"""``scripts/retry_mac_job.py``: main's arm64 Mac job is asked for again only when it never got a Mac and nothing else is
wrong. Every case answers for GitHub's API with made-up runs and jobs; nothing here uses the network.

The tests skip when ``scripts/`` isn't here (``scripts/run_installed_tests.py``).
"""

import contextlib
import copy
import datetime
import io
import os
import sys
import unittest
import urllib.error
import urllib.parse
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.join(os.path.dirname(HERE), "scripts")
PRESENT = os.path.exists(os.path.join(SCRIPTS, "retry_mac_job.py"))
if PRESENT:
    sys.path.insert(0, SCRIPTS)
    import release_files as rf
    import retry_mac_job as retry

REPO = "Someone/weir"
SHA = "a" * 40
OTHER = "b" * 40
NOW = datetime.datetime(2026, 1, 2, tzinfo=datetime.timezone.utc)
GONE = object()   # a field to leave out


def made(fields, changes):
    return {k: v for k, v in {**fields, **changes}.items() if v is not GONE}


def a_run(**changes):
    return made({"id": 7, "run_number": 70, "run_attempt": 2, "path": ".github/workflows/wheels.yml", "event": "push",
                 "head_branch": "main", "head_sha": SHA, "status": "completed", "created_at": "2026-01-01T10:00:00Z",
                 "repository": {"full_name": REPO}, "head_repository": {"full_name": REPO}}, changes)


def a_job(name, conclusion="success", /, **changes):
    return made({"name": name, "run_id": 7, "run_attempt": 2, "head_sha": SHA, "status": "completed",
                 "conclusion": conclusion, "runner_id": 1000, "runner_name": "GitHub Actions 1000"}, changes)


def the_mac_job(**changes):
    """As GitHub lists a job that no runner took."""
    return a_job("wheel / macos-arm64", "cancelled", **{"runner_id": 0, "runner_name": "", **changes})


def the_others():
    return [a_job("wheel / macos-x86_64"), a_job("sdist (builds the engine from source)"),
            a_job("publish to PyPI", "skipped", runner_id=None, runner_name=None)]


@unittest.skipUnless(PRESENT, "scripts/ is not here")
class Decide(unittest.TestCase):
    def decide(self, runs=None, mac=None, others=None, main=SHA, change=lambda url, answer: answer):
        runs = [a_run()] if runs is None else runs
        jobs = ([the_mac_job()] if mac is None else mac) + (the_others() if others is None else others)
        self.asked = []

        def fetch(url):
            self.asked.append(url)
            path = urllib.parse.urlsplit(url).path
            if path.endswith("/branches/main"):
                answer = {"commit": {"sha": main}}
            else:
                key, items = ("jobs", jobs) if path.endswith("/jobs") else ("workflow_runs", runs)
                answer = {"total_count": len(items), key: items}
            return change(url, copy.deepcopy(answer))
        return retry.decide(REPO, fetch, NOW)

    def nothing(self, text, **case):
        number, why = self.decide(**case)
        self.assertIsNone(number, why)
        self.assertRegex(why, text)

    def test_no_runner_is_asked_for_again(self):
        number, why = self.decide()
        self.assertEqual(number, 7, why)
        self.assertIn("without ever getting a Mac", why)
        self.assertTrue(any(f"head_sha={SHA}&" in u for u in self.asked))
        self.assertTrue(any("/runs/7/jobs?filter=latest&" in u for u in self.asked))

    def test_a_job_that_had_a_runner_is_left_alone(self):
        ran = {"runner_id": 1000, "runner_name": "GitHub Actions 1000"}
        self.nothing("needs a person", mac=[the_mac_job(conclusion="failure", **ran)])
        self.nothing("not for want of a Mac", mac=[the_mac_job(**ran)])
        self.nothing("not for want of a Mac", mac=[the_mac_job(runner_id=1000)])
        self.nothing("not for want of a Mac", mac=[the_mac_job(runner_name="GitHub Actions 1000")])

    def test_only_cancelled_counts(self):
        for conclusion in ("failure", "timed_out", "skipped", "neutral", "action_required", None, "new word"):
            with self.subTest(conclusion):
                self.nothing("needs a person", mac=[the_mac_job(conclusion=conclusion)])

    def test_a_job_that_passed(self):
        self.nothing("has passed", mac=[a_job("wheel / macos-arm64")])

    def test_another_job_that_did_not_pass(self):
        for conclusion in ("failure", "cancelled", "timed_out", "neutral", "action_required", None):
            with self.subTest(conclusion):
                self.nothing(r"other jobs did not pass.*sdist", others=the_others() + [a_job("sdist 2", conclusion)])
        self.nothing("other jobs did not pass", others=[a_job("sdist", "success", status="in_progress")])

    def test_still_running(self):
        for status in ("queued", "in_progress", "waiting", "pending", "requested"):
            with self.subTest(status):
                self.nothing("run isn't over", runs=[a_run(status=status)])
                self.nothing("isn't over", mac=[the_mac_job(status=status, conclusion=None)])

    def test_the_cap(self):
        def at(attempt):
            return {"runs": [a_run(run_attempt=attempt)], "mac": [the_mac_job(run_attempt=attempt)], "others": []}
        self.assertEqual(self.decide(**at(1))[0], 7)
        self.assertEqual(self.decide(**at(40))[0], 7)      # the 40th re-run
        for attempt in (41, 42, 51):
            self.nothing("re-run 4|re-run 50", **at(attempt))

    def test_a_run_too_old_for_github(self):
        self.nothing("too old", runs=[a_run(created_at="2025-12-03T23:00:00Z")])

    def test_only_mains_current_commit(self):
        self.nothing("no wheels run", main=OTHER)
        self.nothing("no wheels run", runs=[])
        self.nothing("not a full SHA", main="aaaaaaa")

    def test_only_a_push_to_main_of_this_repository(self):
        for name, change in {
            "a tag": {"head_branch": "v1.0.0"},
            "a pull request": {"event": "pull_request"},
            "a manual run": {"event": "workflow_dispatch"},
            "another workflow": {"path": ".github/workflows/ci.yml"},
            "a fork": {"head_repository": {"full_name": "Other/weir"}},
            "another repository": {"repository": {"full_name": "Other/weir"}},
        }.items():
            with self.subTest(name):
                self.nothing("no wheels run", runs=[a_run(**change)])

    def test_the_newest_run_counts(self):
        old = a_run(id=5, run_number=50)
        self.assertEqual(self.decide(runs=[old, a_run()])[0], 7)
        self.assertEqual(self.decide(runs=[a_run(), old])[0], 7)
        self.nothing("isn't over", runs=[a_run(), a_run(id=8, run_number=80, status="queued")])

    def test_several_or_no_jobs_with_the_name(self):
        self.nothing("2 jobs named", mac=[the_mac_job(), the_mac_job()])
        self.nothing("2 jobs named", mac=[the_mac_job(), a_job("wheel / macos-arm64")])
        self.nothing("0 jobs named", mac=[])

    def test_jobs_of_another_attempt_run_or_commit(self):
        for change in ({"run_attempt": 1}, {"run_id": 6}, {"head_sha": OTHER}):
            with self.subTest(change):
                self.nothing("another run, attempt or commit", mac=[the_mac_job(**change)])

    def test_missing_or_odd_fields(self):
        for field in ("name", "run_id", "run_attempt", "head_sha", "status", "conclusion", "runner_id", "runner_name"):
            for value in (GONE, None, [], "?"):
                with self.subTest(job=field, value=value):
                    self.assertIsNone(self.decide(mac=[the_mac_job(**{field: value})])[0])
        for value in (False, 0.0, "0", None):
            with self.subTest(runner_id=value):
                self.assertIsNone(self.decide(mac=[the_mac_job(runner_id=value)])[0])
        for field in a_run():
            for value in (GONE, None, [], "?"):
                with self.subTest(run=field, value=value):
                    if field == "run_number" and value in (None, [], "?"):
                        continue   # only orders the runs, and there is one
                    self.assertIsNone(self.decide(runs=[a_run(**{field: value})])[0])

    def test_odd_answers(self):
        for part in ("/branches/main", "/workflows/", "/jobs"):
            for name, odd in {"null": None, "a list": [], "an error's body": {"message": "Not Found"},
                              "no count": {"jobs": [], "workflow_runs": []},
                              "too few": {"total_count": 9, "jobs": [], "workflow_runs": []}}.items():
                with self.subTest(part=part, answer=name):
                    number, why = self.decide(change=lambda url, a: odd if part in url else a)
                    self.assertIsNone(number, why)

    def test_no_answer(self):
        def refuse(url, answer):
            raise rf.Refused("GitHub's API did not answer")
        self.nothing("did not answer", change=refuse)


@unittest.skipUnless(PRESENT, "scripts/ is not here")
class Command(unittest.TestCase):
    def run_main(self, *args, decision=(7, "no Mac"), answer=None):
        out = io.StringIO()
        with mock.patch.object(retry, "decide", return_value=decision), contextlib.redirect_stdout(out), \
                mock.patch.dict(os.environ, {"GH_TOKEN": "made-up", "GITHUB_API_URL": "https://api.example"}), \
                mock.patch.object(retry.urllib.request, "urlopen", side_effect=[answer or io.BytesIO(b"")]) as opened:
            code = retry.main(["--repo", REPO, *args])
        return code, out.getvalue(), opened

    def test_the_failed_jobs_of_that_run_are_re_run_once(self):
        code, text, opened = self.run_main("--rerun")
        self.assertEqual((code, opened.call_count), (0, 1), text)
        request = opened.call_args.args[0]
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.full_url, f"https://api.example/repos/{REPO}/actions/runs/7/rerun-failed-jobs")
        self.assertEqual(request.get_header("Authorization"), "Bearer made-up")

    def test_without_rerun_it_only_says_so(self):
        code, text, opened = self.run_main()
        self.assertEqual((code, opened.call_count), (0, 0))
        self.assertIn("Would ask again", text)

    def test_nothing_to_do_is_a_success(self):
        code, text, opened = self.run_main("--rerun", decision=(None, "has passed"))
        self.assertEqual((code, opened.call_count), (0, 0))
        self.assertIn("Nothing to do: has passed", text)

    def test_a_refused_re_run_fails_and_is_not_repeated(self):
        for answer in (urllib.error.HTTPError("https://api.example", 403, "no", {}, None), TimeoutError("slow")):
            code, text, opened = self.run_main("--rerun", answer=answer)
            self.assertEqual((code, opened.call_count), (1, 1))
            self.assertIn("did not re-run", text)


if __name__ == "__main__":
    unittest.main()
