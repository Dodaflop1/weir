"""Asks GitHub for an arm64 Mac again when main's ``wheel / macos-arm64`` job never got one.

    python scripts/retry_mac_job.py            # only say what it would do
    python scripts/retry_mac_job.py --rerun    # do it (the retry-mac workflow, every hour)

It re-runs the failed jobs of the ``wheels`` run for main's current commit, and only when that run is over, its
arm64 job was cancelled without ever having a runner, and every other job passed or was skipped. A job that had a Mac is
never repeated: its failure needs a person. Anything missing or not understood means "do nothing".

Doing nothing ends with success, so that an hour without work is not an alarm. Only a re-run that GitHub refuses fails.
"""

import argparse
import datetime
import http.client
import os
import re
import sys
import urllib.error
import urllib.request

import release_files as rf

# GitHub allows 50 re-runs of a run, manual ones included, for 30 days after its first attempt.
MOST_RERUNS = 40
MOST_DAYS = 29


def decide(repo: str, fetch=rf.get, now=None, api="https://api.github.com") -> tuple:
    """(the id of the run to re-run or None, why)."""
    try:
        return _decide(repo, fetch, now or datetime.datetime.now(datetime.timezone.utc), api)
    except rf.Refused as e:
        return None, str(e)
    except (AttributeError, KeyError, TypeError, ValueError) as e:
        return None, f"GitHub's API gave an answer this script doesn't understand ({type(e).__name__}: {e})"


def _decide(repo, fetch, now, api):
    sha = fetch(f"{api}/repos/{repo}/branches/main")["commit"]["sha"]
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        return None, f"main's commit is not a full SHA: {sha!r}"
    base = f"{api}/repos/{repo}/actions"
    runs = [r for r in rf.get_all(f"{base}/workflows/{os.path.basename(rf.WORKFLOW)}/runs?head_sha={sha}",
                                  "workflow_runs", fetch)
            if r["path"] == rf.WORKFLOW and r["event"] == "push" and r["head_branch"] == "main"
            and r["head_sha"] == sha
            and all(r[k]["full_name"].casefold() == repo.casefold() for k in ("repository", "head_repository"))]
    if not runs:
        return None, f"there is no wheels run for a push of main's current commit, {sha}"
    run = max(runs, key=lambda r: r["run_number"])
    number, attempt = run["id"], run["run_attempt"]
    if type(number) is not int or type(attempt) is not int or attempt < 1:
        return None, f"the run's id or attempt is not a number: {number!r}, {attempt!r}"
    page = f"https://github.com/{repo}/actions/runs/{number} (attempt {attempt})"
    if run["status"] != "completed":
        return None, f"main's wheels run isn't over ({run['status']}): {page}"

    jobs = rf.get_all(f"{base}/runs/{number}/jobs?filter=latest", "jobs", fetch)
    if any(j["run_id"] != number or j["run_attempt"] != attempt or j["head_sha"] != sha for j in jobs):
        return None, f"GitHub listed jobs of another run, attempt or commit: {page}"
    mac = [j for j in jobs if j["name"] == rf.JOB]
    if len(mac) != 1:
        return None, f"there are {len(mac)} jobs named {rf.JOB!r}, not one: {page}"
    job = mac[0]
    if job["status"] != "completed":
        return None, f"{rf.JOB!r} isn't over ({job['status']}): {page}"
    if job["conclusion"] == "success":
        return None, f"{rf.JOB!r} has passed: {page}"
    if job["conclusion"] != "cancelled":
        return None, f"{rf.JOB!r} ended as {job['conclusion']!r}, which needs a person: {page}"
    # What GitHub gives for a job that no runner took. A null or a missing field is not taken for that.
    if type(job["runner_id"]) is not int or job["runner_id"] != 0 or job["runner_name"] != "":
        return None, (f"{rf.JOB!r} was cancelled, but not for want of a Mac (runner {job['runner_id']!r}, "
                      f"{job['runner_name']!r}), which needs a person: {page}")
    others = [f"{j['name']} ({j['conclusion'] or j['status']})" for j in jobs
              if j is not job and (j["status"] != "completed" or j["conclusion"] not in ("success", "skipped"))]
    if others:
        return None, f"other jobs did not pass, which needs a person: {', '.join(others)}: {page}"
    if attempt - 1 >= MOST_RERUNS:
        return None, (f"it was re-run {attempt - 1} times already, and the last of GitHub's 50 are left for people: "
                      f"{page}")
    if now - rf.when(run["created_at"]) > datetime.timedelta(days=MOST_DAYS):
        return None, f"it is too old: GitHub allows re-runs for 30 days: {page}"
    return number, f"{rf.JOB!r} was cancelled without ever getting a Mac, and nothing else failed: {page}"


def rerun(repo: str, number: int, api="https://api.github.com") -> None:
    """Re-runs the run's failed jobs. Asks once only: a second try could follow a first that did work."""
    request = urllib.request.Request(
        f"{api}/repos/{repo}/actions/runs/{number}/rerun-failed-jobs", data=b"", method="POST",
        headers={"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
                 "Authorization": "Bearer " + os.environ.get("GH_TOKEN", "")})
    with urllib.request.urlopen(request, timeout=30):
        pass


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rerun", action="store_true", help="re-run the failed jobs, instead of only saying so")
    ap.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "Dodaflop1/weir"))
    args = ap.parse_args(argv)
    api = os.environ.get("GITHUB_API_URL", "https://api.github.com")
    number, why = decide(args.repo, api=api)
    if number is None:
        print(f"Nothing to do: {why}")
        return 0
    print(f"{'Asking again' if args.rerun else 'Would ask again'}: {why}")
    if args.rerun:
        try:
            rerun(args.repo, number, api)
        except (OSError, http.client.HTTPException) as e:
            print(f"::error::GitHub did not re-run the failed jobs of run {number}: {e}")
            return 1
        print("GitHub took the re-run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
