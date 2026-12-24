"""What a release publishes: finds the macOS arm64 wheel that ``main`` already tested, and checks the final set of files.

    python scripts/release_files.py find --sha COMMIT    # the tested wheel's run and artifact, for a tag's run
    python scripts/release_files.py check DIR            # exactly the five wheels and the sdist, of this version

GitHub has few arm64 Macs free, so a tag's ``wheels`` run doesn't ask for one. ``find`` looks up the wheel that the
``wheels`` run on ``main`` built and tested for the very same commit. That run uploads ``wheel-macos-arm64`` only after
the suite passed on an Apple chip, on the oldest and the newest Python, so the artifact's name means "tested".

Everything here fails closed: an answer that is missing, incomplete or not understood stops the release.
"""

import argparse
import datetime
import http.client
import json
import os
import re
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKFLOW = ".github/workflows/wheels.yml"
JOB = "wheel / macos-arm64"
ARTIFACT = "wheel-macos-arm64"
PER_PAGE = 100
RERUN = ("re-run its failed jobs; once that job has passed, re-run the failed jobs of the tag's run. (Main's re-run "
         "starts only when the tag's run has finished its other jobs: runs of one commit wait for each other)")

# The platform part of each file name a release holds, one file each.
WHEELS = {
    "Linux x86_64": r"manylinux[a-z0-9_.]*_x86_64",
    "Linux aarch64": r"manylinux[a-z0-9_.]*_aarch64",
    "macOS arm64": r"macosx_\d+_\d+_arm64",
    "macOS x86_64": r"macosx_\d+_\d+_x86_64",
    "Windows x86_64": r"win_amd64",
}


class Refused(Exception):
    """Why there is nothing safe to publish, and what to do about it."""


def get(url: str) -> dict:
    """One GitHub API answer. Tries again when GitHub or the network fails, never when GitHub says no."""
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if os.environ.get("GH_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["GH_TOKEN"]
    for wait in (2, 5, None):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            problem, again = f"HTTP {e.code}", e.code >= 500
        except (OSError, http.client.HTTPException, ValueError) as e:
            problem, again = str(e), True
        if wait is None or not again:
            break
        time.sleep(wait)
    raise Refused(f"GitHub's API did not answer {url} ({problem}). Re-run this job.")


def get_all(url: str, key: str, fetch) -> list:
    """Every item of a paged list. Refuses a list with fewer or more items than GitHub says it has."""
    items, page = [], 1
    while True:
        answer = fetch(f"{url}{'&' if '?' in url else '?'}per_page={PER_PAGE}&page={page}")
        if not isinstance(answer, dict) or not isinstance(answer.get(key), list) \
                or type(answer.get("total_count")) is not int:
            raise Refused(f"GitHub's API gave an answer without {key} for {url}. Re-run this job.")
        items += answer[key]
        if not answer[key] or len(items) >= answer["total_count"]:
            break
        page += 1
    if len(items) != answer["total_count"]:
        raise Refused(f"GitHub's API listed {len(items)} of {answer['total_count']} {key} for {url}. Re-run this job.")
    return items


def when(text: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(text)


def find(repo: str, sha: str, fetch=get, now=None, api="https://api.github.com") -> dict:
    """The run and the artifact that hold the tested wheel for commit ``sha``, or `Refused`.

    The run must be this repository's own ``wheels`` run for a push to ``main`` at exactly ``sha``: never a pull
    request's, a fork's or a manual one. Of several, only the newest counts, and only its latest attempt, so a later
    failure is never hidden behind an earlier success."""
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise Refused(f"{sha!r} is not a full commit SHA.")
    now = now or datetime.datetime.now(datetime.timezone.utc)
    base = f"{api}/repos/{repo}/actions"
    runs = get_all(f"{base}/workflows/{os.path.basename(WORKFLOW)}/runs?head_sha={urllib.parse.quote(sha)}",
                   "workflow_runs", fetch)

    def ours(run):
        names = [(run.get(k) or {}).get("full_name") or "" for k in ("repository", "head_repository")]
        return (all(n.casefold() == repo.casefold() for n in names) and run["path"] == WORKFLOW
                and run["event"] == "push" and run["head_branch"] == "main" and run["head_sha"] == sha)
    runs = [r for r in runs if ours(r)]
    if not runs:
        raise Refused(f"there is no wheels run for a push of {sha} to main, so its macOS arm64 wheel was never tested "
                      "there. Either the commit was never pushed to main, or auto-merge merged its pull request (luc-* "
                      "branches): GitHub starts no runs on main for those merges, so there is nothing to re-run. Merge "
                      "another pull request by hand and release its merge commit, under a new version unless the "
                      "owner moves this tag.")
    run = max(runs, key=lambda r: r["run_number"])
    page = f"https://github.com/{repo}/actions/runs/{run['id']}"
    if run["status"] != "completed":
        raise Refused(f"main's wheels run for this commit hasn't finished ({run['status']}): {page}. Wait until it "
                      f"has. If {JOB!r} passed, re-run the failed jobs of the tag's run; if not, {RERUN}.")

    # filter=latest: the latest attempt. A job that "re-run failed jobs" left alone is listed with its own times.
    jobs = [j for j in get_all(f"{base}/runs/{run['id']}/jobs?filter=latest", "jobs", fetch) if j["name"] == JOB]
    if len(jobs) != 1:
        raise Refused(f"main's wheels run has {len(jobs)} jobs named {JOB!r}, not one: {page}")
    job = jobs[0]
    if job["head_sha"] != sha or job["run_id"] != run["id"]:
        raise Refused(f"GitHub's API gave a job of another run or commit for {page}. Re-run this job.")
    if job["status"] != "completed" or job["conclusion"] != "success":
        raise Refused(f"{JOB!r} did not pass in main's wheels run for this commit "
                      f"({job['conclusion'] or job['status']}): {page}. Go there and {RERUN}.")

    # Artifacts don't name their job. Its own were made while it ran; another attempt's were not.
    named = [a for a in get_all(f"{base}/runs/{run['id']}/artifacts", "artifacts", fetch) if a["name"] == ARTIFACT]
    made = [a for a in named if when(job["started_at"]) <= when(a["created_at"]) <= when(job["completed_at"])]
    if len(made) != 1:
        raise Refused(f"{JOB!r} passed but {len(made)} artifacts named {ARTIFACT} are from it, not one: {page}. "
                      "Re-run that job there, then the failed jobs of the tag's run.")
    artifact = made[0]
    source = artifact["workflow_run"]
    if source["id"] != run["id"] or source["head_sha"] != sha or source["head_branch"] != "main" \
            or source["repository_id"] != source["head_repository_id"]:
        raise Refused(f"the artifact {ARTIFACT} is not from main's run for this commit: {page}")
    if artifact["expired"] is not False or when(artifact["expires_at"]) <= now:
        raise Refused(f"main's tested wheel has expired: {page}. Re-run {JOB!r} there if GitHub still allows it, then "
                      "the failed jobs of the tag's run; if not, release a newer commit.")
    return {"run-id": run["id"], "artifact-id": artifact["id"], "page": page, "digest": artifact.get("digest"),
            "tested": job["completed_at"]}


def file_version(text: str) -> str:
    """The version as the built files' names spell it: 0.10.0-rc.1 in pyproject.toml and Cargo.toml is 0.10.0rc1 there.
    Only the forms that Cargo and Python both read: X.Y.Z, and -alpha.N, -beta.N or -rc.N after it."""
    n = r"(?:0|[1-9][0-9]*)"
    m = re.fullmatch(rf"({n}\.{n}\.{n})(?:-(alpha|beta|rc)\.({n}))?", text)
    if m is None:
        raise Refused(f"can't release version {text!r}: use X.Y.Z, or X.Y.Z-alpha.N, -beta.N or -rc.N.")
    release, pre, number = m.groups()
    return release + ({"alpha": "a", "beta": "b", "rc": "rc"}[pre] + number if pre else "")


def version() -> str:
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        return file_version(tomllib.load(f)["project"]["version"])


def check(names, version: str, only=None) -> None:
    """Refuses unless ``names`` are exactly one release's files (``only``: just that platform's wheel)."""
    start = "weir_signals-" + re.escape(version)
    want = {f"the {k} wheel": rf"{start}-py3-none-{p}\.whl" for k, p in WHEELS.items() if only in (None, k)}
    if only is None:
        want["the sdist"] = rf"{start}\.tar\.gz"
    problems, known = [], set()
    for what, pattern in want.items():
        found = [n for n in names if re.fullmatch(pattern, n)]
        known.update(found)
        if len(found) != 1:
            problems.append(f"{what}: {', '.join(sorted(found)) or 'missing'}")
    problems += [f"unexpected: {n}" for n in sorted(set(names) - known)]
    if problems:
        raise Refused(f"these are not the files of {version}, so nothing is published: " + "; ".join(problems))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("find", help="find the macOS arm64 wheel that main tested for a commit")
    p.add_argument("--sha", required=True)
    p.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", "Dodaflop1/weir"))
    p = sub.add_parser("check", help="check that a directory holds exactly a release's files")
    p.add_argument("directory")
    p.add_argument("--only", choices=WHEELS, help="just this platform's wheel")
    args = ap.parse_args(argv)
    try:
        if args.command == "check":
            names = os.listdir(args.directory)
            check(names, version(), args.only)
            print("as expected: " + ", ".join(sorted(names)))
            return 0
        version()   # a version that `check` would refuse at the end is refused here, at the start
        found = find(args.repo, args.sha, api=os.environ.get("GITHUB_API_URL", "https://api.github.com"))
    except Refused as e:
        print(f"::error::{e}" if os.environ.get("GITHUB_ACTIONS") else e)
        return 1
    print("\n".join(f"{k}: {v}" for k, v in found.items()))
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
            f.write(f"run-id={found['run-id']}\nartifact-id={found['artifact-id']}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
