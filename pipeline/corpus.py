"""find Python repos whose tests run, pin them, and split them.

Two subcommands:

  search  GitHub search API  -> data/candidates.jsonl   (needs GITHUB_TOKEN)
  build   candidates.jsonl   -> data/repos.jsonl        (kept repos, RepoRecord)
                                data/rejected.jsonl     (dropped repos + reason)
                                data/tests/<id>.json    (stable passing test ids)

Usage:
  export GITHUB_TOKEN=...            # fine-grained token, public read-only
  python corpus.py search --created-after 2025-01-01 --max-candidatecds 300
  python corpus.py build --limit 300

WARNING: `build` runs code downloaded from GitHub (setup scripts and tests).
Run it inside WSL/Docker/a VM, never on a machine with secrets in reach.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

import sandbox

DATA = Path("data")
WORK = Path("work")  # clones and virtual environments (big, not versioned)

TEST_EXTRAS = ("test", "tests", "testing", "dev")
REQ_FILES = ("requirements-test.txt", "requirements_test.txt", "test-requirements.txt",
             "requirements-dev.txt", "requirements_dev.txt", "requirements.txt")
HEAVY_PACKAGES = {"torch", "tensorflow", "tensorflow-cpu", "jax", "jaxlib", "mxnet", "paddlepaddle"}
SECRET_VAR = re.compile(r"TOKEN|SECRET|PASSWORD|PASSWD|API_KEY|ACCESS_KEY|PRIVATE_KEY|CREDENTIAL")
TEST_PATH = re.compile(r"(^|/)(tests?/.*\.py|test_[^/]*\.py|[^/]*_test\.py)$")


# ---------------------------------------------------------------- data types

@dataclass
class Candidate:
    """A repo that passed the cheap metadata checks (no code run yet)."""
    name: str               # "owner/repo"
    url: str                # https clone URL
    default_branch: str
    created_at: str | None  # ISO 8601 string; JSON has no date type
    license: str | None     # SPDX id, e.g. "MIT"
    stars: int


@dataclass
class RepoRecord:
    """A repo that is installed, tested and kept. One line of data/repos.jsonl."""
    name: str
    url: str
    commit_sha: str               # the exact commit everything else refers to
    created_at: str | None
    license: str | None
    stars: int
    python: str                   # interpreter version used, e.g. "3.12"
    install_steps: list[list[str]] = field(default_factory=list)  # replayable `uv pip install` args
    n_deps: int = 0               # packages installed in the env
    n_tests: int = 0              # tests that passed on every repeat
    test_runtime_s: float = 0.0   # slowest full-suite wall time over the repeats
    split: str = "train"          # "train" | "test", by repo


def repo_id(name: str) -> str:
    """Filesystem-safe id: 'owner/repo' -> 'owner__repo'."""
    return name.replace("/", "__")


def append_jsonl(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(obj) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ---------------------------------------------------------------- step 1: search

def github_get(path: str, token: str, params: dict | None = None) -> dict:
    url = "https://api.github.com/" + path
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    })
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            rate_limited = e.code == 429 or (e.code == 403 and e.headers.get("X-RateLimit-Remaining") == "0")
            if rate_limited:  # wait for the rate-limit window to reset
                reset = int(e.headers.get("X-RateLimit-Reset", time.time() + 60))
                time.sleep(max(5, reset - time.time() + 1))
                continue
            if e.code >= 500:  # transient server error
                time.sleep(5 * (attempt + 1))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            # network hiccup (timeout, reset, DNS): back off and retry
            print(f"  network error ({e.__class__.__name__}), retry {attempt + 1}/5")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"GitHub API kept refusing {path}")


def looks_testable(name: str, branch: str, token: str, max_py_files: int) -> tuple[bool, str]:
    """Cheap check on the file list, before cloning anything."""
    tree = github_get(f"repos/{name}/git/trees/{urllib.parse.quote(branch)}", token, {"recursive": "1"})
    if tree.get("truncated"):
        return False, "tree too large"
    paths = [t["path"] for t in tree["tree"] if t["type"] == "blob"]
    if not any(p in paths for p in ("pyproject.toml", "setup.py", "setup.cfg")):
        return False, "not an installable package"
    if not any(TEST_PATH.search(p) for p in paths):
        return False, "no test files"
    n_py = sum(p.endswith(".py") for p in paths)
    if n_py > max_py_files:
        return False, f"too big ({n_py} .py files)"
    return True, "ok"


def cmd_search(args: argparse.Namespace) -> None:
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        sys.exit("Set GITHUB_TOKEN (a read-only token is enough).")
    out = DATA / "candidates.jsonl"
    seen = {c["name"] for c in read_jsonl(out)}
    kept = len(seen)
    # GitHub search returns at most 1000 results per query, and one license per query.
    for lic in args.licenses:
        q = (f"language:Python created:>={args.created_after} stars:{args.min_stars}..{args.max_stars} "
             f"license:{lic} fork:false archived:false size:<={args.max_size_kb}")
        for page in range(1, 11):
            res = github_get("search/repositories", token,
                             {"q": q, "sort": "stars", "order": "desc", "per_page": 100, "page": page})
            items = res.get("items", [])
            for it in items:
                if it["full_name"] in seen:
                    continue
                seen.add(it["full_name"])
                ok, why = looks_testable(it["full_name"], it["default_branch"], token, args.max_py_files)
                if not ok:
                    print(f"  skip {it['full_name']}: {why}")
                    continue
                cand = Candidate(name=it["full_name"], url=it["clone_url"],
                                 default_branch=it["default_branch"], created_at=it["created_at"],
                                 license=(it.get("license") or {}).get("spdx_id"),
                                 stars=it["stargazers_count"])
                append_jsonl(out, asdict(cand))
                kept += 1
                print(f"+ {cand.name} ({cand.stars} stars, {cand.created_at[:10]})")
                if kept >= args.max_candidates:
                    return
            time.sleep(2.5)  # search API: 30 requests/min with a token
            if len(items) < 100:
                break


# ---------------------------------------------------------------- step 2-4: build

def run(cmd: list[str], cwd: Path | None = None, timeout: int = 600) -> subprocess.CompletedProcess:
    """Run a command with secrets removed from its environment.

    Like subprocess.run(capture_output=True, text=True, timeout=timeout), through
    sandbox.run_captured without resource limits (git, uv and the build's test runs): a launcher
    in its own session stands between us and the command, so a test that signals its parent or
    its process group cannot stop the build, and the whole group is killed at the end, so nothing
    the command started outlives it. Raises subprocess.TimeoutExpired at the time limit.
    """
    env = {k: v for k, v in os.environ.items() if not SECRET_VAR.search(k.upper())}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return sandbox.run_captured(cmd, cwd, env, timeout, sandbox.NO_LIMITS)


def clone_pinned(cand: Candidate, dest: Path) -> str:
    """Shallow clone of the default branch; returns the commit SHA we pin to."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = run(["git", "clone", "--depth", "1", "--branch", cand.default_branch, cand.url, str(dest)], timeout=300)
    if r.returncode != 0:
        raise RuntimeError("clone failed: " + r.stderr[-300:])
    return run(["git", "rev-parse", "HEAD"], cwd=dest).stdout.strip()


def plan_install(repo: Path) -> list[list[str]]:
    """Decide which `uv pip install` calls install the package plus its test dependencies."""
    steps: list[list[str]] = []
    extras: list[str] = []
    groups: list[str] = []
    pyproject = repo / "pyproject.toml"
    if pyproject.exists():
        try:
            meta = tomllib.loads(pyproject.read_text())
        except tomllib.TOMLDecodeError:
            meta = {}
        opt = meta.get("project", {}).get("optional-dependencies", {}) or {}
        extras = [e for e in TEST_EXTRAS if e in opt]
        dep_groups = meta.get("dependency-groups", {}) or {}  # PEP 735
        groups = [g for g in TEST_EXTRAS if g in dep_groups]
    target = "." + (f"[{','.join(extras)}]" if extras else "")
    steps.append(["-e", target])
    for g in groups:
        steps.append(["--group", g])
    for req in REQ_FILES:
        if (repo / req).exists():
            steps.append(["-r", req])
    steps.append(["pytest", "pytest-timeout", "pytest-reportlog"])
    return steps


def make_env(repo: Path, env: Path, python: str) -> tuple[Path, list[list[str]]]:
    if env.exists():
        shutil.rmtree(env)
    r = run(["uv", "venv", str(env), "--python", python, "--quiet"])
    if r.returncode != 0:
        raise RuntimeError("venv failed: " + r.stderr[-300:])
    py = env / "Scripts" / "python.exe" if os.name == "nt" else env / "bin" / "python"
    steps = plan_install(repo)
    for step in steps:
        r = run(["uv", "pip", "install", "--python", str(py.absolute()), "--quiet", *step], cwd=repo, timeout=900)
        if r.returncode != 0:
            raise RuntimeError(f"install {' '.join(step)} failed: " + r.stderr[-300:])
    return py, steps


def installed_packages(py: Path) -> set[str]:
    r = run(["uv", "pip", "list", "--python", str(py.absolute()), "--format", "json"])
    return {p["name"].lower() for p in json.loads(r.stdout or "[]")}


def run_tests(repo: Path, py: Path, log: Path, timeout: int) -> tuple[set[str], float]:
    """Run the whole suite once. Returns (ids of passed tests, wall time in seconds)."""
    log.unlink(missing_ok=True)
    cmd = [str(py.absolute()), "-m", "pytest", "-q", "-p", "no:cacheprovider",
           "-o", "addopts=",            # ignore repo-configured flags (e.g. --cov) that need extra plugins
           "--timeout=30",              # per-test limit, kills hanging tests
           f"--report-log={log.resolve()}"]
    t0 = time.monotonic()
    try:
        run(cmd, cwd=repo, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"suite exceeded {timeout}s")
    wall = time.monotonic() - t0
    if not log.exists():
        raise RuntimeError("pytest produced no report (collection crashed?)")
    # A test passes if its setup, call and teardown phases all passed.
    phases: dict[str, list[str]] = {}
    for line in log.read_text().splitlines():
        ev = json.loads(line)
        if ev.get("$report_type") == "TestReport":
            phases.setdefault(ev["nodeid"], []).append(ev["outcome"])
    passed = {nid for nid, outs in phases.items() if len(outs) == 3 and all(o == "passed" for o in outs)}
    return passed, wall


def assign_split(name: str, test_fraction: float) -> str:
    """Deterministic split by repo: same name -> same split, on any machine, in any order."""
    h = int(hashlib.sha256(name.encode()).hexdigest(), 16) % 10_000
    return "test" if h < test_fraction * 10_000 else "train"


def build_one(cand: Candidate, args: argparse.Namespace) -> RepoRecord:
    rid = repo_id(cand.name)
    repo, env = WORK / "repos" / rid, WORK / "envs" / rid
    sha = clone_pinned(cand, repo)
    # Cheap pre-check on dependency files, so we don't download e.g. torch just to reject it.
    dep_text = " ".join((repo / f).read_text(errors="ignore").lower()
                        for f in ("pyproject.toml", "setup.py", "setup.cfg", *REQ_FILES) if (repo / f).exists())
    if heavy := {h for h in HEAVY_PACKAGES if re.search(rf"[\"'\s,\[]{re.escape(h)}\b", dep_text)}:
        raise RuntimeError(f"heavy dependencies declared: {sorted(heavy)}")
    py, steps = make_env(repo, env, args.python)

    pkgs = installed_packages(py)
    if heavy := pkgs & HEAVY_PACKAGES:
        raise RuntimeError(f"heavy dependencies: {sorted(heavy)}")
    if len(pkgs) > args.max_deps:
        raise RuntimeError(f"{len(pkgs)} packages > {args.max_deps}")

    # Run the suite several times; keep only tests that pass every time (drops flaky tests).
    stable: set[str] | None = None
    slowest = 0.0
    for i in range(args.repeats):
        passed, wall = run_tests(repo, py, WORK / "logs" / f"{rid}.{i}.jsonl", timeout=args.suite_timeout)
        stable = passed if stable is None else stable & passed
        slowest = max(slowest, wall)
    assert stable is not None
    if slowest > args.max_runtime:
        raise RuntimeError(f"suite takes {slowest:.0f}s > {args.max_runtime}s")
    if len(stable) < args.min_tests:
        raise RuntimeError(f"only {len(stable)} stable passing tests")

    test_file = DATA / "tests" / f"{rid}.json"
    test_file.parent.mkdir(parents=True, exist_ok=True)
    test_file.write_text(json.dumps(sorted(stable), indent=0))

    return RepoRecord(name=cand.name, url=cand.url, commit_sha=sha, created_at=cand.created_at,
                      license=cand.license, stars=cand.stars, python=args.python,
                      install_steps=steps, n_deps=len(pkgs), n_tests=len(stable),
                      test_runtime_s=round(slowest, 2), split=assign_split(cand.name, args.test_fraction))


def cmd_build(args: argparse.Namespace) -> None:
    # A missing tool would make every repo fail with the same error and fill rejected.jsonl.
    missing = [t for t in ("git", "uv") if shutil.which(t) is None]
    if missing:
        sys.exit(f"Not found on PATH: {', '.join(missing)}. Install them first (uv: https://docs.astral.sh/uv/).")
    done ={r["name"] for r in read_jsonl(DATA / "repos.jsonl")} | \
           {r["name"] for r in read_jsonl(DATA / "rejected.jsonl")}
    cands = [Candidate(**c) for c in read_jsonl(Path(args.candidates))][: args.limit]
    for cand in cands:
        if cand.name in done:
            continue
        t0 = time.monotonic()
        try:
            rec = build_one(cand, args)
            append_jsonl(DATA / "repos.jsonl", asdict(rec))
            print(f"KEEP {cand.name}: {rec.n_tests} tests, {rec.test_runtime_s}s, {rec.split}")
        except Exception as e:  # any failure = reject, with the reason recorded
            append_jsonl(DATA / "rejected.jsonl", {"name": cand.name, "reason": str(e)[:300]})
            print(f"DROP {cand.name}: {str(e)[:120]}  ({time.monotonic() - t0:.0f}s)")
            if not args.keep_failed:
                shutil.rmtree(WORK / "repos" / repo_id(cand.name), ignore_errors=True)
                shutil.rmtree(WORK / "envs" / repo_id(cand.name), ignore_errors=True)


# ---------------------------------------------------------------- CLI

def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search", help="GitHub search -> data/candidates.jsonl")
    s.add_argument("--created-after", default="2025-01-01", help="after the base model's training cutoff")
    s.add_argument("--min-stars", type=int, default=10)
    s.add_argument("--max-stars", type=int, default=2000)
    s.add_argument("--licenses", nargs="+", default=["mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause"])
    s.add_argument("--max-size-kb", type=int, default=20_000)
    s.add_argument("--max-py-files", type=int, default=300)
    s.add_argument("--max-candidates", type=int, default=300)
    s.set_defaults(func=cmd_search)

    b = sub.add_parser("build", help="clone, install, test -> data/repos.jsonl")
    b.add_argument("--candidates", default=str(DATA / "candidates.jsonl"))
    b.add_argument("--limit", type=int, default=10_000)
    b.add_argument("--python", default="3.12")
    b.add_argument("--max-deps", type=int, default=60)
    b.add_argument("--repeats", type=int, default=2)
    b.add_argument("--suite-timeout", type=int, default=300)
    b.add_argument("--max-runtime", type=float, default=60.0)
    b.add_argument("--min-tests", type=int, default=10)
    b.add_argument("--test-fraction", type=float, default=0.2)
    b.add_argument("--keep-failed", action="store_true", help="keep clones of rejected repos for debugging")
    b.set_defaults(func=cmd_build)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
