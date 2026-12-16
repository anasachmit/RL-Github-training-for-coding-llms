"""Part C: compare the holes.py strategies on the corpus -> data/strategy_report.csv.

For every repo of data/repos.jsonl (or --repo) and every strategy (or --strategies), it measures:
  - how many holes the strategy proposes, and how many pass B2 (invariants + length filter);
  - the % of those with |T_f| > 0 (some stable test executes them, B3);
  - the % verified: on a sample of covered holes, the % whose tests pass on the real code and
    fail on the `pass` stub (B4);
  - the length distribution of the B2 holes (lines; median characters).
One row per (repo, strategy), plus one "ALL" row per strategy pooled over every repo.

It reuses extract.py for every step (called as extract.<name>, so nothing is duplicated) and
needs B1's coverage data, which it measures when work/cov/<id>.coverage does not exist yet.

Run it like extract.py, from the folder that holds data/ and work/ (in WSL: ~/repos_for_training):

  python3 /mnt/c/.../repos_for_training/compare_strategies.py --repo he-yufeng/CoreCoder

WARNING: the verification sample runs the repos' tests (code from GitHub): run it inside WSL.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import extract
from corpus import RepoRecord, read_jsonl
from holes import STRATEGIES

REPORT = extract.DATA / "strategy_report.csv"
CACHE = extract.DATA / "debug" / "strategy_rows.jsonl"  # one finished (repo, strategy) row per line

# Columns of the CSV, in order. Cache rows also keep the raw lengths ("lengths", "chars") so the
# pooled ALL rows can compute real quantiles over every hole.
COLUMNS = [
    "repo", "split", "strategy",
    "n_files", "n_holes", "n_length_ok",
    "n_covered", "pct_covered",
    "n_verify_examined", "n_verify_kept", "n_verify_capped", "pct_verified",
    "lines_min", "lines_p25", "lines_median", "lines_p75", "lines_max", "lines_mean", "chars_median",
    "seconds",
]


def pct(part: int, whole: int) -> float | None:
    """Return part / whole as a percentage with one decimal, or None when whole is 0.

    Args:
        part (int): the count of interest.
        whole (int): the total.

    Returns:
        float | None: e.g. 25.0 for (1, 4); None for (0, 0) (no data, which is not 0 %).
    """
    return round(100 * part / whole, 1) if whole else None


def length_stats(lengths: list[int]) -> dict[str, float | int | None]:
    """Summarise hole lengths (in lines).

    Args:
        lengths (list[int]): n_lines of every hole.

    Returns:
        dict[str, float | int | None]: lines_min, lines_p25, lines_median, lines_p75, lines_max,
            lines_mean; all None for an empty list.
    """
    keys = ["lines_min", "lines_p25", "lines_median", "lines_p75", "lines_max", "lines_mean"]
    if not lengths:
        return dict.fromkeys(keys)
    if len(lengths) == 1:  # statistics.quantiles needs at least 2 values
        p25 = median = p75 = lengths[0]
    else:
        # "inclusive": quartiles stay within [min, max] even for tiny samples (the default
        # "exclusive" method can extrapolate beyond the data with 2 or 3 values).
        p25, median, p75 = statistics.quantiles(lengths, n=4, method="inclusive")
    values = [min(lengths), p25, median, p75, max(lengths), round(statistics.fmean(lengths), 2)]
    return dict(zip(keys, values))


def ensure_coverage(record: RepoRecord, paths: extract.RepoPaths, suite_timeout: int) -> extract.CoverageMap:
    """Load B1's coverage map, measuring it first if work/cov/<id>.coverage does not exist.

    Args:
        record (RepoRecord): the repo.
        paths (extract.RepoPaths): its paths.
        suite_timeout (int): seconds for the test suite under coverage, if it must run.

    Returns:
        extract.CoverageMap: restricted to the repo's stable tests.

    Raises:
        RuntimeError: if measuring coverage fails.
    """
    if not paths.coverage.exists():
        print(f"  measuring coverage of {record.name} (B1) ...", flush=True)
        extract.install_coverage(paths, extract.coverage_version())
        extract.run_coverage(paths, suite_timeout)
    return extract.load_coverage_map(paths.coverage, paths.repo, extract.load_stable_tests(paths))


def compare_one(record: RepoRecord, paths: extract.RepoPaths, cmap: extract.CoverageMap, strategy: str,
                limits: extract.Limits, verify_sample: int, max_covering: int | None, timeout: int) -> dict:
    """Measure one strategy on one repo.

    Args:
        record (RepoRecord): the repo.
        paths (extract.RepoPaths): its paths.
        cmap (extract.CoverageMap): its coverage map (B1).
        strategy (str): a key of holes.STRATEGIES.
        limits (extract.Limits): the B2 length filter.
        verify_sample (int): how many covered holes to verify (0 = none), in B4's order.
        max_covering (int | None): skip holes with more covering tests in the sample (None = no cap).
        timeout (int): seconds per pytest run.

    Returns:
        dict: the row (every COLUMNS key) plus "lengths" and "chars", the raw values of the B2
            holes, for the pooled rows.

    Raises:
        RuntimeError: if the checkout is not clean before or after the verification sample.
    """
    t0 = time.monotonic()
    holes_result = extract.find_holes(paths, strategy, limits)  # B2
    covered, _ = extract.find_covered(cmap, holes_result.kept)  # B3
    verdicts = []
    if verify_sample > 0 and covered:  # B4 on the first verify_sample holes of the sha256 order
        verdicts = extract.verify_repo(paths, paths.rid, covered, limit=verify_sample, max_per_repo=10**9,
                                       max_covering=max_covering, timeout=timeout)
    capped = sum(v.reason == "verify: too many covering tests" for v in verdicts)
    examined = len(verdicts) - capped  # holes whose tests were actually run
    kept = sum(v.kept for v in verdicts)
    lengths = [fh.hole.end - fh.hole.start + 1 for fh in holes_result.kept]
    chars = [len(fh.target) for fh in holes_result.kept]
    return {
        "repo": record.name, "split": record.split, "strategy": strategy,
        "n_files": holes_result.n_files, "n_holes": holes_result.n_holes, "n_length_ok": len(holes_result.kept),
        "n_covered": len(covered), "pct_covered": pct(len(covered), len(holes_result.kept)),
        "n_verify_examined": examined, "n_verify_kept": kept, "n_verify_capped": capped,
        "pct_verified": pct(kept, examined),
        **length_stats(lengths), "chars_median": statistics.median(chars) if chars else None,
        "seconds": round(time.monotonic() - t0, 1),
        "lengths": lengths, "chars": chars,
    }


def pooled_rows(rows: list[dict]) -> list[dict]:
    """Pool the per-repo rows of each strategy into one "ALL" row.

    Counts are summed and the percentages recomputed from the sums (so a big repo weighs more
    than a small one, as each hole counts once); length statistics are computed over every hole
    of every repo, not averaged per repo.

    Args:
        rows (list[dict]): per-(repo, strategy) rows from compare_one (with "lengths", "chars").

    Returns:
        list[dict]: one row per strategy, repo "ALL", in strategy name order.
    """
    pooled = []
    for strategy in sorted({r["strategy"] for r in rows}):
        group = [r for r in rows if r["strategy"] == strategy]

        def total(key: str) -> int:
            return sum(r[key] for r in group)

        lengths = [n for r in group for n in r["lengths"]]
        chars = [n for r in group for n in r["chars"]]
        pooled.append({
            "repo": "ALL", "split": "", "strategy": strategy,
            "n_files": total("n_files"), "n_holes": total("n_holes"), "n_length_ok": total("n_length_ok"),
            "n_covered": total("n_covered"), "pct_covered": pct(total("n_covered"), total("n_length_ok")),
            "n_verify_examined": total("n_verify_examined"), "n_verify_kept": total("n_verify_kept"),
            "n_verify_capped": total("n_verify_capped"),
            "pct_verified": pct(total("n_verify_kept"), total("n_verify_examined")),
            **length_stats(lengths), "chars_median": statistics.median(chars) if chars else None,
            "seconds": round(sum(r["seconds"] for r in group), 1),
        })
    return pooled


def write_report(rows: list[dict], path: Path) -> None:
    """Write the CSV report: the per-repo rows, then the pooled ALL rows.

    Args:
        rows (list[dict]): per-(repo, strategy) rows (extra keys such as "lengths" are ignored).
        path (Path): the CSV file; its folder is created if needed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # newline="": the csv module writes its own line endings ("\r\n" by the CSV standard); without
    # it, Windows text mode would turn them into "\r\r\n".
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["repo"], r["strategy"])))
        writer.writerows(pooled_rows(rows))


def print_summary(rows: list[dict]) -> None:
    """Print the pooled comparison, one line per strategy.

    Args:
        rows (list[dict]): per-(repo, strategy) rows.
    """
    print(f"{'strategy':22} {'holes':>6} {'len ok':>6} {'%cov':>6} {'%verif':>7} {'(n)':>5} "
          f"{'lines p25/med/p75':>18}")
    for r in pooled_rows(rows):
        def show(value: object) -> str:
            return "-" if value is None else str(value)

        quartiles = "/".join(show(r[k]) for k in ["lines_p25", "lines_median", "lines_p75"])
        print(f"{r['strategy']:22} {r['n_holes']:6} {r['n_length_ok']:6} {show(r['pct_covered']):>6} "
              f"{show(r['pct_verified']):>7} {r['n_verify_examined']:5} {quartiles:>18}")


def main(argv: list[str] | None = None) -> None:
    """Parse the command line, measure every (repo, strategy) not cached yet, write the report.

    Args:
        argv (list[str] | None): the arguments (None = sys.argv[1:]); a parameter for the tests.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", default=None, help="only this repo (default: every repo of data/repos.jsonl)")
    p.add_argument("--strategies", nargs="+", default=sorted(STRATEGIES), choices=sorted(STRATEGIES))
    defaults = extract.Limits()
    p.add_argument("--min-lines", type=int, default=defaults.min_lines)
    p.add_argument("--max-lines", type=int, default=defaults.max_lines)
    p.add_argument("--max-chars", type=int, default=defaults.max_chars)
    p.add_argument("--verify-sample", type=int, default=20, help="covered holes to verify per repo and "
                   "strategy (0 = skip verification)")
    p.add_argument("--max-covering", type=int, default=None, help="skip sample holes with more covering tests")
    p.add_argument("--timeout", type=int, default=600, help="seconds per pytest run")
    p.add_argument("--suite-timeout", type=int, default=900, help="seconds for the suite under coverage (B1)")
    p.add_argument("--fresh", action="store_true", help="ignore the cached rows and measure everything again")
    args = p.parse_args(argv)

    try:
        extract.check_tools()  # a missing tool must stop everything, not skip every repo one by one
        records = [extract.load_record(args.repo)] if args.repo else \
            [RepoRecord(**row) for row in read_jsonl(extract.DATA / "repos.jsonl")]
    except (LookupError, RuntimeError) as e:
        sys.exit(f"error: {e}")
    limits = extract.Limits(min_lines=args.min_lines, max_lines=args.max_lines, max_chars=args.max_chars)
    if args.fresh:
        CACHE.unlink(missing_ok=True)
    cached = {(r["repo"], r["strategy"]): r for r in read_jsonl(CACHE)}

    for record in records:
        todo = [s for s in args.strategies if (record.name, s) not in cached]
        if not todo:
            continue
        print(f"{record.name}: {len(todo)} strategies to measure", flush=True)
        paths = extract.repo_paths(record.name)
        try:
            cmap = ensure_coverage(record, paths, args.suite_timeout)
        except Exception as e:  # one broken repo must not stop the comparison
            print(f"  skipped: {type(e).__name__}: {e}")
            continue
        for strategy in todo:
            row = compare_one(record, paths, cmap, strategy, limits, args.verify_sample, args.max_covering,
                              args.timeout)
            extract.append_jsonl_rows(CACHE, [row])  # cached at once: an interruption loses one row at most
            cached[(record.name, strategy)] = row
            print(f"  {strategy:22} {row['n_length_ok']:4} holes, {row['pct_covered']}% covered, "
                  f"{row['pct_verified']}% verified (of {row['n_verify_examined']}) in {row['seconds']:.0f}s",
                  flush=True)

    names = {r.name for r in records}
    rows = [r for (repo, strategy), r in cached.items() if repo in names and strategy in args.strategies]
    write_report(rows, REPORT)
    print_summary(rows)
    print(f"-> {REPORT}")


if __name__ == "__main__":
    main()
