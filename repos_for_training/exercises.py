"""Q4: the exercise records: every task with its probe report (Q2) and its mutation quality (Q3).

  data/tasks.jsonl --> for each task not done yet, in parallel processes:
                         probes.probe_report  (6 cheap wrong answers -> reward each)
                         mutants.quality      (up to 10 mutants -> n, k_cov, Q_raw, survivors)
                   --> data/exercises.jsonl   one line per task: all Task fields + "probes" + "quality"
                   --> summary per strategy   % of exercises fooled by a probe; Q_raw quartiles;
                                              the most frequent surviving operators

Fast mode is the default: 10 mutants per task, run on the covering tests only. --full-suite
(an audit) also runs the survivors on the repo's whole stable suite and adds k_full and Q_rel to
the records: a test that never executes the hole cannot detect a change inside it, so k_full is
almost k_cov by construction (Q_rel was 1.0 on 27 of 28 real tasks), and those runs were the
slowest part. See docs/exercises_explained.md.

No model is involved: these are properties of the task and its tests. Later steps select or
weight exercises with them (a task fooled by a probe, or with a low Q_raw, rewards shortcuts).

Resumable: a task whose id is already in data/exercises.jsonl is skipped, each record is appended
as soon as it is ready, and a task that fails is logged to data/debug/exercises_errors.jsonl
and retried on the next run. Tasks are processed in sha256 order of their ids, so a partial run
(or --limit) is a fair sample across repos.

Run it from the folder that holds data/ and work/ (in WSL: ~/repos_for_training):

  python3 exercises.py --limit 24 --workers 8     # a first sample
  python3 exercises.py --workers 8                # everything not done yet (long: use tmux)
  python3 exercises.py --summary-only             # the summary of data/exercises.jsonl
  python3 exercises.py --full-suite --max-n 20 --out data/debug/exercises_audit.jsonl   # audit
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from pathlib import Path

import mutants
import probes
import reward
from corpus import read_jsonl
from extract import DATA, Task, append_jsonl_rows

EXERCISES = DATA / "exercises.jsonl"
ERRORS = DATA / "debug" / "exercises_errors.jsonl"
MAX_N = 10  # mutants per task in the default fast mode (Q_raw then moves in steps of 0.1)


# ---------------------------------------------------------------- one exercise


def exercise_timeout(task: Task) -> float:
    """The wall-clock limit of a probe run: the same rule as a mutant run on the covering tests.

    A wrong answer can make a test wait forever (`return False` for "is it ready?" in a polling
    loop); the default 600 s of reward.score would make such a probe cost ten minutes.

    Args:
        task (Task): the task.

    Returns:
        float: max(mutants.MIN_TIMEOUT, mutants.TIMEOUT_FACTOR * task.tests_runtime_s) seconds.
    """
    return max(mutants.MIN_TIMEOUT, mutants.TIMEOUT_FACTOR * task.tests_runtime_s)


def build_exercise(row: dict, max_n: int = MAX_N, full_suite: bool = False) -> dict:
    """The exercise record of one task (runs in a worker process).

    Args:
        row (dict): a line of data/tasks.jsonl (a dict, cheap to send to another process).
        max_n (int): the most mutants.
        full_suite (bool): also measure k_full and Q_rel (the audit mode of mutants.quality).

    Returns:
        dict: all Task fields, then "probes" ({name: reward}) and "quality" (see mutants.quality:
        n, k_cov, Q_raw, survivors, error; plus k_full and Q_rel with full_suite).

    Raises:
        Exception: whatever the measurement raises (a moved checkout, a missing env, an
            isolation error); the caller logs it and the task is retried next run.
    """
    task = Task.from_dict(row)
    cache = reward.RewardCache()  # per task: the worker lives long, its memory should not grow
    report = probes.probe_report(task, timeout=exercise_timeout(task), cache=cache)
    quality = mutants.quality(task, max_n=max_n, cache=cache, full_suite=full_suite)
    return {**task.to_dict(), "probes": report, "quality": quality}


# ---------------------------------------------------------------- resuming


def repair_tail(path: Path) -> bool:
    """Drop a last line cut in the middle (the process was killed while writing it).

    Without this, the next record would be appended to the broken line, and the file would have
    an unreadable line in the middle.

    Args:
        path (Path): a JSONL file (may not exist).

    Returns:
        bool: True if something was dropped.
    """
    if not path.exists():
        return False
    data = path.read_bytes()
    if not data or data.endswith(b"\n"):
        return False
    path.write_bytes(data[:data.rfind(b"\n") + 1])  # rfind -1 (no line break at all) -> empty file
    return True


def done_ids(path: Path) -> set[str]:
    """The task ids already in the exercises file (after repairing its last line).

    Args:
        path (Path): data/exercises.jsonl.

    Returns:
        set[str]: their task ids.
    """
    if repair_tail(path):
        print(f"warning: dropped an incomplete last line of {path.as_posix()} (interrupted write)", file=sys.stderr)
    return {row["task_id"] for row in read_jsonl(path)}


def todo_order(rows: list[dict], done: set[str]) -> list[dict]:
    """The tasks still to do, in sha256 order of their ids (a fixed order that mixes the repos).

    Args:
        rows (list[dict]): every line of data/tasks.jsonl.
        done (set[str]): ids already done.

    Returns:
        list[dict]: the rows to do.
    """
    rows = [r for r in rows if r["task_id"] not in done]
    return sorted(rows, key=lambda r: hashlib.sha256(r["task_id"].encode("utf-8")).hexdigest())


# ---------------------------------------------------------------- running


def progress_line(i: int, total: int, task_id: str, record: dict | None, error: str | None,
                  started: float) -> str:
    """One line of progress: what was done, how fast, how long is left.

    Args:
        i (int): how many tasks are finished in this run.
        total (int): how many this run will do.
        task_id (str): the task just finished.
        record (dict | None): its record, or None if it failed.
        error (str | None): the failure, if any.
        started (float): time.monotonic() at the start of the run.

    Returns:
        str: e.g. "[  3/544] id  probes 1/6  Q_raw 0.8   (6.0 tasks/min, ~1h30m left)"; Q_rel is
        shown too when the record has it (--full-suite).
    """
    elapsed = time.monotonic() - started
    rate = i / elapsed * 60 if elapsed > 0 else 0.0
    left = (total - i) / rate if rate > 0 else 0.0  # minutes
    pace = f"({rate:.1f} tasks/min, ~{int(left // 60)}h{int(left % 60):02d}m left)"
    if record is None:
        return f"[{i:>4}/{total}] {task_id}  ERROR {error}  {pace}"
    passed = sum(1 for r in record["probes"].values() if r == 1.0)
    q = record["quality"]
    rel = f"  Q_rel {q['Q_rel']}" if "Q_rel" in q else ""
    return f"[{i:>4}/{total}] {task_id}  probes {passed}/{len(record['probes'])}  Q_raw {q['Q_raw']}{rel}  {pace}"


def run(rows: list[dict], out: Path, errors: Path, workers: int, max_n: int, full_suite: bool = False,
        mp_context: str | None = None, emit: Callable[[str], None] = print) -> tuple[int, int]:
    """Build the exercises of rows, appending each record (or error) as soon as it is ready.

    Args:
        rows (list[dict]): the tasks to do.
        out (Path): data/exercises.jsonl.
        errors (Path): data/debug/exercises_errors.jsonl.
        workers (int): worker processes; 1 = in this process (no pool).
        max_n (int): the most mutants per task.
        full_suite (bool): the audit mode (k_full and Q_rel), see build_exercise.
        mp_context (str | None): multiprocessing start method ("fork", "spawn", ...); None = the
            platform's default.
        emit (Callable[[str], None]): where progress lines go.

    Returns:
        tuple[int, int]: (records written, tasks failed).
    """
    started, written, failed = time.monotonic(), 0, 0

    def finish(row: dict, get: Callable[[], dict]) -> None:
        """Store the result of one task (or its error) and print its progress line."""
        nonlocal written, failed
        try:
            record, error = get(), None
        except Exception as e:  # noqa: BLE001 - any failure of one task must not stop the others
            record, error = None, f"{type(e).__name__}: {e}"
        if record is None:
            failed += 1
            append_jsonl_rows(errors, [{"task_id": row["task_id"], "error": error}])
        else:
            written += 1
            append_jsonl_rows(out, [record])
        emit(progress_line(written + failed, len(rows), row["task_id"], record, error, started))

    if workers <= 1:
        for row in rows:
            finish(row, lambda row=row: build_exercise(row, max_n, full_suite))
        return written, failed
    context = multiprocessing.get_context(mp_context) if mp_context else None
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=context)
    try:
        futures: dict[Future, dict] = {pool.submit(build_exercise, row, max_n, full_suite): row for row in rows}
        for future in as_completed(futures):
            finish(futures[future], future.result)
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)  # the records written so far stay
        raise
    pool.shutdown()
    return written, failed


# ---------------------------------------------------------------- summary


def five_numbers(values: list[float]) -> tuple[float, float, float, float, float] | None:
    """min, p25, median, p75, max ("inclusive" quartiles, as compare_strategies.py), or None if empty."""
    if not values:
        return None
    if len(values) == 1:
        return (values[0],) * 5
    p25, median, p75 = statistics.quantiles(values, n=4, method="inclusive")
    return min(values), p25, median, p75, max(values)


def summarize(records: list[dict]) -> list[dict]:
    """Pool the exercise records per strategy, then over all strategies ("ALL").

    Args:
        records (list[dict]): lines of data/exercises.jsonl.

    Returns:
        list[dict]: one dict per strategy (sorted), then "ALL" if there are several, with:
            strategy, n, unusable (the original code failed in the sandbox: no measurement),
            fooled (usable exercises where at least one probe scores 1), q_raw / q_rel
            (five_numbers, over the tasks where they were measured; q_rel only exists in
            --full-suite records) with their counts, survivors (Counter of surviving operators).
    """
    groups: dict[str, list[dict]] = {}
    for record in records:
        groups.setdefault(record["strategy"], []).append(record)
    if len(groups) > 1:
        groups["ALL"] = records
    rows = []
    for strategy in sorted(s for s in groups if s != "ALL") + (["ALL"] if "ALL" in groups else []):
        group = groups[strategy]
        # Measured only if the original code passed its tests in the sandbox (k_cov not None);
        # otherwise every probe "fails" for the wrong reason.
        usable = [r for r in group if r["quality"]["k_cov"] is not None]
        q_raw = [r["quality"]["Q_raw"] for r in usable if r["quality"]["Q_raw"] is not None]
        q_rel = [r["quality"]["Q_rel"] for r in usable if r["quality"].get("Q_rel") is not None]
        rows.append({
            "strategy": strategy, "n": len(group), "unusable": len(group) - len(usable),
            "usable": len(usable), "fooled": sum(1 for r in usable if any(v == 1.0 for v in r["probes"].values())),
            "q_raw": five_numbers(q_raw), "n_q_raw": len(q_raw), "q_rel": five_numbers(q_rel), "n_q_rel": len(q_rel),
            "survivors": Counter(op for r in usable for op in r["quality"]["survivors"]),
        })
    return rows


def summary_lines(rows: list[dict]) -> list[str]:
    """The summary as printable lines (see summarize)."""
    lines = []
    for row in rows:
        lines.append(f"{row['strategy']}: {row['n']} exercises, {row['unusable']} unusable "
                     "(the original code fails in the sandbox)")
        pct = 100 * row["fooled"] / row["usable"] if row["usable"] else 0.0
        lines.append(f"  some probe passes: {row['fooled']}/{row['usable']} ({pct:.1f} %)")
        for name in ("q_raw", "q_rel"):
            values = row[name]
            label = "Q_raw" if name == "q_raw" else "Q_rel"
            if values is None and name == "q_rel":
                continue  # fast-mode records have no Q_rel: nothing to say
            if values is None:
                lines.append(f"  {label}: not measured")
            else:
                lines.append(f"  {label}  min {values[0]:.2f}  p25 {values[1]:.2f}  median {values[2]:.2f}  "
                             f"p75 {values[3]:.2f}  max {values[4]:.2f}   ({row['n_' + name]} tasks)")
        total = sum(row["survivors"].values())
        top = ", ".join(f"{op} {k} ({100 * k / total:.0f} %)" for op, k in row["survivors"].most_common())
        lines.append(f"  surviving operators: {top or 'none'}")
    return lines


# ---------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> None:
    """Build the missing exercise records, then print the summary of the whole file.

    Args:
        argv (list[str] | None): the arguments (default: sys.argv[1:]).

    Raises:
        SystemExit: if there is no task file, or on Ctrl+C (after the records written so far).
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", default=str(DATA / "tasks.jsonl"))
    p.add_argument("--out", default=str(EXERCISES))
    p.add_argument("--errors", default=str(ERRORS), help="where failed tasks are logged")
    p.add_argument("--workers", type=int, default=4, help="worker processes = pytest runs at a time (default 4)")
    p.add_argument("--limit", type=int, default=None, help="do at most this many tasks in this run")
    p.add_argument("--max-n", type=int, default=MAX_N, help=f"mutants per task (default {MAX_N})")
    p.add_argument("--full-suite", action="store_true",
                   help="audit: also run the survivors on the whole stable suite (adds k_full and Q_rel; slow)")
    p.add_argument("--summary-only", action="store_true", help="only print the summary of --out")
    args = p.parse_args(argv)
    out, errors = Path(args.out), Path(args.errors)

    if not args.summary_only:
        tasks_path = Path(args.tasks)
        if not tasks_path.exists():
            sys.exit(f"error: {tasks_path.as_posix()} not found (run extract.py run first, from this folder)")
        rows = read_jsonl(tasks_path)
        done = done_ids(out)
        todo = todo_order(rows, done)[:args.limit]
        print(f"{len(rows)} tasks: {len(done & {r['task_id'] for r in rows})} already done, {len(todo)} to do now, "
              f"{args.workers} worker(s)", flush=True)
        try:
            written, failed = run(todo, out, errors, args.workers, args.max_n, args.full_suite,
                                  emit=lambda line: print(line, flush=True))
        except KeyboardInterrupt:
            sys.exit(f"\ninterrupted: the records written so far are in {out.as_posix()}; rerun to resume")
        print(f"-> {written} records written to {out.as_posix()}, {failed} failed"
              + (f" (see {errors.as_posix()}; they are retried next run)" if failed else ""))
    records = read_jsonl(out) if out.exists() else []
    print(f"\nsummary of {out.as_posix()}:")
    for line in summary_lines(summarize(records)) or ["  (no exercise yet)"]:
        print(line)


if __name__ == "__main__":
    main()
