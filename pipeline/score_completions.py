"""Pilot step 3c: score sampled completions with the reward and the oracle, then summarize.

  data/completions_<model>.jsonl  {"task_id", "i", "text", "finish_reason"}  (kaggle/generate.ipynb)
  + data/prompts_<model>.jsonl     the spec each prompt was rendered with (extract_body needs it)
  + data/exercises.jsonl           the tasks, with their probes and Q_raw
  --> one job per task, in worker processes:
        body   = prompts.extract_body(text, task, spec)
        reward = reward.score(task, body)          time limit: exercises.exercise_timeout(task)
        agree  = oracle.check(task, body)          (--oracle rewarded: only where reward = 1)
        identical bodies of a task are scored once
  --> data/rollouts_<model>.jsonl  {"task_id", "i", "body", "reward", "oracle_agree",
                                    "finish_reason", "text_sha", "info"}
  --> summary, printed and written to data/pilot_summary_<model>.json:
        p_hat per task (mean reward of its completions): distribution, share with 0 < p_hat < 1,
          overall, by prompt format (fim / chat) and by hole size (n_target_lines 1-3, 4-7,
          8-15, 16+; also within each format)
        false-positive rate P(oracle disagrees | reward = 1), on ORACLE-VALID tasks only (the
          oracle disagrees with `pass`, see oracle.validity): overall, by Q_raw quartile, by
          probe status (some probe passes, or none) and by prompt format; the excluded tasks
          are counted by reason
          also by probe status x Q_raw quartile (one table) and by hole size
        the share of completions cut at max_tokens (finish_reason "length"), overall and by format
        completions with no usable code (extract_body gave ""), by format and by finish_reason, and
          why (prompts.no_code_cause: empty, only comments, not Python, unfinished, syntax error...)
          with 3 examples per format / finish reason

<model> comes from the completions file's name (completions_<model>.jsonl, written by the
notebook for the model it actually ran): rollouts and summary of two models never overwrite
each other. Several models can share one prompts file (prompts.prompts_slug) and the oracle's
records (they do not depend on the model).

Resumable: a task whose completions are all in the rollouts file is skipped; each task's rows
are appended as soon as it is done; a task that fails is logged to data/debug/score_errors.jsonl
and retried on the next run. A rollout made from ANOTHER completion with the same (task_id, i)
stops the run (stale_rollouts): on 2026-12-22 the 20 tasks of a trial run were "resumed" from
the trial's rollouts and never scored on the full run's completions. Each rollout keeps the
sha256 of its completion's text (text_sha); an older rollout without it is checked by
extracting its body again.

Run it from the folder that holds data/ and work/ (in WSL: ~/repos_for_training):

  python3 score_completions.py --workers 8          # the files of config.yaml's model
  python3 score_completions.py --workers 8 --completions data/completions_Qwen2.5-Coder-3B.jsonl
  python3 score_completions.py --summary-only --completions data/completions_Qwen2.5-Coder-3B.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import sys
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from pathlib import Path

import oracle
import prompts
import reward
from corpus import read_jsonl
from exercises import exercise_timeout, five_numbers, repair_tail
from extract import DATA, append_jsonl_rows
from oracle import task_of, usable
from prompts import PromptSpec

ERRORS = DATA / "debug" / "score_errors.jsonl"
OUTPUT_KEPT = 500  # characters of pytest's output kept per rollout (the reward keeps 2000)
# p_hat histogram: (label, low, high), low < p_hat <= high; 0 and 1 have their own bins.
P_HAT_BINS = (("0", -1.0, 0.0), ("(0, 0.25]", 0.0, 0.25), ("(0.25, 0.5]", 0.25, 0.5),
              ("(0.5, 0.75]", 0.5, 0.75), ("(0.75, 1)", 0.75, 0.999999), ("1", 0.999999, 1.0))
# Hole size buckets: (label, fewest lines, most lines) of n_target_lines.
SIZE_BUCKETS = (("1-3", 1, 3), ("4-7", 4, 7), ("8-15", 8, 15), ("16+", 16, 10 ** 9))


def default_paths(config: dict | None = None) -> dict[str, Path]:
    """The default inputs: completions of config.yaml's model, and the prompts file of its series and kind."""
    return {"completions": DATA / f"completions_{prompts.model_slug(config)}.jsonl",
            "prompts": DATA / f"prompts_{prompts.prompts_slug(config)}.jsonl"}


def completions_slug(completions: Path) -> str:
    """The model name in a completions file's name: completions_<slug>.jsonl -> <slug> (else the stem)."""
    stem = completions.stem
    return stem[len("completions_"):] if stem.startswith("completions_") and len(stem) > len("completions_") else stem


def output_paths(completions: Path) -> dict[str, Path]:
    """The rollouts and summary files of a completions file, next to it, named after its model.

    Args:
        completions (Path): e.g. data/completions_Qwen2.5-Coder-3B.jsonl.

    Returns:
        dict[str, Path]: {"rollouts": data/rollouts_Qwen2.5-Coder-3B.jsonl,
        "summary": data/pilot_summary_Qwen2.5-Coder-3B.json}.
    """
    slug = completions_slug(completions)
    return {"rollouts": completions.parent / f"rollouts_{slug}.jsonl",
            "summary": completions.parent / f"pilot_summary_{slug}.json"}


# ---------------------------------------------------------------- scoring one task


def text_sha(text: str) -> str:
    """The first 16 hex digits of the sha256 of a completion's text (stored in its rollout)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def compact(info: dict) -> dict:
    """reward.score's info without most of pytest's output (thousands of rows are kept)."""
    return {**info, "output": info["output"][-OUTPUT_KEPT:]}


def score_task(row: dict, spec: dict, completions: list[tuple[int, str, str | None]], calls_dir: str,
               oracle_mode: str = "all") -> list[dict]:
    """Score every completion of one task (runs in a worker process).

    Args:
        row (dict): the task's line of data/exercises.jsonl.
        spec (dict): its prompt's spec (data/prompts_<model>.jsonl).
        completions (list[tuple[int, str, str | None]]): (i, raw text, finish_reason), sorted by i.
        calls_dir (str): the oracle's calls folder.
        oracle_mode (str): "all" = check every completion; "rewarded" = only those with reward 1.

    Returns:
        list[dict]: one rollout per completion: task_id, i, body, reward, oracle_agree,
        finish_reason (as the sampler gave it, None if unknown), info ({"reward": reward.score's
        info, "oracle": check's n_calls, mismatch, reason}).

    Raises:
        Exception: a checkout that no longer matches the task, a missing env...; the caller logs
            it and the task is retried next run.
    """
    task, prompt_spec = task_of(row), PromptSpec(**spec)
    cache = reward.RewardCache()  # per task: the worker lives long
    timeout = exercise_timeout(task)
    bodies = {i: prompts.extract_body(text, task, prompt_spec) for i, text, _ in completions}
    texts = {i: text_sha(text) for i, text, _ in completions}
    results: dict[str, tuple[float, dict, dict]] = {}
    for body in dict.fromkeys(bodies.values()):  # each distinct body once, in order
        value, info = reward.score(task, body, timeout=timeout, cache=cache)
        if oracle_mode == "all" or value == 1.0:
            verdict = oracle.check(task, body, Path(calls_dir))
        else:
            verdict = {"agree": None, "n_calls": 0, "mismatch": None, "reason": "not checked (reward 0)"}
        results[body] = (value, info, verdict)
    rows = []
    for i, _, finish_reason in completions:
        value, info, verdict = results[bodies[i]]
        rows.append({"task_id": task.task_id, "i": i, "body": bodies[i], "reward": value,
                     "oracle_agree": verdict["agree"], "finish_reason": finish_reason, "text_sha": texts[i],
                     "info": {"reward": compact(info),
                              "oracle": {k: verdict[k] for k in ("n_calls", "mismatch", "reason")}}})
    return rows


# ---------------------------------------------------------------- jobs and resuming


def group_completions(rows: list[dict]) -> dict[str, list[tuple[int, str, str | None]]]:
    """The completions of each task as (i, text, finish_reason), sorted by i.

    A repeated (task_id, i) keeps its first line; finish_reason is None when the file has none.
    """
    groups: dict[str, dict[int, tuple[str, str | None]]] = {}
    for row in rows:
        groups.setdefault(row["task_id"], {}).setdefault(int(row["i"]), (row["text"], row.get("finish_reason")))
    return {tid: [(i, text, finish) for i, (text, finish) in sorted(found.items())] for tid, found in groups.items()}


def done_keys(path: Path) -> set[tuple[str, int]]:
    """The (task_id, i) pairs already in the rollouts file (its cut last line repaired first)."""
    if repair_tail(path):
        print(f"warning: dropped an incomplete last line of {path.as_posix()} (interrupted write)", file=sys.stderr)
    return {(r["task_id"], int(r["i"])) for r in read_jsonl(path)}


def stale_rollouts(rollouts: list[dict], completions: dict[str, list[tuple[int, str, str | None]]],
                   specs: dict[str, dict], exercises: dict[str, dict]) -> list[tuple[str, int]]:
    """The rollouts that were NOT made from the completion now in the completions file.

    A rollout with text_sha must match the sha of the completion's text. An older one (no
    text_sha) must have the body extract_body gives for that text now. Rollouts of a completion
    that is not in the file (or whose task has no spec or exercise) are not checked.

    Args:
        rollouts (list[dict]): lines of the rollouts file.
        completions (dict): task_id -> [(i, text, finish_reason)] (group_completions).
        specs (dict): task_id -> prompt spec.
        exercises (dict): task_id -> exercise row.

    Returns:
        list[tuple[str, int]]: (task_id, i) of the stale rollouts, in file order.
    """
    texts = {(tid, i): text for tid, rows in completions.items() for i, text, _ in rows}
    stale = []
    for r in rollouts:
        key = (r["task_id"], int(r["i"]))
        if key not in texts:
            continue
        if r.get("text_sha") is not None:
            if r["text_sha"] != text_sha(texts[key]):
                stale.append(key)
        elif r["task_id"] in specs and r["task_id"] in exercises:
            body = prompts.extract_body(texts[key], task_of(exercises[r["task_id"]]), PromptSpec(**specs[r["task_id"]]))
            if body != r["body"]:
                stale.append(key)
    return stale


def make_jobs(completions: dict[str, list[tuple[int, str]]], specs: dict[str, dict], exercises: dict[str, dict],
              done: set[tuple[str, int]]) -> tuple[list[tuple[dict, dict, list[tuple[int, str]]]], Counter]:
    """The tasks still to score, and why some completions cannot be scored.

    Args:
        completions (dict): task_id -> [(i, text, finish_reason)].
        specs (dict): task_id -> spec, from the prompts file.
        exercises (dict): task_id -> exercise row.
        done (set): (task_id, i) already scored.

    Returns:
        tuple[list, Counter]: ([(exercise row, spec, completions not done)] in task id order;
        {reason: number of completions skipped}).
    """
    jobs, skipped = [], Counter()
    for tid in sorted(completions):
        todo = [c for c in completions[tid] if (tid, c[0]) not in done]
        if not todo:
            continue
        if tid not in specs:
            skipped["task not in the prompts file"] += len(todo)
        elif tid not in exercises:
            skipped["task not in the exercises file"] += len(todo)
        elif not usable(exercises[tid]):
            skipped["unusable exercise (the original code fails in the sandbox)"] += len(todo)
        else:
            jobs.append((exercises[tid], specs[tid], todo))
    return jobs, skipped


def run(jobs: list, out: Path, errors: Path, calls_dir: Path, workers: int, oracle_mode: str = "all",
        mp_context: str | None = None, emit: Callable[[str], None] = print) -> tuple[int, int]:
    """Score the jobs, appending each task's rollouts (or its error) as soon as it is done.

    Args:
        jobs (list): see make_jobs.
        out (Path): the rollouts file.
        errors (Path): where failed tasks are logged.
        calls_dir (Path): the oracle's calls folder.
        workers (int): worker processes; 1 = in this process.
        oracle_mode (str): see score_task.
        mp_context (str | None): multiprocessing start method; None = the platform's default.
        emit (Callable[[str], None]): where progress lines go.

    Returns:
        tuple[int, int]: (rollouts written, tasks failed).
    """
    started, written, failed, finished = time.monotonic(), 0, 0, 0

    def finish(job: tuple, get: Callable[[], list[dict]]) -> None:
        """Store one task's rollouts (or its error) and print a progress line."""
        nonlocal written, failed, finished
        tid = job[0]["task_id"]
        try:
            rows, error = get(), None
        except Exception as e:  # noqa: BLE001 - one broken task must not stop the others
            rows, error = None, f"{type(e).__name__}: {e}"
        finished += 1
        elapsed = time.monotonic() - started
        pace = f"({finished / elapsed * 60:.1f} tasks/min)" if elapsed > 0 else ""
        if rows is None:
            failed += 1
            append_jsonl_rows(errors, [{"task_id": tid, "error": error}])
            emit(f"[{finished:>4}/{len(jobs)}] {tid}  ERROR {error}  {pace}")
            return
        written += len(rows)
        append_jsonl_rows(out, rows)
        rewarded = sum(r["reward"] == 1.0 for r in rows)
        disagree = sum(r["reward"] == 1.0 and r["oracle_agree"] is False for r in rows)
        emit(f"[{finished:>4}/{len(jobs)}] {tid}  reward 1: {rewarded}/{len(rows)}  "
             f"oracle disagrees on {disagree} of them  {pace}")

    if workers <= 1:
        for job in jobs:
            finish(job, lambda job=job: score_task(*job, str(calls_dir), oracle_mode))
        return written, failed
    context = multiprocessing.get_context(mp_context) if mp_context else None
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=context)
    try:
        futures: dict[Future, tuple] = {pool.submit(score_task, *job, str(calls_dir), oracle_mode): job
                                        for job in jobs}
        for future in as_completed(futures):
            finish(futures[future], future.result)
    except KeyboardInterrupt:
        pool.shutdown(wait=False, cancel_futures=True)  # the rollouts written so far stay
        raise
    pool.shutdown()
    return written, failed


# ---------------------------------------------------------------- summary


def p_hat_histogram(values: list[float]) -> dict[str, int]:
    """How many tasks fall in each P_HAT_BINS bin."""
    return {label: sum(1 for v in values if low < v <= high) for label, low, high in P_HAT_BINS}


def rate(rows: list[dict]) -> dict:
    """The false-positive rate of rewarded rollouts: P(oracle disagrees | reward = 1).

    Args:
        rows (list[dict]): rollouts with reward 1.

    Returns:
        dict: n_rewarded, n_with_verdict (the oracle had an opinion), n_disagree, rate
        (n_disagree / n_with_verdict, None if no verdict).
    """
    verdicts = [r["oracle_agree"] for r in rows if r["oracle_agree"] is not None]
    disagree = sum(1 for v in verdicts if v is False)
    return {"n_rewarded": len(rows), "n_with_verdict": len(verdicts), "n_disagree": disagree,
            "rate": round(disagree / len(verdicts), 4) if verdicts else None}


def p_hat_stats(values: list[float]) -> dict:
    """five numbers, histogram, n_learnable (0 < p_hat < 1) and share_learnable of p_hat values."""
    values = sorted(values)
    learnable = sum(1 for v in values if 0.0 < v < 1.0)
    return {"n_tasks": len(values), "five_numbers": five_numbers(values), "histogram": p_hat_histogram(values),
            "n_learnable": learnable, "share_learnable": round(learnable / len(values), 4) if values else None}


def length_share(rows: list[dict]) -> dict:
    """How many rollouts were cut at max_tokens, among those whose finish_reason is known."""
    known = [r for r in rows if r.get("finish_reason") is not None]
    cut = sum(1 for r in known if r["finish_reason"] == "length")
    return {"n_known": len(known), "n_length": cut, "share_length": round(cut / len(known), 4) if known else None}


def size_bucket(n_lines: int | None) -> str:
    """The SIZE_BUCKETS label of a hole of n_lines lines ("unknown" if the size is not known)."""
    if n_lines is None:
        return "unknown"
    return next((label for label, low, high in SIZE_BUCKETS if low <= n_lines <= high), "unknown")


def empty_share(rows: list[dict]) -> dict:
    """How many rollouts have no usable code (extract_body gave an empty body)."""
    empty = sum(1 for r in rows if not r["body"])
    return {"n": len(rows), "n_empty": empty, "share_empty": round(empty / len(rows), 4) if rows else None}


def p_hat_by_size(tasks: list[str], p_hat: dict[str, float], size: dict[str, str]) -> dict[str, dict]:
    """p_hat_stats of the given tasks, per hole size bucket (in SIZE_BUCKETS order, "unknown" last)."""
    order = [label for label, _, _ in SIZE_BUCKETS] + ["unknown"]
    return {label: p_hat_stats([p_hat[t] for t in tasks if size[t] == label])
            for label in order if any(size[t] == label for t in tasks)}


def quartile_label(q: float | None, bounds: tuple | None) -> str:
    """Which Q_raw quartile a task is in ("Q1" = the lowest Q_raw), from five_numbers bounds."""
    if q is None or bounds is None:
        return "Q_raw unknown"
    _, p25, median, p75, _ = bounds
    return "Q1" if q <= p25 else "Q2" if q <= median else "Q3" if q <= p75 else "Q4"


PROBE_STATUSES = ("no probe passes", "some probe passes")
QUARTILES = ("Q1", "Q2", "Q3", "Q4")
EXAMPLES = 3  # examples of no usable code kept per format / finish reason


def probe_status(exercise: dict) -> str:
    """"some probe passes" if a probe of the exercise earned reward 1, else "no probe passes"."""
    return "some probe passes" if any(v == 1.0 for v in exercise.get("probes", {}).values()) else "no probe passes"


def no_code_causes(rollouts: list[dict], completions: dict[str, list[tuple[int, str, str | None]]],
                   specs: dict[str, dict], exercises: dict[str, dict]) -> dict[tuple[str, int], dict]:
    """Why each rollout with no usable code has none (prompts.no_code_cause on its completion).

    Args:
        rollouts (list[dict]): lines of the rollouts file.
        completions (dict): task_id -> [(i, text, finish_reason)] (group_completions).
        specs (dict): task_id -> prompt spec.
        exercises (dict): task_id -> exercise row.

    Returns:
        dict: (task_id, i) -> {"cause", "detail", "text"} for every rollout with an empty body
        whose completion, spec and exercise are known; "text" is the completion's start.
    """
    texts = {(tid, i): text for tid, rows in completions.items() for i, text, _ in rows}
    found = {}
    for r in rollouts:
        key = (r["task_id"], int(r["i"]))
        if r["body"] or key not in texts or r["task_id"] not in specs or r["task_id"] not in exercises:
            continue
        cause, detail = prompts.no_code_cause(texts[key], task_of(exercises[r["task_id"]]),
                                              PromptSpec(**specs[r["task_id"]]))
        found[key] = {"cause": cause, "detail": detail, "text": texts[key][:300]}
    return found


def summarize(rollouts: list[dict], exercises: dict[str, dict],
              validity: dict[str, tuple[bool, str | None]] | None = None,
              formats: dict[str, str] | None = None,
              causes: dict[tuple[str, int], dict] | None = None) -> dict:
    """The pilot's numbers (see the module docstring).

    Args:
        rollouts (list[dict]): lines of the rollouts file.
        exercises (dict[str, dict]): task_id -> exercise row (probes, quality).
        validity (dict | None): task_id -> oracle.validity of its record; a task missing here
            counts as "not recorded". None = every task valid (no record available).
        formats (dict | None): task_id -> prompt format ("fim" / "chat"); missing = "unknown".
        causes (dict | None): no_code_causes; None = no breakdown by cause.

    Returns:
        dict: n_tasks, n_completions, mean_reward, empty_bodies, finish_reason (length_share),
        no_usable_code (empty_share overall, by_format, by_finish_reason, by_format_and_finish_reason
        as "fim / length"...), p_hat (p_hat_stats, by_size, and by_format: p_hat_stats,
        length_share and by_size per format), oracle_validity (n_valid, excluded tasks by reason,
        rewarded completions left out), q_raw_quartile_bounds (over the valid tasks), and
        false_positives (overall, by_q_quartile, by_probe, by_format, by_size, and
        by_probe_and_q: probe status -> quartile -> rate; valid tasks only). With causes,
        no_usable_code also has by_cause ("fim / stop" -> cause -> count) and examples ("fim /
        stop" -> up to EXAMPLES {"task_id", "i", "cause", "detail", "text"}, of the most common
        causes first).
    """
    formats = formats or {}
    by_task: dict[str, list[dict]] = {}
    for r in rollouts:
        by_task.setdefault(r["task_id"], []).append(r)
    p_hat = {tid: sum(r["reward"] for r in rows) / len(rows) for tid, rows in by_task.items()}
    fmt = {tid: formats.get(tid, "unknown") for tid in by_task}
    verdict = {tid: (True, None) if validity is None else validity.get(tid, (False, "not recorded"))
               for tid in by_task}
    valid = {tid for tid, (ok, _) in verdict.items() if ok}
    # Quartiles over the tasks the rates are computed on, so that each quartile holds a quarter of them.
    q_raw = {tid: exercises.get(tid, {}).get("quality", {}).get("Q_raw") for tid in by_task}
    bounds = five_numbers(sorted(q for tid, q in q_raw.items() if q is not None and tid in valid))
    rewarded = [r for r in rollouts if r["reward"] == 1.0 and r["task_id"] in valid]
    size = {tid: size_bucket(exercises.get(tid, {}).get("n_target_lines")) for tid in by_task}
    groups: dict[str, dict[str, list[dict]]] = {"by_q_quartile": {}, "by_probe": {}, "by_format": {}, "by_size": {}}
    joint: dict[str, dict[str, list[dict]]] = {}
    for r in rewarded:
        quartile = quartile_label(q_raw[r["task_id"]], bounds)
        status = probe_status(exercises.get(r["task_id"], {}))
        groups["by_q_quartile"].setdefault(quartile, []).append(r)
        groups["by_probe"].setdefault(status, []).append(r)
        groups["by_format"].setdefault(fmt[r["task_id"]], []).append(r)
        groups["by_size"].setdefault(size[r["task_id"]], []).append(r)
        joint.setdefault(status, {}).setdefault(quartile, []).append(r)
    size_order = [label for label, _, _ in SIZE_BUCKETS] + ["unknown"]
    groups["by_size"] = {k: groups["by_size"][k] for k in size_order if k in groups["by_size"]}
    by_format = {}
    for name in sorted(set(fmt.values())):
        tasks = [tid for tid in by_task if fmt[tid] == name]
        by_format[name] = {**p_hat_stats([p_hat[tid] for tid in tasks]),
                           **length_share([r for tid in tasks for r in by_task[tid]]),
                           "by_size": p_hat_by_size(tasks, p_hat, size)}
    finish = {id(r): r.get("finish_reason") or "unknown" for r in rollouts}
    no_code: dict[str, dict[str, list[dict]]] = {"by_format": {}, "by_finish_reason": {}, "by_format_and_finish_reason": {}}
    for r in rollouts:
        no_code["by_format"].setdefault(fmt[r["task_id"]], []).append(r)
        no_code["by_finish_reason"].setdefault(finish[id(r)], []).append(r)
        no_code["by_format_and_finish_reason"].setdefault(f"{fmt[r['task_id']]} / {finish[id(r)]}", []).append(r)
    excluded = Counter(why for ok, why in verdict.values() if not ok)
    by_cause: dict[str, Counter] = {}
    examples: dict[str, list[dict]] = {}
    if causes is not None:
        for r in sorted(rollouts, key=lambda r: (r["task_id"], int(r["i"]))):
            if (found := causes.get((r["task_id"], int(r["i"])))) is not None:
                group = f"{fmt[r['task_id']]} / {finish[id(r)]}"
                by_cause.setdefault(group, Counter())[found["cause"]] += 1
                examples.setdefault(group, []).append({"task_id": r["task_id"], "i": int(r["i"]), **found})
        for group, found in examples.items():  # one example of each of the most common causes, in order
            order = [cause for cause, _ in by_cause[group].most_common()]
            picked = [next(e for e in found if e["cause"] == cause) for cause in order][:EXAMPLES]
            examples[group] = picked + [e for e in found if e not in picked][:EXAMPLES - len(picked)]
    return {
        "n_tasks": len(by_task), "n_completions": len(rollouts),
        "mean_reward": round(sum(r["reward"] for r in rollouts) / len(rollouts), 4) if rollouts else None,
        "empty_bodies": sum(1 for r in rollouts if not r["body"]),
        "finish_reason": length_share(rollouts),
        "no_usable_code": {"overall": empty_share(rollouts),
                           **{k: {g: empty_share(v) for g, v in sorted(group.items())} for k, group in no_code.items()},
                           **({"by_cause": {g: dict(c.most_common()) for g, c in sorted(by_cause.items())},
                               "examples": dict(sorted(examples.items()))} if causes is not None else {})},
        "p_hat": {**p_hat_stats(list(p_hat.values())), "by_size": p_hat_by_size(list(by_task), p_hat, size),
                  "by_format": by_format},
        "oracle_validity": {"n_valid": len(valid), "excluded": dict(excluded.most_common()),
                            "n_rewarded_excluded": sum(1 for r in rollouts
                                                       if r["reward"] == 1.0 and r["task_id"] not in valid)},
        "q_raw_quartile_bounds": bounds,
        "false_positives": {"overall": rate(rewarded),
                            **{k: {g: rate(v) for g, v in (group.items() if k == "by_size" else sorted(group.items()))}
                               for k, group in groups.items()},
                            "by_probe_and_q": {status: {q: rate(joint[status][q]) for q in sorted(joint[status])}
                                               for status in sorted(joint)}},
    }


def summary_lines(s: dict) -> list[str]:
    """The summary as printable lines."""
    if not s["n_completions"]:
        return ["  (no rollout yet)"]
    lines = [f"  {s['n_completions']} completions of {s['n_tasks']} tasks, mean reward {s['mean_reward']}, "
             f"{s['empty_bodies']} with no usable code"]
    cut = s["finish_reason"]
    lines.append("  cut at max_tokens (finish_reason length): " +
                 ("unknown (no finish_reason in the completions)" if cut["share_length"] is None else
                  f"{cut['n_length']}/{cut['n_known']} ({100 * cut['share_length']:.1f} %)"))
    five = s["p_hat"]["five_numbers"]
    lines.append(f"  p_hat per task: min {five[0]:.2f}  p25 {five[1]:.2f}  median {five[2]:.2f}  "
                 f"p75 {five[3]:.2f}  max {five[4]:.2f}")
    lines.append("  p_hat histogram: " + ", ".join(f"{k}: {v}" for k, v in s["p_hat"]["histogram"].items()))
    lines.append(f"  0 < p_hat < 1 (learnable): {s['p_hat']['n_learnable']}/{s['n_tasks']} tasks "
                 f"({100 * s['p_hat']['share_learnable']:.1f} %)")
    def p_line(label: str, f: dict) -> str:
        """One p_hat line: tasks, median, learnable share."""
        median = f"{f['five_numbers'][2]:.2f}" if f["five_numbers"] else "n/a"
        return (f"  {label:<20} {f['n_tasks']:>4} tasks  p_hat median {median}  learnable {f['n_learnable']}/"
                f"{f['n_tasks']} ({100 * (f['share_learnable'] or 0):.1f} %)")

    for label, f in s["p_hat"]["by_size"].items():
        lines.append(p_line(f"lines {label}", f))
    for name, f in s["p_hat"]["by_format"].items():
        length = "n/a" if f["share_length"] is None else f"{100 * f['share_length']:.1f} %"
        lines.append(p_line(f"format {name}", f) + f"  cut at max_tokens {length}")
        for label, g in f["by_size"].items():
            lines.append(p_line(f"  {name}, lines {label}", g))
    lines.append("  no usable code: " + ", ".join(
        f"{k} {v['n_empty']}/{v['n']}" for k, v in s["no_usable_code"]["by_format_and_finish_reason"].items()))
    for group, counts in s["no_usable_code"].get("by_cause", {}).items():
        lines.append(f"    {group}, by cause: " + ", ".join(f"{cause} {k}" for cause, k in counts.items()))
    v = s["oracle_validity"]
    lines.append(f"  oracle valid (disagrees with `pass`): {v['n_valid']}/{s['n_tasks']} tasks; excluded: "
                 + (", ".join(f"{k} {why}" for why, k in v["excluded"].items()) or "none")
                 + f" ({v['n_rewarded_excluded']} rewarded completions left out)")

    def fp(label: str, r: dict) -> str:
        """One false-positive line."""
        value = "n/a" if r["rate"] is None else f"{100 * r['rate']:.1f} %"
        return (f"  {label:<26} {value:>7}  ({r['n_disagree']} disagree / {r['n_with_verdict']} with a verdict; "
                f"{r['n_rewarded']} rewarded)")

    lines.append("  false positives P(oracle disagrees | reward = 1), oracle-valid tasks only:")
    lines.append(fp("overall", s["false_positives"]["overall"]))
    if s["q_raw_quartile_bounds"]:
        b = s["q_raw_quartile_bounds"]
        lines.append(f"  Q_raw quartiles: Q1 <= {b[1]:.2f} < Q2 <= {b[2]:.2f} < Q3 <= {b[3]:.2f} < Q4")
    for label, r in s["false_positives"]["by_q_quartile"].items():
        lines.append(fp(f"by Q_raw: {label}", r))
    for label, r in s["false_positives"]["by_probe"].items():
        lines.append(fp(label, r))
    for label, r in s["false_positives"]["by_format"].items():
        lines.append(fp(f"format {label}", r))
    for label, r in s["false_positives"].get("by_size", {}).items():
        lines.append(fp(f"lines {label}", r))
    lines.extend(joint_table(s["false_positives"].get("by_probe_and_q", {})))
    return lines


def joint_table(table: dict[str, dict[str, dict]]) -> list[str]:
    """The false-positive rate by probe status (rows) x Q_raw quartile (columns), with counts.

    Args:
        table (dict): probe status -> quartile -> rate() (summarize's by_probe_and_q).

    Returns:
        list[str]: a header and one line per probe status; each cell "rate (disagree/with a
        verdict)", "-" where no rewarded completion falls.
    """
    if not table:
        return []
    columns = [q for q in QUARTILES if any(q in row for row in table.values())]
    columns += sorted({q for row in table.values() for q in row} - set(columns))

    def cell(r: dict | None) -> str:
        """One cell of the table."""
        if r is None or r["n_with_verdict"] == 0:
            return "-"
        return f"{100 * r['rate']:.0f} % ({r['n_disagree']}/{r['n_with_verdict']})"

    lines = ["  false positives by probe status x Q_raw quartile (disagree / with a verdict):",
             "    " + " " * 18 + "".join(f"{q:>17}" for q in columns)]
    for status in [p for p in PROBE_STATUSES if p in table] + sorted(set(table) - set(PROBE_STATUSES)):
        lines.append(f"    {status:<18}" + "".join(f"{cell(table[status].get(q)):>17}" for q in columns))
    return lines


# ---------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> None:
    """Score the completions not scored yet, then print and save the summary of the whole file.

    Args:
        argv (list[str] | None): the arguments (default: sys.argv[1:]).

    Raises:
        SystemExit: if an input file is missing, or on Ctrl+C (after the rollouts written so far).
    """
    paths = default_paths()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--completions", default=str(paths["completions"]),
                   help="completions_<model>.jsonl (default: config.yaml's model)")
    p.add_argument("--prompts", default=str(paths["prompts"]), help="default data/prompts_<series>-<kind>.jsonl")
    p.add_argument("--exercises", default=str(DATA / "exercises.jsonl"))
    p.add_argument("--calls-dir", default=str(oracle.CALLS))
    p.add_argument("--out", default=None, help="the rollouts file (default rollouts_<model>.jsonl next to the completions)")
    p.add_argument("--summary", default=None,
                   help="the summary JSON (default pilot_summary_<model>.json next to the completions)")
    p.add_argument("--errors", default=str(ERRORS))
    p.add_argument("--workers", type=int, default=4, help="worker processes (default 4)")
    p.add_argument("--oracle", choices=("all", "rewarded"), default="all",
                   help="check every completion (default) or only those with reward 1")
    p.add_argument("--summary-only", action="store_true")
    args = p.parse_args(argv)
    derived = output_paths(Path(args.completions))
    out = Path(args.out) if args.out else derived["rollouts"]
    summary_path = Path(args.summary) if args.summary else derived["summary"]
    exercises_path = Path(args.exercises)
    if not exercises_path.exists():
        sys.exit(f"error: {exercises_path.as_posix()} not found")
    exercises = {r["task_id"]: r for r in read_jsonl(exercises_path)}

    if not args.summary_only:
        for name in ("completions", "prompts"):
            if not Path(getattr(args, name)).exists():
                sys.exit(f"error: {Path(getattr(args, name)).as_posix()} not found")
        completions = group_completions(read_jsonl(Path(args.completions)))
        specs = {r["task_id"]: r["spec"] for r in read_jsonl(Path(args.prompts))}
        done = done_keys(out)  # also repairs a cut last line
        if stale := stale_rollouts(read_jsonl(out) if out.exists() else [], completions, specs, exercises):
            tasks = sorted({tid for tid, _ in stale})
            sys.exit(f"error: {len(stale)} rollouts of {len(tasks)} tasks in {out.as_posix()} were made from other "
                     f"completions than {Path(args.completions).as_posix()} (e.g. {tasks[0]}): a trial's "
                     "rollouts? Move the file aside, or remove those tasks' lines, then rerun")
        jobs, skipped = make_jobs(completions, specs, exercises, done)
        n_todo = sum(len(job[2]) for job in jobs)
        print(f"{sum(map(len, completions.values()))} completions of {len(completions)} tasks: {n_todo} to score "
              f"now ({len(jobs)} tasks), {args.workers} worker(s), oracle on {args.oracle}", flush=True)
        for why, k in skipped.most_common():
            print(f"  skipped {k} completions: {why}")
        try:
            written, failed = run(jobs, out, Path(args.errors), Path(args.calls_dir), args.workers, args.oracle,
                                  emit=lambda line: print(line, flush=True))
        except KeyboardInterrupt:
            sys.exit(f"\ninterrupted: the rollouts written so far are in {out.as_posix()}; rerun to resume")
        print(f"-> {written} rollouts written to {out.as_posix()}, {failed} tasks failed"
              + (f" (see {args.errors}; retried next run)" if failed else ""))
    rollouts = read_jsonl(out) if out.exists() else []
    calls_dir = Path(args.calls_dir)
    validity = {tid: oracle.validity(oracle.load_record(tid, calls_dir)) for tid in {r["task_id"] for r in rollouts}}
    prompts_file = Path(args.prompts)
    specs = {r["task_id"]: r["spec"] for r in read_jsonl(prompts_file)} if prompts_file.exists() else {}
    formats = {tid: spec["format"] for tid, spec in specs.items()}
    completions_file = Path(args.completions)
    causes = (no_code_causes(rollouts, group_completions(read_jsonl(completions_file)), specs, exercises)
              if completions_file.exists() else None)
    summary = summarize(rollouts, exercises, validity, formats, causes)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nsummary of {out.as_posix()} (also in {summary_path.as_posix()}):")
    for line in summary_lines(summary):
        print(line)


if __name__ == "__main__":
    main()
