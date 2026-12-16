"""Tests for exercises.py.

They run the toy minicalc repo (mean, plus the weak clamp task) in tmp_path, never data/ or work/.
The worker-pool test needs the "fork" start method (Linux/WSL): spawned workers would not see the
test's replacement of the repo env by the Python running the tests.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import pytest

import exercises
from exercises import (build_exercise, done_ids, five_numbers, main, progress_line, repair_tail, run, summarize,
                       summary_lines, todo_order)
from test_extract import MEAN_TASK
from test_mutants import fresh, toy  # noqa: F401 - fixtures: empty caches, the toy repo with its data/
from test_probes import CLAMP_TASK
from test_reward import needs_reportlog

MEAN_PROBES = {"return_none": 0.0, "first_arg": 0.0, "raise_nie": 0.0, "return_true": 0.0, "return_false": 0.0}
MEAN_QUALITY = {"n": 7, "k_cov": 6, "Q_raw": 0.8571, "survivors": ["constant"], "error": None}  # fast mode
MEAN_AUDIT = {"n": 7, "k_cov": 6, "k_full": 6, "Q_raw": 0.8571, "Q_rel": 1.0, "survivors": ["constant"],
              "error": None}  # --full-suite
BROKEN_TASK = dataclasses.replace(MEAN_TASK, task_id="toy__minicalc:minicalc/stats.py:gone@L3",
                                  target="    not the code\n")  # load_parts will refuse it


def write_tasks(root: Path, tasks: list) -> None:
    """Write data/tasks.jsonl."""
    (root / "data" / "tasks.jsonl").write_text("".join(json.dumps(t.to_dict()) + "\n" for t in tasks),
                                               encoding="utf-8")


def read(path: Path) -> list[dict]:
    """The rows of a JSONL file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ---------------------------------------------------------------- pure parts


def test_repair_tail(tmp_path: Path) -> None:
    path = tmp_path / "e.jsonl"
    assert repair_tail(path) is False  # no file
    path.write_bytes(b'{"task_id": "a"}\n{"task_id": "b", "pro')
    assert repair_tail(path) is True
    assert path.read_bytes() == b'{"task_id": "a"}\n'
    assert repair_tail(path) is False  # already fine
    path.write_bytes(b'{"task_id": "a"')  # no complete line at all
    assert repair_tail(path) is True and path.read_bytes() == b""


def test_done_ids_repairs_then_reads(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "e.jsonl"
    path.write_bytes(b'{"task_id": "a"}\n{"task_id": "b"}\n{"task_')
    assert done_ids(path) == {"a", "b"}
    assert "dropped an incomplete last line" in capsys.readouterr().err


def test_todo_order_skips_done_and_mixes_repos() -> None:
    rows = [{"task_id": f"repo{r}:f.py:g@L{i}"} for r in range(3) for i in range(3)]
    order = todo_order(rows, done={"repo0:f.py:g@L0"})
    assert len(order) == 8 and {"task_id": "repo0:f.py:g@L0"} not in order
    keys = [hashlib.sha256(r["task_id"].encode("utf-8")).hexdigest() for r in order]
    assert keys == sorted(keys)
    assert todo_order(rows[::-1], done={"repo0:f.py:g@L0"}) == order  # the file order does not matter


def test_progress_line() -> None:
    record = {"probes": {"a": 1.0, "b": 0.0}, "quality": {"Q_raw": 0.5, "Q_rel": 1.0}}
    line = progress_line(1, 4, "t1", record, None, started=0.0)
    assert line.startswith("[   1/4] t1  probes 1/2  Q_raw 0.5  Q_rel 1.0  (")
    fast = {"probes": {"a": 0.0}, "quality": {"Q_raw": 0.7}}
    assert progress_line(1, 4, "t1", fast, None, started=0.0).startswith("[   1/4] t1  probes 0/1  Q_raw 0.7  (")
    assert "ERROR ValueError: x" in progress_line(2, 4, "t2", None, "ValueError: x", started=0.0)


def test_five_numbers() -> None:
    assert five_numbers([]) is None
    assert five_numbers([0.3]) == (0.3, 0.3, 0.3, 0.3, 0.3)
    assert five_numbers([0.5, 1.0]) == (0.5, 0.625, 0.75, 0.875, 1.0)


def record(strategy: str, probes: dict, k_cov: int | None, q_raw: float | None, q_rel: float | None,
           survivors: list[str]) -> dict:
    """A handmade exercise record (only the fields the summary reads)."""
    return {"strategy": strategy, "probes": probes,
            "quality": {"k_cov": k_cov, "Q_raw": q_raw, "Q_rel": q_rel, "survivors": survivors}}


def test_summarize_pools_per_strategy_and_all() -> None:
    records = [
        record("function_body", {"a": 1.0, "b": 0.0}, 3, 0.5, 1.0, ["constant", "constant", "delete_stmt"]),
        record("function_body", {"a": 0.0}, 4, 1.0, 1.0, []),
        record("block", {"a": 0.0}, None, None, None, []),  # the original failed: unusable
        record("block", {"a": 1.0}, 0, None, None, []),     # usable, but no mutant at all
    ]
    block, body, every = summarize(records)
    assert (block["strategy"], block["n"], block["unusable"], block["fooled"], block["q_raw"]) == ("block", 2, 1, 1, None)
    assert (body["n"], body["usable"], body["fooled"]) == (2, 2, 1)
    assert body["q_raw"] == (0.5, 0.625, 0.75, 0.875, 1.0) and body["q_rel"] == (1.0,) * 5
    assert body["survivors"] == Counter({"constant": 2, "delete_stmt": 1})
    assert (every["strategy"], every["n"], every["unusable"], every["usable"], every["fooled"]) == ("ALL", 4, 1, 3, 2)
    lines = summary_lines([body])
    assert lines[1] == "  some probe passes: 1/2 (50.0 %)"
    assert lines[2] == "  Q_raw  min 0.50  p25 0.62  median 0.75  p75 0.88  max 1.00   (2 tasks)"
    assert lines[4] == "  surviving operators: constant 2 (67 %), delete_stmt 1 (33 %)"


def test_fast_records_have_no_q_rel_line() -> None:
    fast = {"strategy": "block", "probes": {"a": 0.0}, "quality": {"k_cov": 3, "Q_raw": 0.3, "survivors": []}}
    [row] = summarize([fast])
    assert row["q_rel"] is None and row["n_q_rel"] == 0
    lines = summary_lines([row])
    assert not any("Q_rel" in line for line in lines) and any(line.startswith("  Q_raw  min 0.30") for line in lines)


def test_a_single_strategy_has_no_all_row() -> None:
    assert [r["strategy"] for r in summarize([record("tail", {}, 1, 1.0, 1.0, [])])] == ["tail"]


# ---------------------------------------------------------------- on the toy repo


@needs_reportlog
def test_build_exercise(toy: Path) -> None:
    row = build_exercise(MEAN_TASK.to_dict())
    assert {k: row[k] for k in MEAN_TASK.to_dict()} == MEAN_TASK.to_dict()  # every Task field, unchanged
    assert row["probes"] == MEAN_PROBES
    assert row["quality"] == MEAN_QUALITY


@needs_reportlog
def test_full_suite_audit_adds_k_full_and_q_rel(toy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert build_exercise(MEAN_TASK.to_dict(), full_suite=True)["quality"] == MEAN_AUDIT
    write_tasks(toy, [MEAN_TASK])
    main(["--workers", "1", "--full-suite", "--max-n", "20"])
    out = capsys.readouterr().out
    assert "Q_rel 1.0" in out and "  Q_rel  min 1.00" in out
    assert read(toy / "data" / "exercises.jsonl")[0]["quality"] == MEAN_AUDIT


def test_max_n_default_is_the_fast_mode(monkeypatch: pytest.MonkeyPatch, toy: Path) -> None:
    seen = []
    monkeypatch.setattr(exercises, "run", lambda rows, out, errors, workers, max_n, full_suite, **kw:
                        seen.append((max_n, full_suite)) or (0, 0))
    write_tasks(toy, [MEAN_TASK])
    main([])
    assert seen == [(10, False)]


@needs_reportlog
def test_main_builds_every_exercise_once(toy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_tasks(toy, [MEAN_TASK, CLAMP_TASK])
    main(["--workers", "1"])
    out = capsys.readouterr().out
    assert "2 tasks: 0 already done, 2 to do now, 1 worker(s)" in out
    assert "[   1/2]" in out and "[   2/2]" in out
    assert "-> 2 records written to data/exercises.jsonl, 0 failed" in out
    rows = {r["task_id"]: r for r in read(toy / "data" / "exercises.jsonl")}
    assert rows[MEAN_TASK.task_id]["quality"] == MEAN_QUALITY
    clamp = rows[CLAMP_TASK.task_id]
    assert clamp["probes"]["first_arg"] == 1.0 and clamp["quality"]["Q_raw"] == 0.4
    assert "function_body: 2 exercises, 0 unusable" in out
    assert "  some probe passes: 1/2 (50.0 %)" in out
    assert "  Q_raw  min 0.40  p25 0.51  median 0.63  p75 0.74  max 0.86   (2 tasks)" in out
    assert "  surviving operators: delete_stmt 4 (57 %), return_none 2 (29 %), constant 1 (14 %)" in out

    before = (toy / "data" / "exercises.jsonl").read_bytes()
    main(["--workers", "1"])  # resumed: nothing left to do
    assert "2 tasks: 2 already done, 0 to do now" in capsys.readouterr().out
    assert (toy / "data" / "exercises.jsonl").read_bytes() == before


@needs_reportlog
def test_limit_takes_the_first_tasks_in_sha256_order(toy: Path) -> None:
    write_tasks(toy, [MEAN_TASK, CLAMP_TASK])
    main(["--workers", "1", "--limit", "1"])
    first = todo_order([MEAN_TASK.to_dict(), CLAMP_TASK.to_dict()], set())[0]
    assert [r["task_id"] for r in read(toy / "data" / "exercises.jsonl")] == [first["task_id"]]


@needs_reportlog
def test_a_failing_task_is_logged_and_retried(toy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_tasks(toy, [MEAN_TASK, BROKEN_TASK])
    main(["--workers", "1"])
    out = capsys.readouterr().out
    assert "ERROR RuntimeError" in out and "does not match the task" in out
    assert "-> 1 records written to data/exercises.jsonl, 1 failed" in out
    errors = toy / "data" / "debug" / "exercises_errors.jsonl"
    assert [e["task_id"] for e in read(errors)] == [BROKEN_TASK.task_id]
    assert [r["task_id"] for r in read(toy / "data" / "exercises.jsonl")] == [MEAN_TASK.task_id]
    main(["--workers", "1"])  # not marked done: tried again
    assert "2 tasks: 1 already done, 1 to do now" in capsys.readouterr().out
    assert len(read(errors)) == 2


def test_summary_only_runs_nothing(toy: Path, monkeypatch: pytest.MonkeyPatch,
                                   capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(exercises, "build_exercise", lambda *a: pytest.fail("ran a task"))
    (toy / "data" / "exercises.jsonl").write_text(
        json.dumps(record("block", {"a": 1.0}, 2, 1.0, 1.0, [])) + "\n", encoding="utf-8")
    main(["--summary-only"])
    out = capsys.readouterr().out
    assert "block: 1 exercises, 0 unusable" in out and "some probe passes: 1/1 (100.0 %)" in out


def test_missing_task_file(toy: Path) -> None:
    with pytest.raises(SystemExit, match="data/tasks.jsonl not found"):
        main([])


@needs_reportlog
@pytest.mark.skipif(os.name == "nt", reason="needs the fork start method (Linux/WSL)")
def test_worker_pool_gives_the_same_records(toy: Path) -> None:
    rows = [MEAN_TASK.to_dict(), CLAMP_TASK.to_dict()]
    lines = []
    assert run(rows, toy / "seq.jsonl", toy / "err.jsonl", 1, 10) == (2, 0)
    assert run(rows, toy / "pool.jsonl", toy / "err.jsonl", 2, 10, mp_context="fork", emit=lines.append) == (2, 0)
    by_id = lambda path: {r["task_id"]: r for r in read(path)}  # noqa: E731 - completion order may differ
    assert by_id(toy / "pool.jsonl") == by_id(toy / "seq.jsonl")
    assert len(lines) == 2
