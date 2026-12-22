"""Tests for score_completions.py.

The end-to-end tests run the toy minicalc repo in tmp_path (never data/ or work/) with two
tasks: `mean`, well tested, and `log_call`, whose test never reads the result. Their completions
are fake ones (fake_completions.as_model_answer), so every reward and oracle verdict is known.
The worker-pool test needs the "fork" start method (Linux/WSL).
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import pytest

import oracle
import score_completions
from fake_completions import as_model_answer
from score_completions import (completions_slug, group_completions, joint_table, make_jobs, no_code_causes,
                               output_paths, p_hat_histogram, quartile_label, rate, run, size_bucket, stale_rollouts,
                               summarize, summary_lines, text_sha)
from test_extract import MEAN_TARGET, MEAN_TASK
from test_mutants import fresh, toy  # noqa: F401 - fixtures: empty caches, the toy repo with its data/
from test_oracle import LOG_TASK
from test_reward import needs_reportlog
from test_sandbox import needs_linux

FIM = {"format": "fim", "instruction_id": 0, "marker_id": 0, "window_tokens": 1500}
CHAT = {"format": "chat", "instruction_id": 2, "marker_id": 0, "window_tokens": 1500}
MEAN_WRONG = MEAN_TARGET.replace("sum(xs) / len(xs)", "sum(xs) * len(xs)")
LOG_WRONG = LOG_TASK.target.replace("return msg", "return msg.upper()")
EXERCISES = [
    {**MEAN_TASK.to_dict(), "probes": {"return_none": 0.0}, "quality": {"k_cov": 6, "Q_raw": 0.8571}},
    {**LOG_TASK.to_dict(), "probes": {"return_none": 1.0}, "quality": {"k_cov": 0, "Q_raw": 0.0}},
]


def write(path: Path, rows: list[dict]) -> None:
    """Write a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def read(path: Path) -> list[dict]:
    """The rows of a JSONL file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def pilot_files(root: Path) -> None:
    """Exercises, prompts, fake completions and oracle records of the two toy tasks."""
    write(root / "data" / "exercises.jsonl", EXERCISES)
    write(root / "data" / "prompts.jsonl", [{"task_id": MEAN_TASK.task_id, "spec": FIM, "prompt": "?"},
                                            {"task_id": LOG_TASK.task_id, "spec": CHAT, "prompt": "?"}])
    completions = [{"task_id": MEAN_TASK.task_id, "i": i, "text": as_model_answer(body, MEAN_TASK, "fim"),
                    "finish_reason": "stop"} for i, body in enumerate((MEAN_TARGET, "    pass\n", MEAN_WRONG))]
    completions += [{"task_id": LOG_TASK.task_id, "i": i, "text": as_model_answer(body, LOG_TASK, "chat"),
                     "finish_reason": reason}
                    for i, (body, reason) in enumerate(((LOG_TASK.target, "stop"), ("    pass\n", "stop"),
                                                        (LOG_WRONG, "length")))]
    write(root / "data" / "completions_toy-model.jsonl", completions)
    oracle.record(MEAN_TASK)
    oracle.record(LOG_TASK)


# The rollouts and the summary are named after the completions file: rollouts_toy-model.jsonl, ...
ARGS = ["--completions", "data/completions_toy-model.jsonl", "--prompts", "data/prompts.jsonl"]
ROLLOUTS, SUMMARY = Path("data") / "rollouts_toy-model.jsonl", Path("data") / "pilot_summary_toy-model.json"


def test_output_names_come_from_the_completions_file() -> None:
    assert completions_slug(Path("data/completions_Qwen2.5-Coder-3B.jsonl")) == "Qwen2.5-Coder-3B"
    assert output_paths(Path("data/completions_Qwen2.5-Coder-3B.jsonl")) == {
        "rollouts": Path("data/rollouts_Qwen2.5-Coder-3B.jsonl"), "summary": Path("data/pilot_summary_Qwen2.5-Coder-3B.json")}
    assert completions_slug(Path("data/smoke/completions.jsonl")) == "completions"  # no model in the name


def test_size_bucket() -> None:
    assert [size_bucket(n) for n in (1, 3, 4, 7, 8, 15, 16, 40, None)] == [
        "1-3", "1-3", "4-7", "4-7", "8-15", "8-15", "16+", "16+", "unknown"]


# ---------------------------------------------------------------- pure parts


def test_group_completions() -> None:
    rows = [{"task_id": "b", "i": 1, "text": "y", "finish_reason": "length"}, {"task_id": "a", "i": 0, "text": "x"},
            {"task_id": "b", "i": 0, "text": "z", "finish_reason": "stop"}, {"task_id": "b", "i": 1, "text": "again"}]
    assert group_completions(rows) == {"a": [(0, "x", None)], "b": [(0, "z", "stop"), (1, "y", "length")]}


def test_make_jobs_skips_what_cannot_be_scored() -> None:
    usable, unusable = EXERCISES[0], {**EXERCISES[1], "quality": {"k_cov": None}}
    completions = {"m": [(0, "a", None), (1, "b", "stop")], "n": [(0, "c", None)], "p": [(0, "d", None)],
                   "u": [(0, "e", None)]}
    specs = {"m": FIM, "p": FIM, "u": FIM}
    jobs, skipped = make_jobs(completions, specs, {"m": usable, "n": usable, "u": unusable}, done={("m", 0)})
    assert jobs == [(usable, FIM, [(1, "b", "stop")])]  # (m, 0) is done
    assert skipped == Counter({"task not in the prompts file": 1, "task not in the exercises file": 1,
                               "unusable exercise (the original code fails in the sandbox)": 1})


def test_p_hat_histogram() -> None:
    assert p_hat_histogram([0.0, 0.125, 0.25, 0.5, 0.875, 1.0, 1.0]) == {
        "0": 1, "(0, 0.25]": 2, "(0.25, 0.5]": 1, "(0.5, 0.75]": 0, "(0.75, 1)": 1, "1": 2}


def test_rate() -> None:
    rows = [{"oracle_agree": True}, {"oracle_agree": False}, {"oracle_agree": None}]
    assert rate(rows) == {"n_rewarded": 3, "n_with_verdict": 2, "n_disagree": 1, "rate": 0.5}
    assert rate([{"oracle_agree": None}])["rate"] is None


def test_quartile_label() -> None:
    bounds = (0.0, 0.25, 0.5, 0.75, 1.0)
    assert [quartile_label(q, bounds) for q in (0.1, 0.25, 0.4, 0.7, 0.9)] == ["Q1", "Q1", "Q2", "Q3", "Q4"]
    assert quartile_label(None, bounds) == quartile_label(0.5, None) == "Q_raw unknown"


def rollout(tid: str, i: int, reward: float, agree: bool | None, body: str = "x", finish: str | None = "stop") -> dict:
    """A handmade rollout (only the fields the summary reads)."""
    return {"task_id": tid, "i": i, "body": body, "reward": reward, "oracle_agree": agree, "finish_reason": finish}


def test_summarize_and_summary_lines() -> None:
    other = {**EXERCISES[0], "task_id": "other", "quality": {"k_cov": 1, "Q_raw": 0.5}}
    exercises = {e["task_id"]: e for e in [*EXERCISES, other]}
    rollouts = [rollout(MEAN_TASK.task_id, i, r, a) for i, (r, a) in enumerate([(1.0, True), (0.0, False), (0.0, None)])]
    rollouts += [rollout(LOG_TASK.task_id, 0, 1.0, True), rollout(LOG_TASK.task_id, 1, 1.0, False),
                 rollout(LOG_TASK.task_id, 2, 1.0, None, body="", finish="length")]
    rollouts += [rollout("other", 0, 1.0, False, finish=None)]  # its oracle agrees with `pass`: excluded
    validity = {MEAN_TASK.task_id: (True, None), LOG_TASK.task_id: (True, None), "other": (False, "pass agrees")}
    formats = {MEAN_TASK.task_id: "fim", LOG_TASK.task_id: "chat", "other": "chat"}
    s = summarize(rollouts, exercises, validity, formats)
    assert (s["n_tasks"], s["n_completions"], s["mean_reward"], s["empty_bodies"]) == (3, 7, 0.7143, 1)
    assert s["finish_reason"] == {"n_known": 6, "n_length": 1, "share_length": 0.1667}
    assert s["p_hat"]["n_learnable"] == 1 and s["p_hat"]["histogram"]["1"] == 2
    assert s["p_hat"]["by_format"]["fim"]["n_learnable"] == 1 and s["p_hat"]["by_format"]["chat"]["n_tasks"] == 2
    assert s["p_hat"]["by_format"]["chat"]["share_length"] == 0.3333  # 1 of the 3 known chat completions
    assert s["oracle_validity"] == {"n_valid": 2, "excluded": {"pass agrees": 1}, "n_rewarded_excluded": 1}
    # The excluded task's disagreement is not counted.
    assert s["false_positives"]["overall"] == {"n_rewarded": 4, "n_with_verdict": 3, "n_disagree": 1, "rate": 0.3333}
    assert set(s["false_positives"]["by_q_quartile"]) == {"Q1", "Q4"}  # log_call (0.0) and mean (0.8571)
    assert s["false_positives"]["by_probe"]["some probe passes"]["n_disagree"] == 1
    assert s["false_positives"]["by_format"]["chat"] == {"n_rewarded": 3, "n_with_verdict": 2, "n_disagree": 1,
                                                         "rate": 0.5}
    lines = summary_lines(s)
    assert "  0 < p_hat < 1 (learnable): 1/3 tasks (33.3 %)" in lines
    assert "  cut at max_tokens (finish_reason length): 1/6 (16.7 %)" in lines
    assert ("  oracle valid (disagrees with `pass`): 2/3 tasks; excluded: 1 pass agrees "
            "(1 rewarded completions left out)") in lines
    assert any(line.startswith("  overall") and "33.3 %" in line for line in lines)
    assert any(line.startswith("  format chat") and "50.0 %" in line for line in lines)
    # Hole sizes: mean and other have 3 lines, log_call 3 too (toy_task of a 3-line body).
    assert set(s["p_hat"]["by_size"]) == {"1-3"} and s["p_hat"]["by_size"]["1-3"]["n_tasks"] == 3
    assert s["p_hat"]["by_format"]["chat"]["by_size"]["1-3"]["n_learnable"] == 0
    # No usable code: log_call's third completion (empty body, cut at max_tokens).
    assert s["no_usable_code"]["overall"] == {"n": 7, "n_empty": 1, "share_empty": 0.1429}
    assert s["no_usable_code"]["by_format_and_finish_reason"]["chat / length"] == {"n": 1, "n_empty": 1,
                                                                                   "share_empty": 1.0}
    assert s["no_usable_code"]["by_finish_reason"]["unknown"]["n"] == 1  # "other" has no finish_reason
    assert s["no_usable_code"]["by_format"]["fim"]["n_empty"] == 0
    assert any(line.startswith("  lines 1-3") for line in lines)
    assert any(line.startswith("  no usable code:") and "chat / length 1/1" in line for line in lines)
    assert summary_lines(summarize([], exercises)) == ["  (no rollout yet)"]


def test_joint_table_and_fpr_by_hole_size() -> None:
    exercises = {e["task_id"]: e for e in EXERCISES}
    rollouts = [rollout(MEAN_TASK.task_id, 0, 1.0, True), rollout(MEAN_TASK.task_id, 1, 1.0, False),
                rollout(LOG_TASK.task_id, 0, 1.0, False), rollout(LOG_TASK.task_id, 1, 1.0, None)]
    validity = {MEAN_TASK.task_id: (True, None), LOG_TASK.task_id: (True, None)}
    s = summarize(rollouts, exercises, validity)
    joint = s["false_positives"]["by_probe_and_q"]
    # mean: no probe passes, Q_raw 0.8571 (Q4); log_call: a probe passes, Q_raw 0.0 (Q1)
    assert joint == {"no probe passes": {"Q4": {"n_rewarded": 2, "n_with_verdict": 2, "n_disagree": 1, "rate": 0.5}},
                     "some probe passes": {"Q1": {"n_rewarded": 2, "n_with_verdict": 1, "n_disagree": 1, "rate": 1.0}}}
    assert s["false_positives"]["by_size"] == {"1-3": {"n_rewarded": 4, "n_with_verdict": 3, "n_disagree": 2,
                                                       "rate": 0.6667}}
    table = joint_table(joint)
    assert table[0] == "  false positives by probe status x Q_raw quartile (disagree / with a verdict):"
    assert table[1].split() == ["Q1", "Q4"]
    assert table[2].split() == ["no", "probe", "passes", "-", "50", "%", "(1/2)"]
    assert table[3].split() == ["some", "probe", "passes", "100", "%", "(1/1)", "-"]
    lines = summary_lines(s)
    assert lines[-3:] == table[1:] and any(line.startswith("  lines 1-3") and "66.7 %" in line for line in lines)
    assert joint_table({}) == []


def test_no_usable_code_by_cause(toy: Path) -> None:
    texts = ["    # TODO: implement\n", "    if not xs\n", MEAN_TARGET, "", "    # later\n"]
    completions = {MEAN_TASK.task_id: [(i, text, "stop") for i, text in enumerate(texts)]}
    rollouts = [rollout(MEAN_TASK.task_id, i, 0.0, None, body="" if i != 2 else MEAN_TARGET) for i in range(5)]
    rollouts.append(rollout("unknown task", 0, 0.0, None, body=""))  # no completion, spec or exercise: skipped
    causes = no_code_causes(rollouts, completions, {MEAN_TASK.task_id: FIM}, {MEAN_TASK.task_id: EXERCISES[0]})
    assert {k: v["cause"] for k, v in causes.items()} == {
        (MEAN_TASK.task_id, 0): "only comments", (MEAN_TASK.task_id, 1): "syntax error",
        (MEAN_TASK.task_id, 3): "empty", (MEAN_TASK.task_id, 4): "only comments"}
    assert causes[(MEAN_TASK.task_id, 1)]["detail"] == "expected ':' (line 1)"
    s = summarize(rollouts[:5], {MEAN_TASK.task_id: EXERCISES[0]}, None, {MEAN_TASK.task_id: "fim"}, causes)
    assert s["no_usable_code"]["by_cause"] == {"fim / stop": {"only comments": 2, "syntax error": 1, "empty": 1}}
    # One example of each cause, the most common first, then the rest (at most EXAMPLES).
    assert [(e["i"], e["cause"]) for e in s["no_usable_code"]["examples"]["fim / stop"]] == [
        (0, "only comments"), (1, "syntax error"), (3, "empty")]
    assert "    fim / stop, by cause: only comments 2, syntax error 1, empty 1" in summary_lines(s)
    assert "by_cause" not in summarize(rollouts[:5], {})["no_usable_code"]  # without causes: as before


def test_text_sha_and_stale_rollouts(toy: Path) -> None:
    assert text_sha("abc") == "ba7816bf8f01cfea"  # sha256("abc")[:16]
    completions = {MEAN_TASK.task_id: [(0, MEAN_TARGET, "stop"), (1, "    pass\n", "stop"), (2, "    pass\n", "stop")]}
    rows = [{**rollout(MEAN_TASK.task_id, 0, 1.0, True, body=MEAN_TARGET), "text_sha": text_sha(MEAN_TARGET)},
            {**rollout(MEAN_TASK.task_id, 1, 0.0, False, body="    pass\n"), "text_sha": text_sha("other text")},
            rollout(MEAN_TASK.task_id, 2, 0.0, False, body="    return 0\n"),  # no sha: its body is checked
            rollout("not in the file", 0, 0.0, None)]
    specs, exercises = {MEAN_TASK.task_id: FIM}, {MEAN_TASK.task_id: EXERCISES[0]}
    assert stale_rollouts(rows, completions, specs, exercises) == [(MEAN_TASK.task_id, 1), (MEAN_TASK.task_id, 2)]
    rows[2]["body"] = "    pass\n"  # what extract_body gives for that completion: not stale
    assert stale_rollouts(rows, completions, specs, exercises) == [(MEAN_TASK.task_id, 1)]


@needs_reportlog
def test_main_refuses_rollouts_of_other_completions(toy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pilot_files(toy)
    score_completions.main([*ARGS, "--workers", "1"])
    rows = read(toy / ROLLOUTS)
    assert all(r["text_sha"] for r in rows)
    completions = read(toy / "data" / "completions_toy-model.jsonl")  # a new sample replaces the old one
    completions[0]["text"] = as_model_answer("    return 0\n", MEAN_TASK, "fim")
    write(toy / "data" / "completions_toy-model.jsonl", completions)
    with pytest.raises(SystemExit, match="1 rollouts of 1 tasks in .* were made from other completions"):
        score_completions.main([*ARGS, "--workers", "1"])
    score_completions.main([*ARGS, "--summary-only"])  # the summary alone still works
    assert "summary of" in capsys.readouterr().out


def test_without_records_every_task_counts_as_not_recorded() -> None:
    s = summarize([rollout("t", 0, 1.0, True)], {}, validity={})
    assert s["oracle_validity"]["excluded"] == {"not recorded": 1} and s["false_positives"]["overall"]["rate"] is None


# ---------------------------------------------------------------- end to end on the toy repo


@needs_reportlog
def test_main_scores_every_completion_with_reward_and_oracle(toy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pilot_files(toy)
    score_completions.main([*ARGS, "--workers", "1"])
    out = capsys.readouterr().out
    assert "6 completions of 2 tasks: 6 to score now (2 tasks), 1 worker(s), oracle on all" in out
    rows = {(r["task_id"], r["i"]): r for r in read(toy / ROLLOUTS)}
    mean = [rows[(MEAN_TASK.task_id, i)] for i in range(3)]
    log = [rows[(LOG_TASK.task_id, i)] for i in range(3)]
    assert [(r["reward"], r["oracle_agree"]) for r in mean] == [(1.0, True), (0.0, False), (0.0, False)]
    # log_call's test never reads the result: every answer is rewarded, the oracle catches two.
    assert [(r["reward"], r["oracle_agree"]) for r in log] == [(1.0, True), (1.0, False), (1.0, False)]
    assert log[1]["body"] == "    pass\n" and "None here" in log[1]["info"]["oracle"]["mismatch"]
    assert [r["finish_reason"] for r in log] == ["stop", "stop", "length"]
    assert mean[0]["body"] == MEAN_TARGET and mean[0]["info"]["reward"]["n_passed"] == 2

    summary = json.loads((toy / SUMMARY).read_text(encoding="utf-8"))
    assert summary["p_hat"]["histogram"]["(0.25, 0.5]"] == 1 and summary["p_hat"]["histogram"]["1"] == 1
    assert summary["false_positives"]["overall"] == {"n_rewarded": 4, "n_with_verdict": 4, "n_disagree": 2,
                                                     "rate": 0.5}
    assert summary["false_positives"]["by_probe"] == {
        "no probe passes": {"n_rewarded": 1, "n_with_verdict": 1, "n_disagree": 0, "rate": 0.0},
        "some probe passes": {"n_rewarded": 3, "n_with_verdict": 3, "n_disagree": 2, "rate": 0.6667}}
    assert summary["false_positives"]["by_q_quartile"]["Q1"]["n_disagree"] == 2  # log_call, Q_raw 0.0
    assert summary["oracle_validity"] == {"n_valid": 2, "excluded": {}, "n_rewarded_excluded": 0}
    assert summary["false_positives"]["by_format"]["fim"]["n_disagree"] == 0
    assert summary["false_positives"]["by_format"]["chat"]["n_disagree"] == 2
    assert summary["finish_reason"] == {"n_known": 6, "n_length": 1, "share_length": 0.1667}
    assert "  0 < p_hat < 1 (learnable): 1/2 tasks (50.0 %)" in out

    score_completions.main([*ARGS, "--workers", "1"])  # resumed: nothing left
    assert "0 to score now (0 tasks)" in capsys.readouterr().out


@needs_reportlog
def test_oracle_only_on_rewarded_completions(toy: Path) -> None:
    pilot_files(toy)
    score_completions.main([*ARGS, "--workers", "1", "--oracle", "rewarded"])
    rows = {(r["task_id"], r["i"]): r for r in read(toy / ROLLOUTS)}
    assert rows[(MEAN_TASK.task_id, 1)]["oracle_agree"] is None
    assert rows[(MEAN_TASK.task_id, 1)]["info"]["oracle"]["reason"] == "not checked (reward 0)"
    assert rows[(LOG_TASK.task_id, 1)]["oracle_agree"] is False


@needs_reportlog
def test_a_failing_task_is_logged_and_retried(toy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pilot_files(toy)
    broken = {**EXERCISES[0], "target": "    not the code\n"}  # load_parts will refuse it
    write(toy / "data" / "exercises.jsonl", [broken, EXERCISES[1]])
    score_completions.main([*ARGS, "--workers", "1"])
    out = capsys.readouterr().out
    assert "ERROR RuntimeError" in out and "3 rollouts written" in out
    assert [e["task_id"] for e in read(toy / "data" / "debug" / "score_errors.jsonl")] == [MEAN_TASK.task_id]
    score_completions.main([*ARGS, "--workers", "1"])
    assert "3 to score now (1 tasks)" in capsys.readouterr().out  # tried again


def test_missing_inputs(toy: Path) -> None:
    with pytest.raises(SystemExit, match="exercises.jsonl not found"):
        score_completions.main(ARGS)
    write(toy / "data" / "exercises.jsonl", EXERCISES)
    with pytest.raises(SystemExit, match="completions_toy-model.jsonl not found"):
        score_completions.main(ARGS)


@needs_reportlog
@pytest.mark.skipif(os.name == "nt", reason="needs the fork start method (Linux/WSL)")
def test_worker_pool_gives_the_same_rollouts(toy: Path) -> None:
    pilot_files(toy)
    completions = group_completions(read(toy / "data" / "completions_toy-model.jsonl"))
    specs = {MEAN_TASK.task_id: FIM, LOG_TASK.task_id: CHAT}
    jobs, _ = make_jobs(completions, specs, {e["task_id"]: e for e in EXERCISES}, set())
    calls = Path("data") / "calls"
    assert run(jobs, toy / "seq.jsonl", toy / "err.jsonl", calls, 1) == (6, 0)
    assert run(jobs, toy / "pool.jsonl", toy / "err.jsonl", calls, 2, mp_context="fork", emit=lambda line: None) == (6, 0)
    key = lambda r: (r["task_id"], r["i"])  # noqa: E731 - completion order may differ
    strip = lambda r: {**r, "info": {**r["info"], "reward": {**r["info"]["reward"], "seconds": 0, "output": ""}}}  # noqa: E731
    assert sorted(map(strip, read(toy / "pool.jsonl")), key=key) == sorted(map(strip, read(toy / "seq.jsonl")), key=key)


# Answers that once could stop the run: each must only cost its own reward.
MISBEHAVING = {
    "killpg": ("    import os, signal\n    os.killpg(0, signal.SIGTERM)\n" + MEAN_TARGET, "the sandbox's launcher was killed by SIGTERM"),
    "kill parent (TERM)": ("    import os, signal\n    os.kill(os.getppid(), signal.SIGTERM)\n" + MEAN_TARGET,
                           "the sandbox's launcher was killed by SIGTERM"),
    "kill parent (KILL)": ("    import os, signal\n    os.kill(os.getppid(), signal.SIGKILL)\n" + MEAN_TARGET,
                           "the sandbox's launcher was killed by SIGKILL"),
    "endless loop": ("    while True:\n        pass\n", "time limit reached"),
}


@needs_reportlog
@needs_linux
@pytest.mark.parametrize("workers", [1, 2])  # in this process, and in a pool of worker processes
def test_misbehaving_answers_never_stop_the_scorer(toy: Path, monkeypatch: pytest.MonkeyPatch, workers: int) -> None:
    oracle.record(MEAN_TASK)
    monkeypatch.setattr(score_completions, "exercise_timeout", lambda task: 8)  # the loop's time limit
    monkeypatch.setattr(oracle, "CALL_LIMIT_MIN", 1.0)  # the loop's replay, per call
    bodies = [body for body, _ in MISBEHAVING.values()] + [MEAN_TARGET]  # the last one is right
    todo = [(i, as_model_answer(body, MEAN_TASK, "fim"), "stop") for i, body in enumerate(bodies)]
    written, failed = run([(EXERCISES[0], FIM, todo)], toy / "rollouts.jsonl", toy / "errors.jsonl",
                          Path("data") / "calls", workers, mp_context="fork", emit=lambda line: None)
    assert (written, failed) == (5, 0)  # no task error, no broken worker pool
    rows = sorted(read(toy / "rollouts.jsonl"), key=lambda r: r["i"])
    assert [r["reward"] for r in rows] == [0.0, 0.0, 0.0, 0.0, 1.0]
    for row, (_, reason) in zip(rows, MISBEHAVING.values()):
        assert row["info"]["reward"]["sandbox"].startswith(reason), row["info"]["reward"]["sandbox"]
        assert row["oracle_agree"] is False  # its replay died or hit its limits too
    assert rows[4]["info"]["reward"]["sandbox"] is None and rows[4]["oracle_agree"] is True
