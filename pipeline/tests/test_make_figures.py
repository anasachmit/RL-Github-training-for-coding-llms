"""Tests for make_figures.py.

collect runs on a tiny handmade data/ folder in tmp_path; the plots need matplotlib (skipped
without it) and are checked by what the SVG files say, not by how they look.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import make_figures
from make_figures import collect, model_numbers, model_size, pilot_models, plot, rejection_group, share


def summary(learnable: int, valid: int = 2) -> dict:
    """A minimal pilot summary (only the fields make_figures reads), for 4 tasks."""
    rate = {"n_rewarded": 3, "n_with_verdict": 3, "n_disagree": 1, "rate": 0.3333}
    return {"n_tasks": 4, "n_completions": 32, "mean_reward": 0.25, "q_raw_quartile_bounds": [0, 0.5, 0.7, 0.9, 1],
            "finish_reason": {"n_known": 32, "n_length": 4, "share_length": 0.125},
            "p_hat": {"n_tasks": 4, "n_learnable": learnable,
                      "histogram": {"0": 4 - learnable, "(0, 0.25]": learnable, "1": 0},
                      "by_size": {"1-3": {"n_tasks": 3, "n_learnable": learnable},
                                  "16+": {"n_tasks": 1, "n_learnable": 0}}},
            "oracle_validity": {"n_valid": valid, "excluded": {"no stable calls": 2}},
            "false_positives": {"overall": rate, "by_probe": {"no probe passes": {**rate, "n_disagree": 0},
                                                              "some probe passes": rate},
                                "by_q_quartile": {"Q1": rate, "Q4": {**rate, "n_disagree": 0}},
                                "by_size": {"1-3": rate}},
            "no_usable_code": {"overall": {"n": 32, "n_empty": 2, "share_empty": 0.0625},
                               "by_cause": {"fim / stop": {"only comments": 2}}}}


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write a JSONL file."""
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """A data/ folder with every file collect reads: 4 candidates, 2 rejected, 2 built, 2 models."""
    folder = tmp_path / "data"
    folder.mkdir()
    write_jsonl(folder / "candidates.jsonl", [{"name": f"o/r{i}"} for i in range(4)])
    write_jsonl(folder / "rejected.jsonl", [{"name": "o/r2", "reason": "heavy dependencies declared: ['torch']"},
                                            {"name": "o/r3", "reason": "only 0 stable passing tests"}])
    write_jsonl(folder / "repos.jsonl", [{"name": "o/r0", "split": "train"}, {"name": "o/r1", "split": "test"}])
    write_jsonl(folder / "extract_stats.jsonl", [
        {"repo": "o/r0", "n_holes": 10, "n_length_ok": 8, "n_covered": 6, "n_verified": 4, "n_kept": 3,
         "rejections": {"length: too short": 2, "coverage: no covering test": 2}},
        {"repo": "o/r1", "n_holes": 5, "n_length_ok": 4, "n_covered": 2, "n_verified": 1, "n_kept": 1,
         "rejections": {"coverage: no covering test": 2}}])
    write_jsonl(folder / "exercises.jsonl", [
        {"task_id": "a", "probes": {"return_none": 1.0}, "quality": {"Q_raw": 0.5, "survivors": ["constant"]}},
        {"task_id": "b", "probes": {"return_none": 0.0}, "quality": {"Q_raw": 0.9, "survivors": []}},
        {"task_id": "c", "probes": {}, "quality": {"Q_raw": None}}])
    for slug, learnable in (("toy-3B", 2), ("toy-1.5B", 1)):
        (folder / f"pilot_summary_{slug}.json").write_text(json.dumps(summary(learnable)), encoding="utf-8")
    (folder / "pilot_summary_toy-1.5B.with_trial.json").write_text("{}", encoding="utf-8")  # a backup: ignored
    return folder


@pytest.mark.parametrize(("reason", "group"), [
    ("heavy dependencies declared: ['torch']", "heavy ML dependencies"),
    ("install -e . failed: no setup.py", "install failed"),
    ("only 3 stable passing tests", "too few stable tests"),
    ("suite takes 158s > 120.0s", "suite slower than the limit"),
    ("217 packages > 150", "too many packages"),
    ("pytest produced no report (collection crashed?)", "other"),
])
def test_rejection_group(reason: str, group: str) -> None:
    assert rejection_group(reason) == group


def test_model_size_and_order(data: Path) -> None:
    assert model_size("Qwen2.5-Coder-1.5B") == 1.5 and model_size("Qwen2.5-Coder-3B") == 3.0
    assert model_size("no-size") == float("inf")
    assert pilot_models(data) == ["toy-1.5B", "toy-3B"]  # smallest first, the backup left out


def test_share() -> None:
    assert share([1, 4]) == 0.25 and share([0, 0]) == 0.0


def test_model_numbers() -> None:
    m = model_numbers(summary(2))
    assert m["learnable"] == [2, 4] and m["by_size"] == {"1-3": [2, 3], "16+": [0, 1]}
    assert m["fpr"] == [1, 3] and m["fpr_by_probe"] == {"no probe passes": [0, 3], "some probe passes": [1, 3]}
    assert (m["oracle_valid"], m["no_usable_code"], m["mean_reward"]) == (2, [2, 32], 0.25)
    assert m["fpr_by_q"] == {"Q1": [1, 3], "Q4": [0, 3]} and m["fpr_by_size"] == {"1-3": [1, 3]}
    assert m["histogram"] == {"0": 2, "(0, 0.25]": 2, "1": 0} and m["q_bounds"] == [0, 0.5, 0.7, 0.9, 1]
    assert (m["cut"], m["oracle_excluded"]) == ([4, 32], {"no stable calls": 2})
    assert m["no_code_causes"] == {"fim / stop": {"only comments": 2}}
    old = model_numbers({k: v for k, v in summary(1).items() if k not in ("finish_reason", "q_raw_quartile_bounds")})
    assert old["cut"] == [0, 0] and old["q_bounds"] is None  # an older summary: the new keys stay empty


def test_collect(data: Path) -> None:
    numbers = collect(data)
    assert numbers["corpus"] == {"candidates": 4, "rejected": 2, "built": 2, "train": 1, "test": 1,
                                 "rejections": {"heavy ML dependencies": 1, "too few stable tests": 1}}
    assert numbers["extraction"] == {"repos": 2, "holes": 15, "length_ok": 12, "covered": 8, "checked": 5, "kept": 4,
                                     "rejections": {"coverage: no covering test": 4, "length: too short": 2}}
    assert numbers["exercises"] == {"n": 3, "probe_fooled": 1, "probe_hits": {"return_none": 1},
                                    "surviving_mutants": {"constant": 1}, "q_raw_median": 0.7,
                                    "q_raw_quartiles": [0.6, 0.7, 0.8]}
    assert list(numbers["models"]) == ["toy-1.5B", "toy-3B"]
    assert list(collect(data, ["toy-3B"])["models"]) == ["toy-3B"]


def test_collect_needs_the_data_files(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="candidates.jsonl not found"):
        collect(tmp_path)


def test_plot_writes_the_five_figures(data: Path, tmp_path: Path) -> None:
    pytest.importorskip("matplotlib")
    paths = plot(collect(data), tmp_path / "figures")
    assert [p.name for p in paths] == ["funnel.svg", "learnability.svg", "p_hat.svg", "false_positives.svg",
                                       "fpr_by_mutation.svg"]
    funnel, learn, p_hat, fp, mutation = (p.read_text(encoding="utf-8") for p in paths)
    assert "Pass rate per task over 8 samples" in p_hat and "learnable band" in p_hat
    assert "Q_raw &lt;= 0.50" in mutation and "1/3" in mutation and "0/3" in mutation
    assert "From GitHub search to verified, ranked exercises" in funnel and "heavy ML dependencies 1" in funnel
    assert "toy-1.5B" in learn and "toy-3B" in learn and "50%" in learn  # 2 of 4 tasks learnable for the 3B
    assert "a probe fools the tests" in fp and "1/3" in fp
    assert "<dc:date>" not in funnel  # no date: an unchanged figure gives an unchanged file


def test_main_collects_then_plots(data: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                  capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("matplotlib")
    figures = tmp_path / "out"
    make_figures.main(["collect", "--data", str(data), "--figures", str(figures)])
    assert json.loads((figures / "pilot_numbers.json").read_text(encoding="utf-8"))["exercises"]["n"] == 3
    make_figures.main(["plot", "--figures", str(figures)])
    assert sorted(p.name for p in figures.glob("*.svg")) == ["false_positives.svg", "fpr_by_mutation.svg", "funnel.svg",
                                                            "learnability.svg", "p_hat.svg"]
    with pytest.raises(SystemExit, match="run collect first"):
        make_figures.main(["plot", "--figures", str(tmp_path / "empty")])
    assert "numbers ->" in capsys.readouterr().out
