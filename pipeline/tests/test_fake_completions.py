"""Tests for fake_completions.py, on the toy minicalc repo in tmp_path (never data/ or work/)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import fake_completions
from fake_completions import as_model_answer, fake_rows
from mutants import mutants
from prompts import PromptSpec, extract_body
from test_extract import MEAN_TARGET, MEAN_TASK, make_minicalc
from test_probes import BOUNDS, CLAMP_TARGET, CLAMP_TASK

FIM = {"format": "fim", "instruction_id": 0, "marker_id": 0, "window_tokens": 1500}
CHAT = {"format": "chat", "instruction_id": 1, "marker_id": 1, "window_tokens": 1500}


@pytest.fixture
def toy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """work/repos/toy__minicalc with stats.py and bounds.py, as the current folder."""
    repo = make_minicalc(tmp_path / "work" / "repos", name="toy__minicalc")
    (repo / "minicalc" / "bounds.py").write_text(BOUNDS, encoding="utf-8", newline="\n")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_as_model_answer() -> None:
    assert as_model_answer(MEAN_TARGET, MEAN_TASK, "fim") == MEAN_TARGET
    chat = as_model_answer(MEAN_TARGET, MEAN_TASK, "chat")
    assert chat == ('Here is the missing code:\n```python\nif not xs:\n    raise ValueError("empty list")\n'
                    'return sum(xs) / len(xs)\n```\n')


@pytest.mark.parametrize("spec", [FIM, CHAT])
def test_extract_body_reads_every_fake_answer_back(toy: Path, spec: dict) -> None:
    for task in (MEAN_TASK, CLAMP_TASK):
        for body in (task.target, task.indent + "pass\n", *(b for _, b in mutants(task, 3))):
            assert extract_body(as_model_answer(body, task, spec["format"]), task, PromptSpec(**spec)) == body


def test_fake_rows(toy: Path) -> None:
    exercises = {t.task_id: t.to_dict() for t in (MEAN_TASK, CLAMP_TASK)}
    prompt_rows = [{"task_id": MEAN_TASK.task_id, "spec": FIM}, {"task_id": CLAMP_TASK.task_id, "spec": CHAT},
                   {"task_id": "not an exercise", "spec": FIM}]
    rows = fake_rows(prompt_rows, exercises)
    assert [(r["task_id"], r["i"]) for r in rows] == [(MEAN_TASK.task_id, i) for i in range(3)] + \
        [(CLAMP_TASK.task_id, i) for i in range(3)]
    assert rows[0]["text"] == MEAN_TARGET and rows[1]["text"] == "    pass\n"
    assert rows[2]["text"] == mutants(MEAN_TASK, 1)[0][1]
    assert rows[3]["text"].startswith("Here is the missing code:\n```python\nif x < low:")
    assert CLAMP_TARGET.splitlines()[0].strip() in rows[3]["text"]


def test_main(toy: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (toy / "data").mkdir()
    (toy / "data" / "exercises.jsonl").write_text(json.dumps(MEAN_TASK.to_dict()) + "\n", encoding="utf-8")
    (toy / "data" / "prompts.jsonl").write_text(json.dumps({"task_id": MEAN_TASK.task_id, "spec": FIM}) + "\n",
                                                encoding="utf-8")
    fake_completions.main(["--prompts", "data/prompts.jsonl", "--out", "data/fake.jsonl"])
    assert "3 fake completions of 1 tasks -> data/fake.jsonl" in capsys.readouterr().out
    assert len((toy / "data" / "fake.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    with pytest.raises(SystemExit, match="not found"):
        fake_completions.main(["--prompts", "data/none.jsonl", "--out", "data/x.jsonl"])
