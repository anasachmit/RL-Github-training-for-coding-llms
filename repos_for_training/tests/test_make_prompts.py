"""Tests for make_prompts.py and for the Kaggle notebook it feeds (kaggle/generate.ipynb).

They use the toy minicalc repo in tmp_path and a word-per-token stand-in tokenizer; nothing is
downloaded and data/ is never touched. The notebook itself needs a GPU: here it is checked to be
valid, to compile and to read the settings config.yaml really has; its settings cell is run on fake
Kaggle inputs, and its guards (one engine per session, the engine must be the model asked for) are
run without vLLM.
"""

from __future__ import annotations

import contextlib
import dataclasses
import glob
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

import pytest

import make_prompts
import prompts
from make_prompts import make_rows, prompts_path, select, summary_lines, write_jsonl_atomic
from prompts import PromptSpec, load_config, model_input, sample_spec
from test_extract import MEAN_TASK, make_minicalc
from test_probes import BOUNDS, CLAMP_TASK
from test_prompts import WordTokenizer

NOTEBOOK = Path(__file__).resolve().parent.parent / "kaggle" / "generate.ipynb"


@pytest.fixture
def toy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """work/repos/toy__minicalc with stats.py and bounds.py, as the current folder."""
    repo = make_minicalc(tmp_path / "work" / "repos", name="toy__minicalc")
    (repo / "minicalc" / "bounds.py").write_text(BOUNDS, encoding="utf-8", newline="\n")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def exercise(task: object, k_cov: int | None = 3) -> dict:
    """An exercise row: the task's fields plus minimal probes and quality."""
    return {**task.to_dict(), "probes": {"return_none": 0.0}, "quality": {"k_cov": k_cov, "Q_raw": 0.5}}


def test_prompts_path_names_the_tokenizer_series_and_kind() -> None:
    # One file for every base model of the series: the 1.5B and the 3B read the same prompts.
    assert prompts_path() == Path("data") / "prompts_Qwen2.5-Coder-base.jsonl"


def test_select_keeps_usable_exercises_once_in_sha256_order() -> None:
    rows = [exercise(dataclasses.replace(MEAN_TASK, task_id=f"t{i}")) for i in range(5)]
    rows.append(exercise(dataclasses.replace(MEAN_TASK, task_id="unusable"), k_cov=None))
    rows.append(rows[0])  # a duplicate line
    picked = select(rows, None)
    ids = [r["task_id"] for r in picked]
    assert sorted(ids) == [f"t{i}" for i in range(5)]  # unusable left out, the duplicate once
    assert ids == sorted(ids, key=lambda t: hashlib.sha256(t.encode("utf-8")).hexdigest())
    assert [r["task_id"] for r in select(rows, 2)] == ids[:2]
    assert select([{**MEAN_TASK.to_dict()}], None)[0]["task_id"] == MEAN_TASK.task_id  # a plain task row is usable


def test_make_rows_renders_with_the_step_0_spec(toy: Path) -> None:
    config = load_config()
    rows, skipped = make_rows([exercise(MEAN_TASK), exercise(CLAMP_TASK)], WordTokenizer(), config)
    assert skipped == Counter()
    assert {row["spec"]["format"] for row in rows} == {"fim"}  # a base model: FIM prompts only
    for row, task in zip(rows, (MEAN_TASK, CLAMP_TASK)):
        spec = sample_spec(task.task_id, 0, "train", config)
        assert row["task_id"] == task.task_id and row["spec"] == dataclasses.asdict(spec)
        assert row["prompt"] == model_input(task, spec, WordTokenizer(), config)
        assert row["n_prompt_tokens"] == len(row["prompt"].split())
        assert PromptSpec(**row["spec"]) == spec  # what score_completions.py rebuilds


def test_make_rows_skips_test_files_and_moved_checkouts(toy: Path) -> None:
    in_tests = dataclasses.replace(MEAN_TASK, task_id="t:tests/test_stats.py:test_mean@L6",
                                   file_path="tests/test_stats.py")
    moved = dataclasses.replace(MEAN_TASK, task_id="moved", target="    not the code\n")
    rows, skipped = make_rows([exercise(in_tests), exercise(moved), exercise(MEAN_TASK)], WordTokenizer(),
                              load_config())
    assert [r["task_id"] for r in rows] == [MEAN_TASK.task_id]
    assert skipped == Counter({"a test file (never shown)": 1, "the checkout no longer matches the task": 1})


def test_write_jsonl_atomic_replaces_the_whole_file(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "p.jsonl"
    write_jsonl_atomic(path, [{"a": 1}, {"a": 2}])
    write_jsonl_atomic(path, [{"a": 3}])
    assert path.read_text(encoding="utf-8") == '{"a": 3}\n' and not path.with_suffix(".jsonl.tmp").exists()


def test_summary_lines() -> None:
    rows = [{"spec": {"format": "fim"}, "n_prompt_tokens": 10}, {"spec": {"format": "chat"}, "n_prompt_tokens": 30}]
    assert summary_lines(rows, Counter({"a test file (never shown)": 2})) == [
        "  formats: chat 1, fim 1", "  prompt tokens: median 20, max 30", "  skipped 2 x a test file (never shown)"]


def test_main_writes_the_prompts_file(toy: Path, monkeypatch: pytest.MonkeyPatch,
                                      capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(prompts, "load_tokenizer", lambda config=None: WordTokenizer())
    (toy / "data").mkdir()
    fooled = {**exercise(CLAMP_TASK), "probes": {"first_arg": 1.0}, "quality": {"k_cov": 4, "Q_raw": 0.1}}
    failing = exercise(dataclasses.replace(MEAN_TASK, task_id="fails"), k_cov=None)
    (toy / "data" / "exercises.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in (exercise(MEAN_TASK), fooled, failing)), encoding="utf-8")
    make_prompts.main(["--out", "data/all.jsonl"])
    out = capsys.readouterr().out
    # A probe-fooled, low-Q_raw exercise is rendered; only the one with an error is left out.
    assert "2 prompts for Qwen2.5-Coder-base models (config: Qwen/Qwen2.5-Coder-1.5B, base: fim) -> data/all.jsonl" in out
    assert "skipped 1 x exercises with an error (the original code fails in the sandbox), whole file" in out
    make_prompts.main(["--out", "data/p.jsonl", "--limit", "1"])
    out = capsys.readouterr().out
    assert "1 prompts for Qwen2.5-Coder-base models" in out and "-> data/p.jsonl" in out
    [row] = [json.loads(line) for line in (toy / "data" / "p.jsonl").read_text(encoding="utf-8").splitlines()]
    assert row["task_id"] == select([exercise(MEAN_TASK), exercise(CLAMP_TASK)], 1)[0]["task_id"]


def test_main_needs_the_exercises(toy: Path) -> None:
    with pytest.raises(SystemExit, match="exercises.jsonl not found"):
        make_prompts.main([])


# ---------------------------------------------------------------- the Kaggle notebook


def notebook_code() -> list[str]:
    """The notebook's code cells, without shell lines (`!pip ...`)."""
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    return ["".join(line for line in cell["source"] if not line.lstrip().startswith("!"))
            for cell in nb["cells"] if cell["cell_type"] == "code"]


def test_the_notebook_is_valid_and_its_code_compiles() -> None:
    assert NOTEBOOK.read_text(encoding="utf-8").isascii()
    cells = notebook_code()
    assert len(cells) >= 4
    for i, source in enumerate(cells):
        compile(source, f"cell {i}", "exec")  # a SyntaxError fails the test
    assert any("pip install" in "".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"])


def test_the_notebook_reads_settings_that_config_yaml_has() -> None:
    code = "\n".join(notebook_code())
    config = load_config()
    for key in re.findall(r'generation\["(\w+)"\]', code):
        assert key in config["generation"], key
    assert 'config["model"]["name"]' in code and 'config["stop_strings"]' in code
    assert 'f"completions_{slug}.jsonl"' in code and '/prompts_*.jsonl"' in code  # the names the scripts use


def test_the_notebook_names_its_output_after_the_model_it_runs() -> None:
    code = "\n".join(notebook_code())
    assert "MODEL_NAME = None" in code and 'model_name = MODEL_NAME or config["model"]["name"]' in code
    assert 'return re.sub(r"[^A-Za-z0-9._-]", "-", name.rsplit("/", 1)[-1])' in code  # prompts.model_slug's rule
    assert '"/kaggle/input/**/config.yaml", recursive=True' in code  # nested dataset folders
    assert "prompts_path" not in code.split("out_path =")[1].split("\n")[0]  # never named after the prompts


def settings_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str | None) -> tuple[dict, str]:
    """Run the notebook's settings cell with MODEL_NAME = model, on a fake /kaggle/input.

    Returns:
        tuple[dict, str]: (the cell's variables, what it printed).
    """
    config = tmp_path / "input" / "config.yaml"
    config.parent.mkdir()
    config.write_text(Path(prompts.__file__).with_name("config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    prompts_file = config.with_name("prompts_Qwen2.5-Coder-base.jsonl")
    prompts_file.write_text(json.dumps({"task_id": "t", "spec": {"format": "fim"}, "prompt": "x"}) + "\n",
                            encoding="utf-8")
    real = glob.glob
    monkeypatch.setattr(glob, "glob", lambda pattern, recursive=False: (
        [str(config)] if pattern.endswith("config.yaml") else [str(prompts_file)] if "prompts_" in pattern
        else real(pattern, recursive=recursive)))
    cell = next(c for c in notebook_code() if "MODEL_NAME = None" in c)
    cell = cell.replace("MODEL_NAME = None", f"MODEL_NAME = {model!r}").replace('"/kaggle/working"',
                                                                               repr(str(tmp_path)))
    namespace: dict = {}
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        exec(compile(cell, "settings cell", "exec"), namespace)  # noqa: S102 - our own notebook
    return namespace, printed.getvalue()


def test_the_settings_cell_uses_model_name_and_names_the_output_after_it(tmp_path: Path,
                                                                         monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("yaml")
    ns, out = settings_run(tmp_path, monkeypatch, "Qwen/Qwen2.5-Coder-3B")
    assert ns["model_name"] == "Qwen/Qwen2.5-Coder-3B"
    assert Path(ns["out_path"]).name == "completions_Qwen2.5-Coder-3B.jsonl"  # not ..._Qwen2.5-Coder-base
    lines = out.splitlines()
    assert lines[0].startswith("generate.ipynb version ")  # an old copy of the notebook prints no version
    assert "model to load: Qwen/Qwen2.5-Coder-3B  (from MODEL_NAME;" in out
    assert f"output: {ns['out_path']}" in lines
    (tmp_path / "b").mkdir()
    ns, out = settings_run(tmp_path / "b", monkeypatch, None)
    assert ns["model_name"] == load_config()["model"]["name"]  # no MODEL_NAME: config.yaml's model
    assert "(from config.yaml model.name;" in out


def test_the_notebook_refuses_a_second_engine_or_the_wrong_one() -> None:
    cells = notebook_code()
    engine = next(c for c in cells if "llm = LLM(" in c)
    with pytest.raises(SystemExit, match="an engine is already loaded .*restart the kernel"):
        exec(engine, {"llm": object(), "LOADED_MODEL": "Qwen/Qwen2.5-Coder-1.5B"})  # noqa: S102 - before vLLM
    sampling = next(c for c in cells if "llm.generate(" in c)
    with pytest.raises(SystemExit, match="the engine holds Qwen/Qwen2.5-Coder-1.5B, the settings ask for "
                                         "Qwen/Qwen2.5-Coder-3B"):
        exec(sampling, {"LOADED_MODEL": "Qwen/Qwen2.5-Coder-1.5B", "model_name": "Qwen/Qwen2.5-Coder-3B"})  # noqa: S102


def test_the_notebook_passes_special_tokens_as_token_ids() -> None:
    code = "\n".join(notebook_code())
    assert "stop_token_ids=stop_ids" in code and "stop=stop_text or None" in code
    assert "stop_text = [s for s in stops if s not in vocab]" in code and "len(stop_text) > 4" in code
    markdown = "".join("".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"]
                       if c["cell_type"] == "markdown")
    assert "Never run the `LLM(...)` cell twice" in markdown and "!pkill -9 -f EngineCore" in markdown
