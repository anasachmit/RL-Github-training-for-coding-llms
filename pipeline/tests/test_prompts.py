"""Tests for prompts.py.

Files are written in tmp_path (the toy minicalc repo plus a few files with tabs, CRLF and a
multi-line string), never data/ or work/. The real tokenizer of config.yaml is downloaded once
from the Hugging Face hub and cached (the hub's disk cache, plus one load per test session);
the tests that need it are skipped without network. test_real_prompts (marker `realtasks`)
renders every real task and reads its target back as an answer.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from pathlib import Path

import pytest

import prompts
from corpus import read_jsonl
from extract import Task
from holes import split_lines
from prompts import (CHAT_CLOSING, FIM_COMMENTS, FIM_POOLS, INSTRUCTIONS, MARKERS, OMITTED, POOLS, PromptSpec,
                     count_tokens, cut_at_dedent, extract_body, family_entry, file_context, kind_formats, line_kinds,
                     load_config, looks_like_python, model_input, model_slug, no_code_cause, prompts_slug, render,
                     sample_spec, shift_indent, statement_starts)
from test_extract import MEAN_TARGET, MEAN_TASK, STATS, make_minicalc
from test_probes import BOUNDS, CLAMP_TARGET, CLAMP_TASK

TABBED = 'def double(x):\r\n\t"""Twice x."""\r\n\ty = x * 2\r\n\treturn y\r\n'
TAB_TARGET = "\ty = x * 2\r\n\treturn y\r\n"
TAB_TASK = dataclasses.replace(MEAN_TASK, task_id="toy__minicalc:minicalc/tabbed.py:double@L3",
                               file_path="minicalc/tabbed.py", qualname="double", body_start=3, body_end=4,
                               indent="\t", target=TAB_TARGET, n_target_lines=2)
TEXT = 'def banner(name):\n    """Return a banner."""\n    text = """\n==========\n"""\n    return text + name\n'
TEXT_TARGET = '    text = """\n==========\n"""\n    return text + name\n'
TEXT_TASK = dataclasses.replace(MEAN_TASK, task_id="toy__minicalc:minicalc/text.py:banner@L3",
                                file_path="minicalc/text.py", qualname="banner", body_start=3, body_end=6,
                                target=TEXT_TARGET, n_target_lines=4)
FENCES = 'def strip_fence(reply):\n    """Remove a markdown fence."""\n    if "```" in reply:\n' \
         '        reply = reply.split("```")[1]\n    return reply.strip()'  # no final line break
FENCE_TARGET = '    if "```" in reply:\n        reply = reply.split("```")[1]\n    return reply.strip()'
FENCE_TASK = dataclasses.replace(MEAN_TASK, task_id="toy__minicalc:minicalc/fences.py:strip_fence@L3",
                                 file_path="minicalc/fences.py", qualname="strip_fence", body_start=3, body_end=5,
                                 target=FENCE_TARGET, n_target_lines=3)
# Each task's target as a model would write it in a chat reply: without the hole's indentation.
DEDENTED = {
    MEAN_TASK.task_id: 'if not xs:\n    raise ValueError("empty list")\nreturn sum(xs) / len(xs)\n',
    CLAMP_TASK.task_id: "if x < low:\n    return low\nif x > high:\n    return high\nreturn x\n",
    TAB_TASK.task_id: "y = x * 2\r\nreturn y\r\n",
    TEXT_TASK.task_id: 'text = """\n==========\n"""\nreturn text + name\n',  # the string's lines untouched
    FENCE_TASK.task_id: 'if "```" in reply:\n    reply = reply.split("```")[1]\nreturn reply.strip()',
}
TASKS = [MEAN_TASK, CLAMP_TASK, TAB_TASK, TEXT_TASK, FENCE_TASK]
FIM = PromptSpec("fim", 0, 0, 1500)
CHAT = [PromptSpec("chat", 0, m, 1500) for m in range(len(MARKERS))]


class WordTokenizer:
    """A stand-in tokenizer: one token per whitespace-separated word (exact budgets in tests)."""

    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        """The words of text."""
        return text.split()


@pytest.fixture(scope="session")
def tokenizer() -> object:
    """The tokenizer of config.yaml (downloaded once, then from the hub's cache)."""
    pytest.importorskip("tokenizers", reason="pip install tokenizers huggingface_hub")
    try:
        return prompts.load_tokenizer()
    except Exception as e:  # noqa: BLE001 - no network, hub down: skip rather than fail
        pytest.skip(f"cannot load the tokenizer of config.yaml: {e}")


@pytest.fixture
def toy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """work/repos/toy__minicalc with stats, bounds, a tab/CRLF file, a multi-line string file and a
    file with ``` in its code and no final line break."""
    repo = make_minicalc(tmp_path / "work" / "repos", name="toy__minicalc")
    for name, text in (("bounds.py", BOUNDS), ("tabbed.py", TABBED), ("text.py", TEXT), ("fences.py", FENCES)):
        (repo / "minicalc" / name).write_bytes(text.encode("utf-8"))  # bytes: CRLF and tabs kept as written
    prompts._CONTEXTS.clear()
    monkeypatch.chdir(tmp_path)
    return repo


# ---------------------------------------------------------------- configuration


def test_config_holds_the_model_specific_settings() -> None:
    config = load_config()
    assert config["model"]["family"] == "qwen" and config["prompt"]["window_tokens"] == 1500
    assert family_entry(config, "fim_tokens") == {"prefix": "<|fim_prefix|>", "suffix": "<|fim_suffix|>",
                                                  "middle": "<|fim_middle|>"}
    assert "<|endoftext|>" in family_entry(config, "stop_strings")
    assert load_config() is config  # parsed once


def test_an_unknown_family_says_what_to_add() -> None:
    config = {"model": {"family": "llama"}, "fim_tokens": {"qwen": {}}}
    with pytest.raises(KeyError, match="'llama' has no entry in fim_tokens: add one"):
        family_entry(config, "fim_tokens")


def test_count_tokens_accepts_both_tokenizer_apis() -> None:
    class WithIds:
        """Like `tokenizers`: encode returns an object with .ids."""
        def encode(self, text: str, add_special_tokens: bool = False) -> object:
            return type("Encoding", (), {"ids": [1, 2, 3]})()

    assert count_tokens(WithIds(), "x") == 3
    assert count_tokens(WordTokenizer(), "a b c d") == 4  # like `transformers`: a list


def test_the_real_tokenizer_counts(tokenizer: object) -> None:
    assert 5 <= count_tokens(tokenizer, "def mean(xs):\n    return sum(xs) / len(xs)\n") <= 20
    assert count_tokens(tokenizer, "<|fim_prefix|>") == 1  # a special token of the family


# ---------------------------------------------------------------- sample_spec


def test_sample_spec_is_fixed_per_task_and_step() -> None:
    assert sample_spec("t", 7) == sample_spec("t", 7)
    assert len({sample_spec("t", step) for step in range(50)}) > 1  # it varies with the step


def kind_config(kind: str, formats: list[str], window: int = 1500) -> dict:
    """A minimal config for sample_spec: a model kind and its formats."""
    return {"model": {"kind": kind}, "prompt": {"formats": {kind: formats}, "window_tokens": window}}


def test_a_base_model_gets_fim_prompts_only() -> None:
    assert load_config()["model"]["kind"] == "base" and kind_formats(load_config()) == ["fim"]
    train = [sample_spec(f"task{i}", step) for i in range(40) for step in range(10)]
    heldout = [sample_spec(f"task{i}", step, "heldout") for i in range(40) for step in range(10)]
    assert {s.format for s in train + heldout} == {"fim"} and {s.marker_id for s in train} == {0}
    assert {s.instruction_id for s in train} == set(FIM_POOLS["train"])  # every training comment, "none" included
    assert {s.instruction_id for s in heldout} == set(FIM_POOLS["heldout"])
    assert set(FIM_POOLS["train"]).isdisjoint(FIM_POOLS["heldout"]) and FIM_COMMENTS[0] is None


def test_chat_pools_never_mix_for_an_instruct_model() -> None:
    config = kind_config("instruct", ["chat"])
    train = [sample_spec(f"task{i}", step, config=config) for i in range(40) for step in range(10)]
    heldout = [sample_spec(f"task{i}", step, "heldout", config) for i in range(40) for step in range(10)]
    assert {s.instruction_id for s in train} == set(range(8))     # every training instruction is used
    assert {s.marker_id for s in train} == {0, 1}
    assert {s.instruction_id for s in heldout} == set(range(8, 12))
    assert {s.marker_id for s in heldout} == {2}
    assert set(POOLS["train"][0]).isdisjoint(POOLS["heldout"][0])
    assert {s.format for s in train} == {"chat"} and {s.window_tokens for s in train} == {1500}


def test_sample_spec_follows_the_config_and_rejects_unknown_pools() -> None:
    config = kind_config("instruct", ["fim", "chat"], window=800)
    assert {(s.format, s.window_tokens) for s in (sample_spec("t", i, config=config) for i in range(40))} == {
        ("fim", 800), ("chat", 800)}
    with pytest.raises(ValueError, match="pool must be one of"):
        sample_spec("t", 0, "test")


@pytest.mark.parametrize(("config", "message"), [
    (kind_config("base", ["fim", "chat"]), "chat prompts are for instruct models"),
    (kind_config("chatty", ["chat"]), "model.kind must be one of"),
    ({"model": {"kind": "base"}, "prompt": {"formats": {"instruct": ["chat"]}}}, "no formats for kind 'base'"),
])
def test_bad_kind_configs_are_refused(config: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        sample_spec("t", 0, config=config)


def test_prompts_slug_is_shared_by_every_size_of_a_series() -> None:
    assert prompts_slug() == "Qwen2.5-Coder-base"
    for tokenizer in ("Qwen/Qwen2.5-Coder-0.5B", "Qwen/Qwen2.5-Coder-1.5B", "Qwen/Qwen2.5-Coder-3B"):
        config = {"model": {"kind": "base", "tokenizer": tokenizer}}
        assert prompts_slug(config) == "Qwen2.5-Coder-base"
    assert prompts_slug({"model": {"kind": "instruct", "tokenizer": "org/Coder-7B"}}) == "Coder-instruct"


# ---------------------------------------------------------------- render


LONG_SOURCE = ("import os\nfrom sys import path\n\n" + "".join(f"x{i} = {i}\n" for i in range(30))
               + "def f():\n    return 1\n" + "".join(f"y{i} = {i}\n" for i in range(30)))


def long_parts() -> tuple[str, str, str]:
    """LONG_SOURCE cut around the hole `    return 1` (line 35)."""
    lines = split_lines(LONG_SOURCE)
    return "".join(lines[:34]), lines[34], "".join(lines[35:])


def test_window_takes_the_nearest_lines_within_the_budget() -> None:
    before, after = file_context(*long_parts(), WordTokenizer(), budget=12)
    # Alternating: "def f():" (2 words), "y0 = 0" (3), "x29 = 29" (3), "y1 = 1" (3); the next line
    # on either side would make 14 > 12.
    assert before == "import os\nfrom sys import path\n" + OMITTED + "x29 = 29\ndef f():\n"
    assert after == "y0 = 0\ny1 = 1\n" + OMITTED


def test_window_shows_the_whole_file_when_it_fits() -> None:
    prefix, target, suffix = long_parts()
    assert file_context(prefix, target, suffix, WordTokenizer(), budget=10_000) == (prefix, suffix)


def test_imports_just_above_the_window_need_no_omission_mark() -> None:
    lines = split_lines("import os\ndef f():\n    return 1\n")
    # Budget 2: only "def f():" fits; `import os` is added on top, with no line skipped in between.
    assert file_context("".join(lines[:2]), lines[2], "", WordTokenizer(), budget=2) == ("import os\ndef f():\n", "")


def test_render_fim(toy: Path, tokenizer: object) -> None:
    prompt = render(MEAN_TASK, FIM, tokenizer)
    lines = split_lines(STATS)  # the hole is lines 3-5; the whole file fits the window
    assert prompt == "<|fim_prefix|>" + "".join(lines[:2]) + "<|fim_suffix|>" + "".join(lines[5:]) + "<|fim_middle|>"
    assert MEAN_TARGET not in prompt


def test_render_fim_with_a_comment_above_the_hole(toy: Path, tokenizer: object) -> None:
    prompt = render(MEAN_TASK, PromptSpec("fim", 2, 0, 1500), tokenizer)
    lines = split_lines(STATS)
    assert prompt == ("<|fim_prefix|>" + "".join(lines[:2]) + "    # Fill in the missing code.\n" + "<|fim_suffix|>"
                      + "".join(lines[5:]) + "<|fim_middle|>")
    assert render(MEAN_TASK, PromptSpec("fim", 0, 0, 1500), tokenizer) == render(MEAN_TASK, FIM, tokenizer)


def test_render_chat(toy: Path, tokenizer: object) -> None:
    prompt = render(MEAN_TASK, PromptSpec("chat", 3, 1, 1500), tokenizer)
    lines = split_lines(STATS)
    assert prompt == (INSTRUCTIONS[3] + "\n\nFile `minicalc/stats.py`:\n```python\n" + "".join(lines[:2])
                      + "    <MISSING CODE>\n" + "".join(lines[5:]) + "```\n\n" + CHAT_CLOSING)
    assert "raise ValueError" not in prompt  # the hidden code is not shown


def test_model_slug() -> None:
    assert model_slug() == "Qwen2.5-Coder-1.5B"
    assert model_slug({"model": {"name": "org/My Model:v2"}}) == "My-Model-v2"


def test_model_input_wraps_only_chat_prompts(toy: Path) -> None:
    config = load_config()
    fim = model_input(MEAN_TASK, FIM, WordTokenizer(), config)
    assert fim == render(MEAN_TASK, FIM, WordTokenizer(), config)
    chat = model_input(MEAN_TASK, CHAT[0], WordTokenizer(), config)
    message = render(MEAN_TASK, CHAT[0], WordTokenizer(), config)
    assert chat.startswith("<|im_start|>system\n") and chat.endswith("<|im_end|>\n<|im_start|>assistant\n")
    assert "<|im_start|>user\n" + message + "<|im_end|>" in chat  # the message unchanged, braces included
    without = {**config, "chat_template": {}}
    with pytest.raises(KeyError, match="chat_template"):
        model_input(MEAN_TASK, CHAT[0], WordTokenizer(), without)


def test_config_has_the_generation_settings() -> None:
    generation = load_config()["generation"]
    assert (generation["n"], generation["temperature"]) == (8, 1.0)
    assert generation["max_tokens"] >= 512 and generation["max_model_len"] > generation["max_tokens"]


def test_render_never_shows_a_test_file(toy: Path) -> None:
    test_task = dataclasses.replace(MEAN_TASK, file_path="tests/test_stats.py")
    with pytest.raises(ValueError, match="is a test file"):
        render(test_task, FIM, WordTokenizer())


def test_render_rejects_an_unknown_format(toy: Path) -> None:
    with pytest.raises(ValueError, match="unknown prompt format"):
        render(MEAN_TASK, PromptSpec("xml", 0, 0, 100), WordTokenizer())


# ---------------------------------------------------------------- indentation


def test_line_kinds() -> None:
    lines = split_lines('    x = """\ncol0\n"""\n    y = [1,\n  2]\n    # note\n\n    return x\n')
    assert line_kinds(lines) == ["code", "string", "string", "code", "cont", "comment", "blank", "code"]
    assert line_kinds(["Here's the code:\n"]) is None  # prose: an unclosed quote


def test_shift_indent_keeps_strings_and_blank_lines() -> None:
    lines = split_lines(TEXT_TARGET)
    assert "".join(shift_indent(lines, "")) == DEDENTED[TEXT_TASK.task_id]
    assert "".join(shift_indent(shift_indent(lines, ""), "    ")) == TEXT_TARGET
    assert shift_indent(["if x:\n", "\n", "    y = 1\n"], "\t") == ["\tif x:\n", "\n", "\t    y = 1\n"]


# ---------------------------------------------------------------- extract_body


def fence(code: str, language: str = "python") -> str:
    """A markdown fenced block, the closing fence on its own line as a model writes it."""
    return f"```{language}\n{code}" + ("" if code.endswith("\n") else "\n") + "```"


def answers(task: Task) -> dict[str, tuple[str, PromptSpec]]:
    """Ways a model can return the target: name -> (raw answer, spec it answers)."""
    dedented = DEDENTED[task.task_id]
    return {
        "fim": (task.target, FIM),
        "fim_stop_token": (task.target + "<|endoftext|>def other():\n", FIM),
        "fim_no_final_line_break": (task.target.rstrip("\r\n"), FIM),
        "fim_leading_blank_line": ("\n" + task.target, FIM),
        "chat_fenced": (fence(dedented), CHAT[0]),
        "chat_fenced_with_original_indent": (fence(task.target) + "\n", CHAT[1]),
        "chat_fence_never_closed": ("```python\n" + dedented, CHAT[2]),
        "chat_prose_around_the_fence": ("Sure! Here you go.\n" + fence(dedented, "py") + "\nLet me know.", CHAT[0]),
        "chat_prose_without_fence": ("Here is the code:\n\n" + dedented + "\nIt handles every case.\n", CHAT[1]),
        "chat_marker_kept": (fence(MARKERS[0] + "\n" + dedented), CHAT[0]),
    }


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.qualname)
def test_the_target_comes_back_exactly_in_every_format(toy: Path, task: Task) -> None:
    for name, (raw, spec) in answers(task).items():
        assert extract_body(raw, task, spec) == task.target, name


def test_whole_function_answers(toy: Path) -> None:
    same_doc = 'def mean(xs):\n    """Return the arithmetic mean of a non-empty list."""\n' + MEAN_TARGET
    other_doc = 'def mean(xs):\n    """Average."""\n' + MEAN_TARGET
    no_doc = "def mean(xs):\n" + MEAN_TARGET
    for raw in (same_doc, other_doc, no_doc, "Here:\n```python\n" + other_doc + "```\nExplanation: ..."):
        assert extract_body(raw, MEAN_TASK, CHAT[0]) == MEAN_TARGET, raw
    whole_file = "```python\n" + STATS + "```"  # the whole file, the next function included
    assert extract_body(whole_file, MEAN_TASK, CHAT[0]) == MEAN_TARGET


def test_repeated_context_is_removed(toy: Path) -> None:
    doc = '    """Return the arithmetic mean of a non-empty list."""\n'
    following = 'def log_call(name, level="info"):\n    """Log a call and return the message."""\n'
    assert extract_body(doc + MEAN_TARGET, MEAN_TASK, FIM) == MEAN_TARGET  # starts with the line above
    assert extract_body(MEAN_TARGET + "\n" + following, MEAN_TASK, FIM) == MEAN_TARGET  # runs into the next def


@pytest.mark.parametrize("raw", ["", "<|endoftext|>", "```python\n```", "\n   \n", "Sorry, I cannot do that.",
                                 "```python\n# TODO: implement\n```", "def mean(xs):\n"])
def test_unusable_answers_give_an_empty_body(toy: Path, raw: str) -> None:
    assert extract_body(raw, MEAN_TASK, CHAT[0]) == ""


def test_statement_starts_survive_a_cut_text() -> None:
    assert statement_starts(["    x = (1,\n", "  2)\n", "    # c\n", "    return x\n"]) == [0, 3]
    assert statement_starts(["        a = 1\n", '        s = """cut\n']) == [0, 1]   # an open string
    assert statement_starts(["        a = 1\n", "    @dec\n", "    def g():\n"]) == [0, 1]  # dedent to an unknown level


@pytest.mark.parametrize(("raw", "expected"), [
    # The model goes on with the next function (dedented), cut by max_tokens inside its docstring.
    (MEAN_TARGET + '\ndef median(xs):\n    """Return the', MEAN_TARGET),
    # A module comment and a decorator after the hole: both belong to what follows.
    (MEAN_TARGET + "\n\n# ---- helpers ----\n@cache\ndef other():\n    pass\n", MEAN_TARGET),
    # A continuation line less indented than the code is not a dedent.
    ("    total = (sum(xs) +\n  0)\n    return total / len(xs)\n", "    total = (sum(xs) +\n  0)\n    return total / len(xs)\n"),
])
def test_cut_at_dedent(raw: str, expected: str) -> None:
    assert "".join(cut_at_dedent(split_lines(raw))) == expected


def test_a_chat_answer_at_column_zero_is_not_cut() -> None:
    lines = split_lines(DEDENTED[MEAN_TASK.task_id] + "def helper():\n    pass\n")
    assert cut_at_dedent(lines) == lines


def test_fim_answers_that_go_on_past_the_hole(toy: Path) -> None:
    rambles = [
        MEAN_TARGET + '\ndef median(xs):\n    """Middle value.\n    Long docstring cut by max_tokens',
        MEAN_TARGET + "\n# Section\n@staticmethod\ndef helper(\n",  # dedent to a level never opened
        # A fence inside the ramble: a FIM middle is code, the fence is not the answer.
        MEAN_TARGET + '\ndef other():\n    """Example:\n    ```python\n    x = 1\n    ```\n',
    ]
    for raw in rambles:
        assert extract_body(raw, MEAN_TASK, FIM) == MEAN_TARGET, raw


def test_a_repeated_fim_comment_is_dropped(toy: Path) -> None:
    spec = PromptSpec("fim", 2, 0, 1500)  # "# Fill in the missing code." above the hole
    assert extract_body("    # Fill in the missing code.\n" + MEAN_TARGET, MEAN_TASK, spec) == MEAN_TARGET
    old = PromptSpec("fim", 7, 1, 1500)  # a FIM spec from before the comments: id 7 means nothing
    assert extract_body(MEAN_TARGET, MEAN_TASK, old) == MEAN_TARGET


def test_a_different_correct_answer_is_kept(toy: Path) -> None:
    raw = "```python\nif len(xs) == 0:\n    raise ValueError('no data')\nreturn sum(xs) / len(xs)\n```"
    assert extract_body(raw, MEAN_TASK, CHAT[0]) == (
        "    if len(xs) == 0:\n        raise ValueError('no data')\n    return sum(xs) / len(xs)\n")


# ---------------------------------------------------------------- real tasks (on demand)


@pytest.mark.realtasks
def test_real_prompts(tokenizer: object) -> None:
    path = Path("data") / "tasks.jsonl"
    if not path.exists():
        pytest.skip("run from the folder that holds data/ and work/ (in WSL: ~/repos_for_training)")
    config = load_config()
    failures, sizes = [], Counter()
    for task in (Task.from_dict(r) for r in read_jsonl(path)):
        fim = render(task, PromptSpec("fim", 0, 0, config["prompt"]["window_tokens"]), tokenizer)
        chat = render(task, PromptSpec("chat", 0, 2, config["prompt"]["window_tokens"]), tokenizer)
        assert fim.startswith("<|fim_prefix|>") and fim.endswith("<|fim_middle|>"), task.task_id
        assert f"{task.indent}...\n" in chat, task.task_id
        sizes[min(count_tokens(tokenizer, fim) // 500 * 500, 3000)] += 1
        dedented = "".join(shift_indent(split_lines(task.target), ""))
        for name, raw, spec in (("fim", task.target, FIM), ("chat", fence(dedented), CHAT[0])):
            if extract_body(raw, task, spec) != task.target:
                failures.append(f"{name}: {task.task_id}")
    print("fim prompt tokens (by 500):", dict(sorted(sizes.items())))
    assert failures == []


# ---------------------------------------------------------------- why there is no usable code


@pytest.mark.parametrize(("line", "expected"), [
    ('"a": 1,', True),            # a line of a dict
    ("foo(", True),               # opens a call
    ("else:", True),
    ("except ValueError as e:", True),
    ("})", True),
    ("x = [i for i in y]", True),
    ("Here is the implementation of the function.", False),
    ("Get-WmiObject Win32_Process | `", False),  # PowerShell
    ("if bundle_root is None", True),             # code that forgot its ":"
    ("return x if ok else raise ValueError(x)", True),  # code with a mistake: starts with a keyword
    ("\u53c2\u6570 above \u8c03\u7528 (#139)", False),  # Chinese prose: two names in a row
])
def test_looks_like_python(line: str, expected: bool) -> None:
    assert looks_like_python(line) is expected


@pytest.mark.parametrize(("raw", "expected"), [
    ("", ("empty", "")),
    ("  \n<|endoftext|>    return 1\n", ("empty", "")),  # nothing before the stop string
    ("    # TODO: implement\n    # (the caller checks xs)\n", ("only comments", "")),
    ("    if not xs\n", ("syntax error", "expected ':' (line 1)")),  # one line: no trimming can save it
    ("    return xs.sum() if xs else raise ValueError('empty list')\n", ("syntax error", "invalid syntax (line 1)")),
    ("    return sum(xs) / (len(xs)\n", ("unfinished (open bracket, string or block at the end)",
                                        "'(' was never closed (line 1)")),
    ("    if xs:\n", ("unfinished (open bracket, string or block at the end)",  # line numbers of the body
                     "expected an indented block after 'if' statement on line 1 (line 1)")),
    ("Here is how to compute the mean of the numbers.\nDivide their sum by their count, then stop.\n",
     ("not Python (prose or another language)", "Here is how to compute the mean of the numbers.")),
    ('def log_call(name, level="info"):\n    """Log a call and return the message."""\n',
     ("only an echo of the prompt", "")),  # the code after the hole, repeated
    (MEAN_TARGET, ("usable", "")),
])
def test_no_code_cause(toy: Path, raw: str, expected: tuple[str, str]) -> None:
    assert no_code_cause(raw, MEAN_TASK, FIM) == expected
    assert (extract_body(raw, MEAN_TASK, FIM) == "") is (expected[0] != "usable")  # the same steps

