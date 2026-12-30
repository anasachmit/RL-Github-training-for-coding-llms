"""Smoke-test completions: answers whose outcome is known in advance, written like a model's.

  prompts file --> per task, in the format of its prompt (fim: the hole's lines as they are;
                   chat: a ```python fence around the dedented lines, after a short sentence):
                     i = 0  the target              reward 1, the oracle agrees
                     i = 1  `pass`                  reward 0 (B4 checked it), the oracle disagrees
                     i = 2  the task's first mutant (if it has one): killed or a survivor
               --> completions file {"task_id", "i", "text"}, the layout kaggle/generate.ipynb writes

score_completions.py on this file must give p_hat 1/3 or 2/3 for every task, and any reward-1
mutant the oracle catches shows up as a false positive: a check of the whole pipeline before
spending GPU time.

Run it from the folder that holds data/ and work/ (in WSL: ~/repos_for_training):

  python3 fake_completions.py --prompts data/smoke/prompts.jsonl --exercises data/smoke/exercises.jsonl \\
      --out data/smoke/completions.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mutants
from corpus import read_jsonl
from extract import DATA, Task
from holes import split_lines
from make_prompts import write_jsonl_atomic
from oracle import task_of
from prompts import shift_indent


def as_model_answer(body: str, task: Task, fmt: str) -> str:
    """A hole body written the way a model answers in a prompt format.

    Args:
        body (str): the lines (indented like the hole).
        task (Task): the task (unused for fim; kept for symmetry and future formats).
        fmt (str): "fim" (the middle: the lines themselves) or "chat" (a reply with a fence).

    Returns:
        str: the raw completion text.
    """
    if fmt == "fim":
        return body
    code = "".join(shift_indent(split_lines(body), ""))  # a chat reply starts its code at column 0
    if not code.endswith("\n"):
        code += "\n"
    return f"Here is the missing code:\n```python\n{code}```\n"


def fake_rows(prompt_rows: list[dict], exercises: dict[str, dict]) -> list[dict]:
    """The fake completions of every prompt whose task is in the exercises.

    Args:
        prompt_rows (list[dict]): lines of a prompts file (task_id, spec).
        exercises (dict[str, dict]): task_id -> exercise row.

    Returns:
        list[dict]: {"task_id", "i", "text"} rows: target, pass, then the first mutant if any.
    """
    rows = []
    for prompt in prompt_rows:
        if prompt["task_id"] not in exercises:
            continue
        task, fmt = task_of(exercises[prompt["task_id"]]), prompt["spec"]["format"]
        bodies = [task.target, task.indent + "pass\n"]
        found = mutants.mutants(task, 1)  # the first in round-robin order: deterministic
        if found:
            bodies.append(found[0][1])
        rows += [{"task_id": task.task_id, "i": i, "text": as_model_answer(body, task, fmt)}
                 for i, body in enumerate(bodies)]
    return rows


def main(argv: list[str] | None = None) -> None:
    """Write the fake completions of a prompts file.

    Args:
        argv (list[str] | None): the arguments (default: sys.argv[1:]).

    Raises:
        SystemExit: if an input file is missing.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prompts", required=True)
    p.add_argument("--exercises", default=str(DATA / "exercises.jsonl"))
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    for path in (args.prompts, args.exercises):
        if not Path(path).exists():
            sys.exit(f"error: {Path(path).as_posix()} not found")
    exercises = {r["task_id"]: r for r in read_jsonl(Path(args.exercises))}
    rows = fake_rows(read_jsonl(Path(args.prompts)), exercises)
    write_jsonl_atomic(Path(args.out), rows)
    print(f"{len(rows)} fake completions of {len({r['task_id'] for r in rows})} tasks -> {Path(args.out).as_posix()}")


if __name__ == "__main__":
    main()
