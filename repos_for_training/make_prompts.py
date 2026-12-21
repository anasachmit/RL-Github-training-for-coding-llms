"""Pilot step 3a: render the prompts of the learnability pilot once, for a GPU that sees no repo.

  data/exercises.jsonl --> every exercise without an error: its original code passes its covering
                           tests in the sandbox (quality.k_cov is not None). Nothing is filtered on
                           quality: exercises a probe fools and low-Q_raw ones are rendered too, the
                           pilot compares them. Sha256 order of the ids, --limit
                       --> spec   = prompts.sample_spec(task_id, step=0, pool="train")
                                    (config.yaml model.kind: base -> fim only, with or without a
                                    comment line above the hole; instruct -> chat)
                       --> prompt = prompts.model_input(task, spec, tokenizer)
                                    (fim: the FIM prompt; chat: the message in the chat template)
                       --> data/prompts_<series>-<kind>.jsonl, e.g. prompts_Qwen2.5-Coder-base.jsonl
                             {"task_id", "spec": {format, instruction_id, marker_id, window_tokens},
                              "prompt", "n_prompt_tokens"}

The sampling notebook (kaggle/generate.ipynb) needs only this file and config.yaml: everything
that reads the repos happens here, and score_completions.py reads the specs back to extract the
answers. The file is named after the tokenizer's series and the model kind (prompts.prompts_slug),
not after one model: every size of a series shares its tokenizer, so Qwen2.5-Coder-1.5B and -3B
(both base) sample from the same file, and their completions can be compared prompt by prompt.

Run it from the folder that holds data/ and work/ (in WSL: ~/repos_for_training):

  python3 make_prompts.py                     # every exercise without an error
  python3 make_prompts.py --limit 20 --out data/prompts_Qwen2.5-Coder-base-first20.jsonl   # a trial
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import prompts
from corpus import read_jsonl
from extract import DATA
from oracle import task_of, usable


def prompts_path(config: dict | None = None) -> Path:
    """The default output: data/prompts_<series>-<kind>.jsonl (see prompts.prompts_slug)."""
    return DATA / f"prompts_{prompts.prompts_slug(config)}.jsonl"


def select(rows: list[dict], limit: int | None) -> list[dict]:
    """The exercises to render: those without an error, once each, in sha256 order, cut at limit.

    "Without an error" (oracle.usable) means the original code passed its covering tests in the
    sandbox. Probe status and Q_raw play no part.

    The sha256 order mixes the repos, so a --limit is a fair sample (the order exercises.py uses).

    Args:
        rows (list[dict]): lines of data/exercises.jsonl.
        limit (int | None): the most to keep; None = all.

    Returns:
        list[dict]: the selected rows.
    """
    unique = {r["task_id"]: r for r in rows if usable(r)}
    order = sorted(unique.values(), key=lambda r: hashlib.sha256(r["task_id"].encode("utf-8")).hexdigest())
    return order[:limit]


def make_rows(rows: list[dict], tokenizer: object, config: dict, step: int = 0,
              pool: str = "train") -> tuple[list[dict], Counter]:
    """Render one prompt per exercise.

    Args:
        rows (list[dict]): the selected exercises.
        tokenizer (object): the config's tokenizer (window budget and prompt length).
        config (dict): the config.
        step (int): the step given to sample_spec (0 for the pilot: one presentation per task).
        pool (str): "train" or "heldout".

    Returns:
        tuple[list[dict], Counter]: (the prompt rows, why exercises were skipped: a test file,
        or a checkout that no longer matches the task).
    """
    out, skipped = [], Counter()
    for row in rows:
        task = task_of(row)
        spec = prompts.sample_spec(task.task_id, step, pool, config)
        try:
            text = prompts.model_input(task, spec, tokenizer, config)
        except ValueError as e:  # render refuses test files (tests are never shown)
            skipped["a test file (never shown)" if "test file" in str(e) else f"not rendered: {e}"] += 1
            continue
        except RuntimeError:  # load_parts: the checkout moved
            skipped["the checkout no longer matches the task"] += 1
            continue
        out.append({"task_id": task.task_id, "spec": asdict(spec), "prompt": text,
                    "n_prompt_tokens": prompts.count_tokens(tokenizer, text)})
    return out, skipped


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    """Write a JSONL file through a temporary file and a rename (a killed run leaves the old file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, path)


def summary_lines(rows: list[dict], skipped: Counter) -> list[str]:
    """What was written: formats, prompt lengths, skipped exercises."""
    if not rows:
        return ["  no prompt"] + [f"  skipped {k} x {why}" for why, k in skipped.most_common()]
    formats = Counter(r["spec"]["format"] for r in rows)
    lengths = sorted(r["n_prompt_tokens"] for r in rows)
    lines = [f"  formats: {', '.join(f'{f} {k}' for f, k in sorted(formats.items()))}",
             f"  prompt tokens: median {statistics.median(lengths):g}, max {lengths[-1]}"]
    lines += [f"  skipped {k} x {why}" for why, k in skipped.most_common()]
    return lines


def main(argv: list[str] | None = None) -> None:
    """Render the prompts of the selected exercises and write them.

    Args:
        argv (list[str] | None): the arguments (default: sys.argv[1:]).

    Raises:
        SystemExit: if the exercises file does not exist.
    """
    config = prompts.load_config()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exercises", default=str(DATA / "exercises.jsonl"))
    p.add_argument("--out", default=str(prompts_path(config)), help="default data/prompts_<series>-<kind>.jsonl")
    p.add_argument("--limit", type=int, default=None, help="render at most this many tasks")
    p.add_argument("--step", type=int, default=0, help="the step given to sample_spec (default 0)")
    p.add_argument("--pool", default="train", choices=sorted(prompts.POOLS))
    args = p.parse_args(argv)
    source, out = Path(args.exercises), Path(args.out)
    if not source.exists():
        sys.exit(f"error: {source.as_posix()} not found (run exercises.py first, from this folder)")
    exercises = read_jsonl(source)
    selected = select(exercises, args.limit)
    rows, skipped = make_rows(selected, prompts.load_tokenizer(config), config, args.step, args.pool)
    if n_error := len({r["task_id"] for r in exercises if not usable(r)}):
        # Not a quality filter: with the original code failing, every answer would score 0.
        skipped["exercises with an error (the original code fails in the sandbox), whole file"] = n_error
    write_jsonl_atomic(out, rows)
    print(f"{len(rows)} prompts for {prompts.prompts_slug(config)} models (config: {config['model']['name']}, "
          f"{prompts.model_kind(config)}: {', '.join(prompts.kind_formats(config))}) -> {out.as_posix()}")
    for line in summary_lines(rows, skipped):
        print(line)


if __name__ == "__main__":
    main()
