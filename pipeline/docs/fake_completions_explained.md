# fake_completions.py explained

> **Development tool.** Writes completions with known answers (the target, `pass`, a wrong body)
> to test the scoring stage without a GPU.
> See the [README](../../README.md) for the whole pipeline.

## 1. Overview

Before spending GPU time, the scoring pipeline must be shown to work on answers whose outcome is
known. `fake_completions.py` writes, for every prompt, three completions in the layout the Kaggle
notebook produces:

| i | answer | expected reward | expected oracle |
|---|---|---|---|
| 0 | the target | 1 | agrees (or no opinion if nothing was recorded) |
| 1 | `pass` | 0 (B4 checked it fails) | disagrees |
| 2 | the task's first mutant, if it has one | 0 if killed, 1 if it survives | usually disagrees |

Each answer is **written like a model's** in the prompt's format: for `fim`, the hole's lines
themselves (the middle); for `chat`, a short sentence and a ```` ```python ```` fence around the
dedented lines. So the smoke run also exercises `extract_body` in both formats.

**Inputs:** a prompts file (`make_prompts.py`), the exercises, the checkouts (read only, for the
mutants).

**Output:** a completions file, `{"task_id", "i", "text"}` per line.

**What to expect from score_completions.py on it:**
- `p_hat` is 1/3 (the mutant is killed) or 2/3 (it survives) for every task with a mutant;
- every surviving mutant is a reward-1 completion, so it shows up in the false-positive rate if
  the oracle catches it.

## 2. Function by function

### `as_model_answer`

**Purpose:** `as_model_answer(body, task, fmt) -> str`: the raw completion a model would give.

**Logic:** for `fim`, `body` unchanged. For `chat`:
1. `shift_indent(lines, "")` moves the code to column 0 (lines inside multi-line strings are kept
   as they are).
2. A final line break is added if missing.
3. The result is wrapped as `Here is the missing code:\n```python\n...```\n`.

**Tests:** `test_as_model_answer`, `test_extract_body_reads_every_fake_answer_back` (for the target,
`pass` and up to 3 mutants of two tasks, in both formats, `extract_body` gives back exactly the
body).

### `fake_rows`

**Purpose:** the rows for a prompts file: target, `pass`, then `mutants.mutants(task, 1)[0]`, the
first mutant in round-robin order (deterministic). Prompts whose task is not in the exercises are
skipped.

**Tests:** `test_fake_rows`.

### `main`

```
python3 fake_completions.py --prompts P --exercises E --out OUT
```

It writes the file atomically and prints how many completions of how many tasks.

**Tests:** `test_main`.

## 3. Worked example (toy repo `minicalc`)

Prompts: `mean` in `fim`, `clamp` in `chat`.

- `mean`, i = 0: the target, as is:
  `    if not xs:\n        raise ValueError("empty list")\n    return sum(xs) / len(xs)\n`.
- `mean`, i = 1: `    pass\n`.
- `mean`, i = 2: its first mutant (an `arith_swap`): `... return sum(xs) * len(xs)`.
- `clamp`, i = 0:
  ```
  Here is the missing code:
  ```python
  if x < low:
      return low
  if x > high:
      return high
  return x
  ```
  ```
  `extract_body` finds the fence, re-indents to the hole's 4 spaces, and gets the target back.

Scored, `mean` gives rewards 1, 0, 0 (`p_hat` 1/3). `clamp`'s first mutant is a comparison flip,
which its one test kills: 1, 0, 0 as well.

## 4. Check your understanding

**Q1.** Why write the fake answers in the prompt's format instead of passing bodies directly?
**A1.** The pilot's real completions go through `extract_body`. Fake answers written as a model
would write them test that step too: a chat answer with a fence, a FIM middle with indentation.

**Q2.** Why does every task get `p_hat` 1/3 or 2/3, and what does that check?
**A2.** The target scores 1 and `pass` 0 by construction (B4), and the mutant scores 0 or 1. If a
task shows another value, something in the pipeline is wrong: the extraction, the sandbox, or the
task itself.

**Q3.** Why is a surviving mutant interesting for the false-positive rate?
**A3.** It is a wrong answer (one change in the hole) that gets reward 1. If the oracle disagrees
on it, that is exactly the false positive the pilot measures on real completions.

**Q4.** Why use the first mutant in round-robin order?
**A4.** It is deterministic (the order is fixed by sha256), so two runs give the same file. It is
also the first operator that applies to the hole, so different tasks get different kinds of
mutants.

**Q5.** Could a target get `agree None` from the oracle?
**A5.** Yes, when nothing usable was recorded for the task (unpicklable or unstable calls, a
generator). The reward is still 1. The completion is counted as rewarded but without a verdict,
and left out of the false-positive rate.
