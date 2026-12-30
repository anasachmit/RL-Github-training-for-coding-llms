# make_prompts.py explained (and kaggle/generate.ipynb)

> Status: **pilot step 3a complete**: the prompts file, the Kaggle sampling notebook, the worked
> example and the quiz. After the Kaggle trial: FIM prompts only for a base model, the prompts
> file named per tokenizer series and kind (shared by every model size), and the notebook's
> `MODEL_NAME`, stop-token and memory fixes. **2026-12-22:** a run on Kaggle named its output
> after the prompts file and loaded the 1.5B when the 3B was asked: it was an older copy of the
> notebook. The notebook now prints its version, the model it will load and the output path, and
> refuses to sample with an engine that is not the model asked for.

## 1. Overview

The learnability pilot measures, for each exercise, how often the **base** model already solves
it: `p_hat` = the share of its `n = 8` completions that get reward 1. A task with
`0 < p_hat < 1` is where RL can learn something. A task the model always solves, or never does,
gives a GRPO group with no signal.

Sampling needs a GPU (Kaggle), and scoring needs the repos (WSL). The pilot is split so that the
GPU side **depends on nothing in the repos**:

```
 WSL:    make_prompts.py        exercises --> data/prompts_<series>-<kind>.jsonl   (reads work/repos)
 Kaggle: kaggle/generate.ipynb  prompts + config.yaml (+ MODEL_NAME) --> completions_<model>.jsonl
 WSL:    score_completions.py   completions_<model> --> rollouts_<model>, pilot_summary_<model>
```

**Inputs:** `data/exercises.jsonl` (or a task file), `work/repos/<id>/` (read only), `config.yaml`,
the tokenizer of the config.

**Which exercises:** every exercise of the file **without an error**, i.e. whose original code
passes its covering tests in the sandbox (`quality.k_cov` is not `None`; in fast mode that is
exactly `quality.error is None`). Nothing is filtered on quality: exercises a probe fools and
low-`Q_raw` ones are rendered too, because the pilot compares the false-positive rate across
`Q_raw` quartiles and probe status. Exercises that failed in `exercises.py` are not in the file
at all (they are in `data/debug/exercises_errors.jsonl`).

**Output:** `data/prompts_<series>-<kind>.jsonl` (`data/prompts_Qwen2.5-Coder-base.jsonl` for the
current config), one line per exercise without an error:

```json
{"task_id": "toy__minicalc:minicalc/stats.py:mean@L3",
 "spec": {"format": "fim", "instruction_id": 5, "marker_id": 1, "window_tokens": 1500},
 "prompt": "<|fim_prefix|>def mean(xs):\n    \"\"\"Return ...\"\"\"\n<|fim_suffix|>def log_call(...<|fim_middle|>",
 "n_prompt_tokens": 61}
```

**One file for every size of a series.** The name comes from `prompts.prompts_slug()`: the
tokenizer's series and the model kind, not one model. A prompt depends on the tokenizer (its
window is counted in tokens), the family (FIM tokens) and the kind (FIM only for a base model),
not on the model's size. Qwen2.5-Coder 0.5B, 1.5B, 3B and 7B share one tokenizer, so the 1.5B and
the 3B base models sample from the same file. The notebook's `MODEL_NAME` chooses which one, and
names the completions after it. The two runs then answer exactly the same prompts.

**FIM only for a base model.** `sample_spec` draws formats from `prompt.formats[model.kind]`. On
the Kaggle trial, the chat prompts made the 1.5B base model continue a fake conversation or copy
the prompt back (44 of 72 chat completions ran to `max_tokens`), so a base model now gets FIM
prompts only. The variation within FIM is a comment line just above the hole, or none
(`prompts.FIM_COMMENTS`).

**Data flow:**

```
 data/exercises.jsonl --> without an error (quality.k_cov not None), once per task_id
                      --> sha256 order of the ids, --limit
                      --> for each: spec = sample_spec(task_id, step=0, pool="train")
                                    prompt = model_input(task, spec, tokenizer)
                                    n_prompt_tokens = count_tokens(prompt)
                      --> data/prompts_<model>.jsonl (written whole, atomically)
```

## 2. Function by function

### `prompts_path`

`prompts_path(config=None) -> data/prompts_<series>-<kind>.jsonl`, the default output (and
`score_completions.py`'s default input).

### `select`

**Purpose:** the exercises to render: those without an error (`oracle.usable`), once per task id,
in sha256 order of their ids, cut at `limit`. Probe status and `Q_raw` play no part.

**Why leave out the ones with an error:** if the original code fails its tests in the sandbox
(`k_cov` is `None`), every answer scores 0, the correct one included. Such a task would look
"never solved" for the wrong reason. This is not a quality filter, and `main` prints how many
are left out.

**Why sha256 order:** the order `exercises.py` uses. `--limit 50` is then a fair sample across
repos, not the first repos of the file.

**Tests:** `test_select_keeps_usable_exercises_once_in_sha256_order`.

### `make_rows`

**Purpose:** render one prompt per exercise. Returns `(rows, skipped)`.

**Logic:** for each exercise:
1. `task_of(row)`: the `Task` fields of the exercise line.
2. `sample_spec(task_id, step, pool)`: step 0 and the training pool. One presentation per task,
   the one training step 0 would use.
3. `model_input`: the FIM prompt (with the spec's comment line, if any), or for an instruct model
   the chat message wrapped in the family's chat template.
4. Count the prompt's tokens.

A test file (`render` refuses it) or a checkout that no longer matches the task is skipped and
counted.

**Why the step-0 spec:** the pilot asks "how hard is this task as training will show it?". For a
base model every prompt is FIM; the comment line varies (none for about a fifth of the tasks).

**Tests:** `test_make_rows_renders_with_the_step_0_spec` (all FIM for the base config),
`test_make_rows_skips_test_files_and_moved_checkouts`.

### `write_jsonl_atomic`, `summary_lines`, `main`

- `write_jsonl_atomic`: writes the whole file through a temporary file and a rename. The file is
  cheap to rebuild (seconds), so it is not resumable: each run replaces it.
- `main`: `--exercises`, `--out`, `--limit`, `--step` (0), `--pool` (`train`). It prints the
  count, the formats, the median and maximum prompt length, and the skipped exercises: those with
  an error (counted over the whole file), test files, and moved checkouts.

**A trial on Kaggle first:** `--limit 20 --out data/prompts_Qwen2.5-Coder-base-first20.jsonl` renders
the first 20 exercises in sha256 order into a separately named file. The notebook names its
output after the model it runs (`completions_Qwen2.5-Coder-1.5B.jsonl`), not after the prompts
file: rename a trial's output (e.g. `completions_Qwen2.5-Coder-1.5B-first20.jsonl`) before the full
run writes the same name, and score it under that name.

**Tests:** `test_prompts_path_names_the_tokenizer_series_and_kind`,
`test_write_jsonl_atomic_replaces_the_whole_file`, `test_summary_lines`,
`test_main_writes_the_prompts_file` (a probe-fooled, low-`Q_raw` exercise is rendered, the one with
an error is left out and counted; `--limit 1`), `test_main_needs_the_exercises`.

### `kaggle/generate.ipynb`

**Purpose:** sample `n` completions per prompt with vLLM on a Kaggle GPU. It is self-contained:
it installs vLLM, finds its two input files anywhere under `/kaggle/input` (Kaggle mounts a
dataset at e.g. `/kaggle/input/datasets/<user>/<slug>/`), reads everything model-specific from
`config.yaml`, and writes `/kaggle/working/completions_<model>.jsonl`, one line per completion.
`<model>` is the model actually run: `MODEL_NAME` in the settings cell (default: `model.name` of
`config.yaml`), turned into a name by `prompts.model_slug`'s rule.

```json
{"task_id": "...", "i": 3, "text": "    if not xs:\n        raise ...", "finish_reason": "stop"}
```

**Cells:**

1. How to upload, run and download (markdown).
2. `pip install vllm pyyaml`.
3. Settings: `NOTEBOOK_VERSION`, `MODEL_NAME`, `PROMPTS_NAME`, `GPUS`. Print the version first.
   Find `config.yaml` and `prompts_*.jsonl` with a recursive glob under `/kaggle/input`; stop with
   a message unless there is exactly one of each (`PROMPTS_NAME` chooses among several prompts
   files). Read `generation` and the stop strings. `model_name = MODEL_NAME or model.name`;
   `out_path = completions_<model_slug(model_name)>.jsonl`. Print `model to load: ...` (and
   where it comes from: MODEL_NAME or config.yaml) and `output: ...`; warn if an engine of another
   model is already in memory.
4. Refuse to run if an engine is already loaded (`llm` exists). Then `LLM(model_name, dtype="half",
   max_model_len, seed, tensor_parallel_size=GPUS, enable_prefix_caching=True)`, `LOADED_MODEL =
   model_name`, a check that the engine's own `model_config.model` (when the vLLM version reports
   it) is that model, and the `SamplingParams`. **Run it once per session**: a second engine does
   not free the first and runs out of GPU memory. To change models, restart the kernel; if the
   GPU is still full after a restart, `!pkill -9 -f EngineCore`.
5. Refuse to sample if `LOADED_MODEL` is not `model_name` (MODEL_NAME changed after the engine was
   loaded); name the output after `LOADED_MODEL`, the model actually sampled; sample, 64 prompts
   per call, appending each chunk's lines to the output.
6. Count the completions, the finish reasons and the lengths, for `LOADED_MODEL`.

**The stale copy (2026-12-22).** A Kaggle notebook is a copy: editing `kaggle/generate.ipynb` in
the repository does not change a notebook imported earlier. The version committed before
2026-12-21 named its output `completions_<what follows "prompts_" in the prompts file>.jsonl`
(`completions_Qwen2.5-Coder-base.jsonl`) and always loaded `config.yaml`'s `model.name`: a
`MODEL_NAME` added to it was never read. Both symptoms of the run come from that copy. The first
line the settings cell prints, `generate.ipynb version 2026-12-22`, now shows at once which copy
runs: an old copy prints no version. Re-import the notebook rather than edit an old one.

**Choices:**

| choice | why |
|---|---|
| `dtype="half"` | the T4 has no bfloat16 |
| GPU T4, not P100 | vLLM needs compute capability 7.0+ |
| prefix caching | the 8 completions of a prompt share its prefill |
| stop strings that are special tokens go to `stop_token_ids`, only the others to `stop` | recent vLLM accepts at most 4 stop strings (the trial failed with the 8 of config.yaml, all special tokens); a token id stops at the token itself |
| `skip_special_tokens=False` | special tokens stay in the text, and `extract_body` cuts at them too |
| prompts longer than `max_model_len - max_tokens` skipped and counted | vLLM would fail the whole call |
| append per chunk, skip done tasks | a session that stops keeps what it sampled; re-running the cells resumes |
| `finish_reason` kept | `length` means the answer was cut at `max_tokens` |

**Tested without a GPU:** `test_make_prompts.py` checks that the notebook is valid JSON, ASCII,
that every code cell compiles (shell lines removed), and that every `generation[...]` key it reads
exists in `config.yaml`. It also RUNS the settings cell on a fake `/kaggle/input` (glob patched):
with `MODEL_NAME = "Qwen/Qwen2.5-Coder-3B"` the model is the 3B and the output
`completions_Qwen2.5-Coder-3B.jsonl`; without it, config.yaml's model. And it runs the guards of
the model and sampling cells (they come before any vLLM call): a second engine, and an engine of
another model, stop the notebook with a message.

**Tests:** `test_the_notebook_is_valid_and_its_code_compiles`, `test_the_notebook_reads_settings_that_config_yaml_has`,
`test_the_notebook_names_its_output_after_the_model_it_runs`, `test_the_notebook_passes_special_tokens_as_token_ids`,
`test_the_settings_cell_uses_model_name_and_names_the_output_after_it`,
`test_the_notebook_refuses_a_second_engine_or_the_wrong_one`.

## 3. Worked example (toy repo `minicalc`)

`data/exercises.jsonl` holds `mean` and `clamp`, both usable.

```
python3 make_prompts.py --out data/p.jsonl
```

1. **Select:** both, in sha256 order.
2. **Specs:** `sample_spec(task_id, 0, "train")` gives each task the format `fim` (base model) and
   a comment among 0-4 (0 = none).
3. **Render:** the prompt is `<|fim_prefix|>`, the file before the hole, the comment line (for
   comment 2: `    # Fill in the missing code.`), `<|fim_suffix|>`, the file after it, then
   `<|fim_middle|>`. With an instruct model (`kind: instruct`), a `chat` spec would give
   ```
   <|im_start|>system
   You are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>
   <|im_start|>user
   Fill in the missing code.

   File `minicalc/stats.py`:
   ```python
   def mean(xs):
       """Return the arithmetic mean of a non-empty list."""
       # TODO: implement
   def log_call(name, level="info"):
   ...
   ```

   Write only the missing lines.<|im_end|>
   <|im_start|>assistant
   ```
4. **Output:** `2 prompts for Qwen2.5-Coder-base models (config: Qwen/Qwen2.5-Coder-1.5B, base: fim)
   -> data/p.jsonl`, then the formats and the prompt lengths.

On the 20-task smoke run, see the pilot report for the counts.

## 4. Check your understanding

**Q1.** Why does the notebook not render the prompts itself?
**A1.** Rendering reads the task files in `work/repos` and needs the project's code (windows,
imports, markers, chat template). The GPU machine has neither. With the prompts rendered in WSL,
the notebook only sends strings to vLLM, and the same strings are what training would show.

**Q2.** Why are unusable exercises not rendered?
**A2.** Their original code fails in the sandbox, so every answer, the correct one included,
scores 0. They would look "never solved" and lower the measured `p_hat` for a reason that has
nothing to do with the model.

**Q3.** Why does each prompt store its `spec`?
**A3.** `score_completions.py` needs it to read the answers back: `extract_body` looks for a
fence only in chat replies, drops a repeated marker line (chat) or comment line (fim), and uses the
hole's context. The spec says which format, marker or comment the model saw. The summary also
reports results per format.

**Q4.** config.yaml lists 8 stop strings and vLLM refuses more than 4. How does the notebook stop
on all 8?
**A4.** They are all special tokens of the family (`<|endoftext|>`, `<|fim_pad|>`, `<|file_sep|>`,
...), so each is a single token id: the notebook passes them as `stop_token_ids`, which has no such
limit, and only strings that are not tokens go to `stop` (none here). It keeps special tokens in
the text (`skip_special_tokens=False`), and `extract_body` cuts at them as well.

**Q5.** A prompt has 7 600 tokens. What happens to it on Kaggle with the current config?
**A5.** `max_model_len - max_tokens = 8192 - 768 = 7424`, so it is skipped and counted as too
long, instead of making vLLM fail the whole chunk. It gets no completions, and
`score_completions.py` simply has no rollout for it.
