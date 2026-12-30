# prompts.py explained

> Status: **P1 complete** (one step): config.yaml, the prompt specs, rendering, reading answers
> back, the worked example and the quiz. Pilot step 3 added `model_slug`, `model_input` and the
> `chat_template` and `generation` sections of config.yaml (for `make_prompts.py` and the Kaggle
> notebook). After the Kaggle trial: `model.kind` (a base model gets FIM prompts only), FIM
> comments as the FIM variation, `prompts_slug`, and `cut_at_dedent` in `extract_body`. After the
> 1.5B pilot: `answer_lines` (extract_body's steps before its last check, shared) and
> `no_code_cause` (why an answer has no usable code), with `looks_like_python`.

## 1. Overview

Q1-Q4 made the exercises and their reward; `prompts.py` is the layer between an exercise and the
model. It does two things:

1. **Show a task:** `render(task, spec, tokenizer)` builds the prompt, the file around the hole
   and a way to say "fill this in". The hidden tests are never shown.
2. **Read the answer back:** `extract_body(raw, task, spec)` turns whatever the model wrote (a
   fenced code block, prose around code, the whole function, the rest of the file...) into the
   hole's lines at the hole's indentation, ready for `reward.score`.

**Against overfitting to the prompt text:** a model trained with ONE wording learns the wording
along with the task. So the presentation is drawn per prompt from a small set:

| field | choices |
|---|---|
| `format` | `fim`: the family's fill-in-the-middle tokens; `chat`: an instruction, the file with a marker in the hole, and "Write only the missing lines." Which ones depends on `model.kind` (below) |
| `instruction_id` | chat: 12 hand-written instructions, **0-7 for training, 8-11 held out**; fim: one of 7 `FIM_COMMENTS`, a comment line just above the hole, **0-4 for training (0 = no comment), 5-6 held out** |
| `marker_id` | chat: `# TODO: implement`, `<MISSING CODE>` for training; `...` **held out**; fim: unused (0) |
| `window_tokens` | how much of the file is shown (config.yaml, default 1500) |

**Formats by model kind.** `config.yaml` says what the model is: `model.kind: base` or
`instruct`. A **base** model gets **FIM prompts only**. On the Kaggle trial (Qwen2.5-Coder-1.5B
base, 20 prompts, 8 completions each), the chat prompts gave junk: the model continued a fake
conversation or copied the prompt back, 44 of 72 completions ran to `max_tokens`, and none was
useful. Chat prompts are for **instruct** models, which follow a conversation. A base config that
asks for chat is refused. The FIM variation is a short comment line just above the hole (or
none): a base model reads it as part of the file, so it varies the prompt without asking the
model to follow an instruction.

The held-out instructions, comments and marker are never drawn for training. Evaluating with them
measures how much the model relies on the training wording: if accuracy drops with an unseen
instruction, the model learnt the prompt, not the task.

**Everything model-specific is in `config.yaml`:** the model, its family, its tokenizer, its FIM
tokens and stop strings, the formats to use and the token budget. Changing model = editing that
file.

**Inputs:** a `Task`, its file in `work/repos/<id>/` (read only), `config.yaml`, a tokenizer.

**Outputs:** strings: a prompt, or a body. Nothing is written.

**Data flow:**

```
 training step:  spec = sample_spec(task_id, step)              (sha256: the same spec for the whole GRPO group)
                 prompt = render(task, spec, tokenizer)
                    load_parts --> prefix, suffix --> window (alternating lines, within window_tokens)
                    + the file's imports above the window, "# (lines omitted)" where lines are skipped
                    fim:  <|fim_prefix|> before [# comment] <|fim_suffix|> after <|fim_middle|>
                    chat: instruction + file with the marker in the hole + "Write only the missing lines."
                 G completions --> extract_body(raw, task, spec) for each
                    stop strings --> fence (chat) --> whole function? --> repeated prefix
                    --> dedent (the answer went on past the hole) --> repeated suffix --> prose
                    --> hole indentation --> body
                 --> reward.score(task, body)
```

## 2. Function by function

### `config.yaml`

```yaml
model:   {name: Qwen/Qwen2.5-Coder-1.5B, kind: base, family: qwen, tokenizer: Qwen/Qwen2.5-Coder-0.5B}
prompt:  {formats: {base: [fim], instruct: [chat]}, window_tokens: 1500}
fim_tokens:   {qwen: {prefix: "<|fim_prefix|>", suffix: "<|fim_suffix|>", middle: "<|fim_middle|>"}}
stop_strings: {qwen: ["<|endoftext|>", "<|fim_pad|>", "<|file_sep|>", ...]}
chat_template: {qwen: "<|im_start|>system\n...<|im_end|>\n<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"}
generation:   {n: 8, temperature: 1.0, top_p: 1.0, max_tokens: 768, seed: 0, max_model_len: 8192}
```

`fim_tokens`, `stop_strings` and `chat_template` are **adapter tables**: one entry per model
family, chosen by `model.family`. Supporting another family (DeepSeek-Coder, StarCoder2, ...) means adding its entries.
The tokenizer is the smallest repo of the family: all Qwen2.5-Coder sizes share one tokenizer.
The file lives next to the code (it is versioned), not in `data/`.

`generation` is the sampling of the learnability pilot (`kaggle/generate.ipynb` reads it):
`n = 8` completions per prompt (one GRPO group), temperature 1.0. `max_tokens = 768` because the
longest target of the 544 pilot tasks is 488 tokens (p99 402) and a chat reply adds a fence and
maybe a sentence. `max_model_len` is vLLM's context: the longest prompt plus `max_tokens` must fit.

### Module constants

`INSTRUCTIONS` (12), `MARKERS` (3), `POOLS` (`"train"`: instructions 0-7, markers 0-1; `"heldout"`:
8-11, marker 2), `CHAT_CLOSING`, `OMITTED = "# (lines omitted)\n"`, `ECHO_LINES = 8`,
`FUNCTION_STRATEGIES`.

**Why the omission line is not `...`:** `...` is a marker. The model must be able to tell "lines
skipped here" from "the hole is here".

### `PromptSpec`

A frozen dataclass `(format, instruction_id, marker_id, window_tokens)`. For `fim`, the
instruction and marker are not used, but they are still set, so the spec is the same whatever the
format.

### `load_config`, `family_entry`

**Purpose:** `load_config(path=None)` parses `config.yaml` once per process (cached by path).
`family_entry(config, table)` returns the configured family's entry of `fim_tokens` or
`stop_strings`; a missing entry raises `KeyError` saying what to add.

**Tests:** `test_config_holds_the_model_specific_settings`, `test_an_unknown_family_says_what_to_add`.

### `load_tokenizer`, `count_tokens`

**Purpose:** `load_tokenizer()` loads the tokenizer named in the config from the Hugging Face hub
(downloaded once into the hub's cache). `count_tokens(tokenizer, text)` counts tokens without
special tokens.

**Why duck typing:** the trainer will likely use a `transformers` tokenizer (whose `encode`
returns a list); the tests use the lighter `tokenizers` library (whose `encode` returns an object
with `.ids`). `count_tokens` accepts both. `tokenizers` 1.0 encodes with a "compiled" tokenizer,
older versions directly; `load_tokenizer` handles both.

**Tests:** `test_count_tokens_accepts_both_tokenizer_apis`, `test_the_real_tokenizer_counts` (a
FIM token counts as 1: it is a special token of the family).

### `sample_spec`

**Purpose:** the presentation of a task at a step.

**Signature:** `sample_spec(task_id, step, pool="train", config=None) -> PromptSpec`

**Logic:** `sha256(task_id, step, pool)`; three 8-byte slices of the digest choose the format (from
`kind_formats(config)`: `prompt.formats[model.kind]`), then for chat the instruction and the
marker (from `POOLS[pool]`), for fim the comment (from `FIM_POOLS[pool]`, marker 0);
`window_tokens` from the config.

**Why sha256 and not `random`:** the same `(task_id, step)` gives the same spec on every machine
and every rerun, with no random state to carry around. A training run can be replayed exactly.

**Why one spec per (task, step):** in GRPO the G completions of a prompt are compared with each
other. If they saw different prompts, their reward differences would mix answer quality with
prompt difficulty. The trainer calls `sample_spec` once per prompt and renders it once.

**Tests:** `test_sample_spec_is_fixed_per_task_and_step`, `test_a_base_model_gets_fim_prompts_only`
(400 draws per pool: only `fim`; training uses all of comments 0-4, held out only 5-6),
`test_chat_pools_never_mix_for_an_instruct_model` (training uses all of 0-7 and markers 0-1, never
8-11 or marker 2; held out uses only those), `test_sample_spec_follows_the_config_and_rejects_unknown_pools`,
`test_bad_kind_configs_are_refused` (chat for a base model, an unknown kind, a kind without formats).

### `model_kind`, `kind_formats`, `fim_comment`

- `model_kind(config)`: `model.kind`, `"base"` or `"instruct"` (anything else: `ValueError`).
- `kind_formats(config)`: `prompt.formats[kind]`; `ValueError` if empty, or if a base model is
  given `chat`.
- `fim_comment(spec)`: the text of a FIM spec's comment, or `None` (comment 0, a chat spec, or an
  id outside `FIM_COMMENTS`, as in FIM specs written before the comments existed, whose id meant
  nothing).

### `import_ranges`, `window`, `file_context`

**Purpose:** choose the part of the file shown around the hole.

**`window(above, below, tokenizer, budget) -> (i, j)`:** lines are taken whole, nearest to the hole
first, alternating one above, one below. A side stops at its first line that does not fit, and the
other side goes on with the remaining budget. The prompt shows `above[i:]` and `below[:j]`.

**`file_context(prefix, target, suffix, tokenizer, budget) -> (before, after)`:** if the window does
not reach the top of the file, the file's top-level imports above it are added (not counted in
the budget), then an `OMITTED` line if lines are skipped between them and the window. If the window
stops before the end of the file, `after` ends with an `OMITTED` line.

**Why whole lines:** a line cut in the middle is a broken piece of code; the budget is a target,
not an exact count (each line's tokens are counted alone, which differs by a token or two from
counting the joined text).

**Why alternate:** the lines next to the hole matter most (the signature and docstring above, the
code using the result below), on both sides.

**Why the imports:** they say which names exist (`np`, `Path`, the repo's own modules). A model that
does not see `from .models import CheckResult` has to guess, and a guess there is a wasted
attempt, not a lesson about coding.

**Tests:** `test_window_takes_the_nearest_lines_within_the_budget` (a 1-word-per-token stand-in
tokenizer, so the budget arithmetic is exact), `test_window_shows_the_whole_file_when_it_fits`,
`test_imports_just_above_the_window_need_no_omission_mark`.

### `render`

**Purpose:** the prompt.

**Signature:** `render(task, spec, tokenizer, config=None) -> str`

**Logic:** refuse a test file (tests judge the answer and are never shown; B2 never makes holes in
test files, so this is a guard); `extract.load_parts`; `file_context`; then:

- `fim`: `<prefix token>` + before + [comment line] + `<suffix token>` + after + `<middle token>`.
  The comment line is `task.indent + "# " + FIM_COMMENTS[id]`, the last line before the hole
  (none for comment 0). The model writes the middle.
- `chat`: `INSTRUCTIONS[id]`, a blank line, ``File `path`:``, the file in a ```` ```python ```` block
  with `indent + MARKERS[id]` where the hole is, then `Write only the missing lines.` It is the
  **user message**: the trainer wraps it in the model's chat template, which belongs to the model
  and so to the tokenizer, not to this file.

**Tests:** `test_render_fim`, `test_render_fim_with_a_comment_above_the_hole`, `test_render_chat`
(exact prompts with the real tokenizer),
`test_render_never_shows_a_test_file`, `test_render_rejects_an_unknown_format`.

### `model_slug`, `prompts_slug`, `model_input`

**Purpose:** `model_slug(config=None)` names a MODEL in file names: the part of `model.name`
after the last `/`, with anything unusual replaced by `-` (`Qwen/Qwen2.5-Coder-1.5B` ->
`Qwen2.5-Coder-1.5B`). Completions, rollouts and summaries are per model.

`prompts_slug(config=None)` names a PROMPTS file: the tokenizer's series (its repo name without
the size suffix: `Qwen2.5-Coder-0.5B` -> `Qwen2.5-Coder`) and the model kind:
`Qwen2.5-Coder-base`, hence `data/prompts_Qwen2.5-Coder-base.jsonl`. A prompt depends on the
tokenizer (the window is counted in its tokens), the family (FIM tokens, chat template) and the
kind (the formats), not on the model's size. Every Qwen2.5-Coder size shares one tokenizer, so the
1.5B and the 3B base models sample from the same prompts file, and their results can be compared
prompt by prompt.

`model_input(task, spec, tokenizer, config=None) -> str` is the **exact text** the model receives.
For `fim` it is `render`'s prompt. For `chat` it is the family's `chat_template` with
`{message}` replaced by `render`'s message.

**Why a template in config.yaml:** the pilot samples on Kaggle with vLLM, from a file of prompts.
If the sampler applied the chat template, the GPU side would depend on the tokenizer's template
and on code that must match this one. With the template applied here, the notebook only sends
strings. The template is the model family's, so it goes in the adapter table.

**Why `str.replace` and not `str.format`:** the message is code, full of `{` and `}`.

**Tests:** `test_model_slug`, `test_prompts_slug_is_shared_by_every_size_of_a_series`,
`test_model_input_wraps_only_chat_prompts` (the message is inside the template unchanged, braces
included; a family without a template raises `KeyError`), `test_config_has_the_generation_settings`.

### `HoleContext`, `hole_context`

**Purpose:** what reading an answer needs to know about the hole, read once per task (cached: a
GRPO group reads G answers of the same task).

| field | use |
|---|---|
| `before` | the last 8 non-blank lines before the hole (stripped): to detect a repeated prefix |
| `after` | the first 2 non-blank lines after it: to detect a repeated suffix |
| `function`, `skip_docstring` | to recognise a whole-function answer, and whether its docstring belongs to the hole |
| `line_ending` | the target's own line ending; `""` when the hole ends a file without a final line break |

### `cut_at_stop`, `fenced_block`

`cut_at_stop` keeps the raw answer up to its first stop string (`<|endoftext|>`, ...).
`fenced_block` returns the content of the first markdown code block, or `None`.

**Why fences count only at the start of a line, and only when the answer is not already code:**
code often contains ```` ``` ```` itself: two real tasks parse markdown replies
(`if "```" in raw:`). A plain-code answer (FIM) is never searched for fences: a fence line is not
valid Python, so an answer that parses has none. When several later fence lines could close the
block, the first one whose content is code wins.

### `line_kinds`, `shift_indent`

**Purpose:** move code to another indentation without breaking it.

`line_kinds(lines)` classifies each line with `tokenize`: `code` (starts a statement), `comment`,
`blank`, `cont` (inside brackets or after a backslash), `string` (inside a multi-line string).
`shift_indent(lines, new_indent)` computes the common indentation of the `code` lines and replaces
it by `new_indent`. It keeps blank lines and `string` lines exactly, and keeps a comment or
continuation line that is less indented than the code as it is.

**Why not `textwrap.dedent`:** two real problems. (1) A line inside a triple-quoted string is
content: shifting it changes the string. A banner like `"""` / `==========` / `"""` at column 0 would
gain four spaces. (2) `dedent` treats a `\r` as text: one blank CRLF line makes the common
indentation empty, and nothing is dedented.

**Tests:** `test_line_kinds`, `test_shift_indent_keeps_strings_and_blank_lines`.

### `is_body`, `trim_prose`

`is_body(lines)` checks that lines parse as a function body: they are wrapped in `async def`, so
`return`, `yield` and `await` are all allowed. Every valid hole body passes.
`trim_prose(lines)` drops lines at both ends (at most 20, least trimming first) until what is
left is a body: it removes "Here is the code:" before, "This raises on an empty list." after.

### `whole_function_body`

**Purpose:** when the answer is the whole function, or the whole file, keep only the function's
body.

**Logic:** find the line `def <name>(` (or `async def`); from there, drop trailing lines until the
text parses and starts with that function; take its body, without the docstring if the hole starts
after the docstring (`function_body`) and with it otherwise (`function_body_no_doc`).

**Why parse:** the answer's docstring can differ from the file's (or be missing); line-by-line
comparison would not find where the body starts, but the AST does.

### `statement_starts`, `cut_at_dedent`

**Purpose:** cut an answer where the hole ends, when the model went on writing.

**The problem (Kaggle trial):** a base model in FIM often writes the hole, then keeps going: the
next method (`@staticmethod`, `def ...`), a module-level comment, a new class. It invents this
continuation, so it never repeats the real lines after the hole, and `cut_suffix_echo` does not
fire. Completions stopped by `max_tokens` (20 of 88 FIM completions) end in the middle of that
continuation, often inside a docstring. The whole text then does not parse (empty body), or
`trim_prose` keeps the invented continuation instead of the answer.

**The rule:** a hole is made of whole statements of one body, so no statement of it starts at a
smaller indentation than its first line. The first statement less indented than the answer's
first statement is where the answer left the hole. `cut_at_dedent` cuts there, and also drops the
blank lines and less-indented comments just above the cut (a `# ---- helpers ----` belongs to
what follows).

**`statement_starts(lines)`:** the rows where a statement starts, from `tokenize`. Comment-only and
continuation lines are not starts (a continuation may legally be less indented). Unlike
`line_kinds`, it keeps the starts found before a tokenize error, so a text cut inside a string
still gives them. A line dedented to a level never opened stops the tokenizer with an
`IndentationError`: that line is a start too, and it is usually the cut point.

**Effect on the trial's 88 FIM completions:**
- 8 empty bodies became usable (6 cut at `max_tokens`, 2 stopped normally) and 12 bodies changed.
- The rewards did not change: the 7 rewarded completions all stopped normally, and none of the 20
  cut ones is right. Their hole is now cut correctly, but the code the model wrote for it is
  wrong.
- Three FIM completions still give no usable code, rightly: two run on for about 70 lines at the
  hole's indentation and are cut in mid-statement (there is no end of the hole to find), and one
  has a syntax error of its own.

**Tests:** `test_statement_starts_survive_a_cut_text`, `test_cut_at_dedent` (the next function cut
in its docstring; a module comment and a decorator; a continuation line that is not a dedent),
`test_a_chat_answer_at_column_zero_is_not_cut`, `test_fim_answers_that_go_on_past_the_hole`.

### `drop_prefix_echo`, `cut_suffix_echo`, `strip_blank_edges`

**`drop_prefix_echo`:** if the answer repeats the last lines before the hole (the signature, the
docstring), drop them and everything above. The longest repeated run wins. A run of one line counts
only at the very start of the answer: one line in the middle could be the answer's own code (a
`try:`).

**`cut_suffix_echo`:** if the answer goes on into the lines after the hole (typical in FIM: the
model continues with the next function), cut there. Two lines must match, or one if the file has
only one left and it is not short.

**`strip_blank_edges`:** drop blank lines at both ends. A hole never starts or ends with a blank
line.

### `answer_lines` and `extract_body`

**Signatures:** `answer_lines(raw, task, spec, config=None) -> list[str]` (steps 1-6 below: the
lines left, not checked, not re-indented) and `extract_body(raw, task, spec, config=None) -> str`
(`answer_lines`, then steps 7-8). `no_code_cause` calls `answer_lines` too, so the two can never
disagree about what is left of an answer.

**Steps:**

1. cut at the first stop string;
2. for a **chat** answer that is not already code, keep the first fenced block (if any). A FIM
   middle is code: a ```` ``` ```` in it belongs to a ramble (a docstring of an invented
   function), and taking it would replace the answer;
3. for a `function_body(_no_doc)` hole, if the answer is the whole function, keep its body;
4. drop a repeated prefix, cut at the first dedent (`cut_at_dedent`), cut at a repeated suffix,
   drop blank edges;
5. drop a first line that repeats what the prompt showed above the hole: the marker (chat) or the
   FIM comment (fim);
6. if the result is not code, trim prose at both ends;
7. still not code: return `""` (an answer that does not parse can only score 0);
8. `shift_indent` to `task.indent`; end with the target's line ending (none at the end of a file
   without a final line break).

**Tests:** `test_the_target_comes_back_exactly_in_every_format` (5 toy tasks, including tabs with
CRLF, a multi-line string at column 0, and ```` ``` ```` in code at the end of a file without a
final line break; each through 10 answer shapes: FIM plain, with a stop token, without a final
line break, with a leading blank line; chat fenced, fenced at the original indentation, never
closed, prose around the fence, prose without a fence, marker kept),
`test_whole_function_answers`, `test_repeated_context_is_removed`,
`test_fim_answers_that_go_on_past_the_hole`, `test_a_repeated_fim_comment_is_dropped`,
`test_unusable_answers_give_an_empty_body` (7 cases), `test_a_different_correct_answer_is_kept`,
and `test_real_prompts` (marker `realtasks`: all 544 real tasks rendered in both formats, and
each target read back exactly as a FIM answer and as a fenced chat answer).

### `looks_like_python` and `no_code_cause`

**Purpose:** `no_code_cause(raw, task, spec, config=None) -> (cause, detail)` says why
`extract_body` gives `""` for an answer, for the pilot summary (`score_completions.py`). The causes
(`NO_CODE_CAUSES`), checked in this order:

| cause | when | detail |
|---|---|---|
| `empty` | nothing but white space before the first stop string | |
| `only an echo of the prompt` | the cuts (repeated code around the hole, the comment or marker the prompt showed) leave nothing | |
| `only comments` | every line left is a comment | |
| `unfinished (open bracket, string or block at the end)` | a bracket never closed, a triple-quoted string never ended, or a block header with no body on the last line | the parser's message and line |
| `not Python (prose or another language)` | more than half of the lines left that are not comments fail `looks_like_python` | the first such line |
| `syntax error` | any other parse error | the parser's message and line (counted in the answer's lines) |

It returns `("usable", "")` for an answer `extract_body` does turn into a body.

**`looks_like_python(line)`:** whether one line could be part of Python code, even wrong code. A
line of a longer statement does not parse alone, so it is also tried in the wrappers of
`LINE_WRAPS`: inside `()`, `[]`, `{}` or a call (`"a": 1,` of a dict), with a closing bracket
(`foo(`), as a block header with a body, also with the `:` a model forgot (`if x is None`), and
after an `if` or a `try` (`else:`, `except E:`). A line that still fails is code with a mistake if
Python can tokenize it, every operator is a Python operator (not `` ` ``, `$` or `?`), and it does
not start with two plain names (Python only starts a statement with two names when the first is a
keyword: `return x if ok else raise E` is code, `Here is the code` and Chinese prose are not).

**Why "unfinished" before "not Python":** a cut-off docstring is prose inside an open string: by
its lines alone it would look like prose, but the answer simply never closed it.

**On the 1.5B pilot** (206 completions that stopped by themselves and have no usable code): only
comments 113, syntax error 54, unfinished 17, empty 11, only an echo of the prompt 8, not Python 3.
More than half are a comment where the code should be (`# Implement the missing lines.`,
`# TODO: implement`, a comment on the next step): the FIM comment above the hole invites more
comments. The syntax errors are mostly one-line answers (`if bundle_root is None` without its
`:`, `raise` inside an expression) and literal `<|cursor|>` text the model writes.

**Tests:** `test_looks_like_python` (dict lines, open calls, `else:`, a forgotten `:`, a keyword
with a mistake, prose, PowerShell, Chinese prose), `test_no_code_cause` (every cause, the line
numbering of the parser's message, and the agreement with `extract_body`).

## 3. Worked example (toy repo `minicalc`)

**Specs** of the task `mean` (`sample_spec(task_id, step)`):

```
train   0 PromptSpec(format='chat', instruction_id=2, marker_id=1, window_tokens=1500)
train   1 PromptSpec(format='fim', instruction_id=3, marker_id=1, window_tokens=1500)
train   2 PromptSpec(format='fim', instruction_id=2, marker_id=0, window_tokens=1500)
train   3 PromptSpec(format='chat', instruction_id=2, marker_id=0, window_tokens=1500)
heldout 0 PromptSpec(format='fim', instruction_id=10, marker_id=2, window_tokens=1500)
```

The presentation changes from step to step; the held-out draw uses instruction 10 and marker
`...`, which training never sees.

**FIM prompt** (the whole file fits in 1500 tokens: 58 tokens in total, no omission):

```
<|fim_prefix|>def mean(xs):
    """Return the arithmetic mean of a non-empty list."""
<|fim_suffix|>def log_call(name, level="info"):
    """Log a call and return the message."""
    msg = f"[{level}] called {name}"
    print(msg)
    return msg
<|fim_middle|>
```

**Chat prompt** (instruction 2, marker 0):

````
Complete the code where it is marked as missing.

File `minicalc/stats.py`:
```python
def mean(xs):
    """Return the arithmetic mean of a non-empty list."""
    # TODO: implement
def log_call(name, level="info"):
    """Log a call and return the message."""
    msg = f"[{level}] called {name}"
    print(msg)
    return msg
```

Write only the missing lines.
````

**Reading answers back:**

| raw answer | body |
|---|---|
| `Sure! Here is the body:` / a fenced block with the code at column 0 / `This raises on an empty list.` | the block's 3 lines, moved to 4 spaces |
| (FIM) the 3 lines, then the next function's `def log_call(...)` and docstring, then `<|endoftext|>` | the 3 lines: cut at the stop token, then at the repeated suffix |
| `I cannot see the tests, sorry.` | `""` |

The first answer differs from the target (`'empty'` instead of `"empty list"`) and is kept as
written: judging it is the reward's job (it passes, because no test reads the message).

## 4. Check your understanding

**Q1.** Why are instructions 8-11 and the marker `...` never used in training?
**A1.** They are a test of the wording. A model evaluated with wording it was trained on can look
good because it learnt the wording; with held-out wording, a drop in accuracy shows dependence on
the prompt instead of skill on the task.

**Q2.** Why must all G completions of a GRPO group share one spec, and how does the code make sure
they can?
**A2.** GRPO compares the completions of a group with each other; different prompts would make the
comparison measure prompt difficulty too. `sample_spec` depends only on `(task_id, step, pool)`
through sha256: the trainer calls it once per prompt, and any recomputation gives the same spec.

**Q3.** Why does `extract_body` not use `textwrap.dedent`?
**A3.** `dedent` would shift the lines inside a multi-line string (changing the string), and it
treats `\r` as text, so a blank CRLF line stops all dedenting. `shift_indent` uses `tokenize` to
know which lines are inside strings, and ignores blank lines.

**Q4.** A FIM completion writes the hole, then an invented `def helper():` at column 0 whose
docstring contains a ```` ```python ```` example and is cut by `max_tokens`. What does
`extract_body` return, and why not the fenced example?
**A4.** The hole's lines. Fences are only looked for in chat answers: a FIM middle is code, so a
fence in it belongs to the ramble. `cut_at_dedent` then cuts at `def helper():`, the first
statement less indented than the answer's first line, which is where the hole ended. The
docstring cut in the middle no longer matters.

**Q5.** The model answers a function-body hole with the whole function, with a docstring different
from the file's. What comes out?
**A5.** `whole_function_body` finds `def mean(`, parses the function and takes its body. The
docstring is dropped when the hole starts after the file's docstring (`function_body`), and kept for
`function_body_no_doc`. Then the body is moved to the hole's indentation. Comparing lines with the
file's docstring would have failed; the AST does not care what the docstring says.
