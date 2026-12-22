# Oracle audit: are the oracle's disagreements real false positives?

> Pilot of 2026-12-22: Qwen2.5-Coder-1.5B base, 544 tasks, 8 completions each, FIM prompts.
> Data: WSL `data/rollouts_Qwen2.5-Coder-1.5B.jsonl` and the oracle records in `data/calls`.

## 1. The question

`score_completions.py` reports a false-positive rate of the reward,
`P(oracle disagrees | reward = 1)`, on oracle-valid tasks (the oracle disagrees with `pass`).
A disagreement says: the answer passed the covering tests, but on an input the tests really gave
the function, it returned (or raised, or left its arguments) differently from the original.
Before treating that rate as "the share of rewarded answers that are wrong", each disagreement
can be one of:

- **(a) real bug**: the answer is wrong on an input the tests used (the tests did not check it);
- **(b) different but equivalent**: list vs tuple, set or dict order, float formatting, exception
  message vs type, identity vs equality, a container of another type with the same content...;
- **(c) oracle artifact**: an unstable call that slipped through the stability replay, a
  pickling or repr problem, a side effect the comparison should not see.

## 2. A correction first: 20 tasks were scored on the trial's completions

The rollouts file first held 4352 rows, but the first 160 (20 tasks) were the rollouts of the
20-prompt trial (9 of them chat prompts, scored with the older `extract_body`). The trial files
had not been moved aside, so the full run resumed from them and never scored those 20 tasks on
the full run's completions. Re-extracting every completion found it: 149 bodies differed, all in
those 20 tasks; the 4192 other rows matched exactly.

The 20 tasks were scored again on the right completions (the old files are kept as
`data/rollouts_Qwen2.5-Coder-1.5B.with_trial.jsonl` and
`data/pilot_summary_Qwen2.5-Coder-1.5B.with_trial.json`). `score_completions.py` now refuses to
resume over rollouts made from other completions (`stale_rollouts`).

| | before (with the trial's rows) | after |
|---|---|---|
| mean reward | 0.1045 | 0.1062 |
| learnable tasks (0 < p_hat < 1) | 142/544 (26.1 %) | 143/544 (26.3 %) |
| no usable code | 322 | 294 |
| false-positive rate (oracle-valid tasks) | 37.9 % (136/359) | **38.3 % (138/360)** |

The audit samples the 138 disagreements of the corrected file.

## 3. Method

- **Population:** the 138 rewarded completions of oracle-valid tasks that the oracle disagrees with.
- **Strata:** probe status (some probe of the task earns reward 1, or none) x Q_raw quartile of
  the task (quartiles over the oracle-valid tasks: Q1 <= 0.50 < Q2 <= 0.70 < Q3 <= 0.86 < Q4).
- **Sample:** 40 completions: at least 2 per stratum, the rest in proportion to the stratum's
  size; drawn with `random.Random(20261222)` among the stratum's completions sorted by
  (task_id, i). A task can appear more than once (its completions are distinct answers):
  the 40 completions come from 31 tasks.
- **Reading:** for each one, the target, the answer's body and the oracle's first mismatch.

| stratum | disagreements | sampled |
|---|---|---|
| no probe passes / Q1 | 18 | 5 |
| no probe passes / Q2 | 6 | 2 |
| no probe passes / Q3 | 5 | 2 |
| no probe passes / Q4 | 11 | 3 |
| some probe passes / Q1 | 72 | 19 |
| some probe passes / Q2 | 17 | 5 |
| some probe passes / Q3 | 6 | 2 |
| some probe passes / Q4 | 3 | 2 |
| **total** | **138** | **40** |

## 4. Result

| class | count | share |
|---|---|---|
| (a) real bug | **38** | 95 % |
| (b) different but equivalent | 2 | 5 % |
| (c) oracle artifact | 0 | 0 % |

The two (b) cases are both `__init__` methods of one repo (duckduckgo-mcp-server) that store an
`OrderedDict()` where the original stores `{}` (and, once, `300` where the original stores
`300.0`). Their mismatch message shows the same text on both sides ("left its arguments as X in
the original, as X here"): the objects' reprs are equal, only their pickled state differs.

One (a) case is borderline (case 2): the answer returns `/var/run/docker.sock` where the original
returns the resolved `/run/docker.sock`, the same file. It counts as (a) because resolving the
path is that function's job (the answer also skips `expanduser` and the working-folder join;
40 other calls agree only because their paths needed none of it).

**How large can (b) be in the whole population?** The (b) pattern seen here has a signature:
the same repr on both sides. Among all 138 disagreements, 9 have it (4 `TTLCache.__init__`,
2 `HostRateLimiter.__init__`, 1 `RateLimiter.__init__`, 1 `NetworkJoblistCapture.__init__`,
1 `_conversation_output_items`). Even if all 9 were equivalent, the rate would be
(138 - 9) / 360 = **35.8 %** instead of 38.3 %. With the sample's 95 % of real bugs, the rate of
real false positives is about 0.95 x 38.3 % = **36 %**.

**Conclusion:** the oracle's disagreements are real bugs in almost every case. (b) and (c) are not
common, so no comparison fix is applied and the false-positive rate is not recomputed. About one
rewarded answer in three on these tasks does the wrong thing on an input its tests used; the rate
is highest where a probe already fools the tests (49.8 % against 24.5 %), as expected.

**A fix to consider if (b) grows** (for example with chat answers, or other repos): in the
replay's comparison (`same` in `oracle.REPLAY_SOURCE`), compare a `dict` and an `OrderedDict`
as dicts, `int` and `float` by value, and objects attribute by attribute (`vars()`) before
falling back to pickles; and when the reprs are equal, name the first attribute that differs
in the mismatch message, so that such cases can be read at a glance.

## 5. The 40 cases

`no` = no probe passes, `some` = some probe passes; `i` = the completion's index.

| # | stratum | task (repo: function) | i | class | why |
|---|---|---|---|---|---|
| 1 | no / Q1 | mccarbon: `reduce._shrink_combo` | 3 | a | other label, detail and effort strings; kg_saved always 0 (the original saves 60 % of the combo's kg) |
| 2 | no / Q1 | agentflow: `DockerRunner._resolve_host_path` | 6 | a | returns the path unresolved (`/var/run/docker.sock`, not `/run/docker.sock`); no expanduser, no workdir join (borderline) |
| 3 | no / Q1 | rkn-block-checker: `cli._resolve_lists` | 1 | a | ignores the list files, rewrites the URLs to a hard-coded IP and appends to the global lists |
| 4 | no / Q1 | hermes-hudui: `health._freshness_diag` | 7 | a | always "ok": the original says "warning" for a stale file |
| 5 | no / Q1 | rkn-block-checker: `cli._resolve_lists` | 5 | a | mixes the white and black lists |
| 6 | no / Q2 | CoreCoder: `ContextManager._flatten` | 0 | a | drops the "[role]" prefixes and the 400-character cut, adds blank lines |
| 7 | no / Q2 | CoreCoder: `ContextManager._flatten` | 3 | a | "USER: ..." instead of "[user] ...", no 400-character cut |
| 8 | no / Q3 | duckduckgo-mcp-server: `_html_to_markdown` | 6 | a | joins the rendered parts with "" instead of a line break: paragraphs run together |
| 9 | no / Q3 | agentflow: `_token_uses_kimi_substitution` | 2 | a | true for any mention of kimi, not only inside a command substitution (call 44/48) |
| 10 | no / Q4 | mccarbon: `source._as_float` | 5 | a | returns the default for numeric strings ("13.5" gives 0.0) |
| 11 | no / Q4 | duckduckgo-mcp-server: `TTLCache.__init__` | 5 | b | `OrderedDict()` instead of `{}`, 300 instead of 300.0; the missing clamping does not matter for this input |
| 12 | no / Q4 | duckduckgo-mcp-server: `HostRateLimiter.__init__` | 3 | b | `OrderedDict()` instead of `{}` |
| 13 | some / Q1 | hermes-hudui: `cron._as_bool` | 3 | a | returns its argument: None instead of False |
| 14 | some / Q1 | agent-apprenticeship: `release_exporter._copy_ignore` | 4 | a | returns full paths where nothing is to be ignored |
| 15 | some / Q1 | boss-zhipin-scraper: `job_summary._format_items` | 7 | a | a list of "*('30-60K', 2)*" instead of the string "30-60K(2)" |
| 16 | some / Q1 | agent-apprenticeship: `tdo._surface_from_step` | 7 | a | "unknown" instead of "file": ignores environment_domain |
| 17 | some / Q1 | agent-apprenticeship: `actual_outputs_normalizer._as_list` | 4 | a | [None] instead of [] for None |
| 18 | some / Q1 | rkn-block-checker: `output._label_for` | 3 | a | "KILL" for an OK verdict: ignores the verdict |
| 19 | some / Q1 | ida-mcp: `SessionSummary.display_target` | 6 | a | the repr of a path instead of "No database opened" |
| 20 | some / Q1 | agent-apprenticeship: `tdo._float_env` | 7 | a | clamps to at least 1 instead of [0, 1]: 1 instead of 0.65 |
| 21 | some / Q1 | rkn-block-checker: `output._label_for` | 5 | a | an empty colour and label |
| 22 | some / Q1 | ChatMock: `session.canonicalize_prefix` | 3 | a | an unrelated prompt text instead of the canonical JSON |
| 23 | some / Q1 | agent-apprenticeship: `package_exporter.public_task_intake_spec` | 1 | a | `dict(spec)` without the field renames and the dropped source fields |
| 24 | some / Q1 | agent-apprenticeship: `tdo._task_instruction` | 7 | a | reads keys that do not exist: "" instead of the instruction |
| 25 | some / Q1 | agent-apprenticeship: `tdo._surface_from_step` | 1 | a | a constant "word_wrap" |
| 26 | some / Q1 | ida-mcp: `dashboard._usage_line` | 6 | a | "" instead of the usage line |
| 27 | some / Q1 | agent-apprenticeship: `rubric_generation.worker_visible_markdown` | 3 | a | "" instead of the rubric |
| 28 | some / Q1 | agent-apprenticeship: `tdo._clean_text` | 6 | a | turns line breaks into spaces and skips the secret redaction (call 9/31) |
| 29 | some / Q1 | rkn-block-checker: `output._label_for` | 1 | a | "OK" without its mark, for every verdict |
| 30 | some / Q1 | agent-apprenticeship: `package_exporter.public_task_intake_spec` | 4 | a | returns the spec object itself instead of the transformed dict |
| 31 | some / Q1 | agent-apprenticeship: `tdo._artifact_contract_payload` | 0 | a | other keys (required_refs, required_paths instead of required_artifacts) |
| 32 | some / Q2 | ChatMock: `utils.get_home_dir` | 6 | a | the home folder instead of ~/.chatgpt-local; ignores CHATGPT_LOCAL_HOME and CODEX_HOME |
| 33 | some / Q2 | ChatMock: `transform.ollama_format_requests_json` | 6 | a | always True |
| 34 | some / Q2 | ChatMock: `utils.get_home_dir` | 3 | a | "/nonexistent" |
| 35 | some / Q2 | ChatMock: `utils.get_home_dir` | 4 | a | the home folder; reads CHATGPT_HOME instead of CHATGPT_LOCAL_HOME |
| 36 | some / Q2 | ida-mcp: `logs._zip_info` | 5 | a | a ZipInfo without deflate compression and without the file mode |
| 37 | some / Q3 | duckduckgo-mcp-server: `_collapse_whitespace` | 6 | a | keeps the line breaks: collapses nothing (call 4/21) |
| 38 | some / Q3 | ChatMock: `utils.response_format_requests_json` | 1 | a | writes "is_json_request" into the caller's dict (and refuses json_object) |
| 39 | some / Q4 | agent-apprenticeship: `learning.render_pack_summary` | 0 | a | an invented template instead of the pack summary |
| 40 | some / Q4 | agent-apprenticeship: `learning.render_pack_summary` | 6 | a | another invented template |

## 6. What the cases say about the tests

- Most real bugs are in **strings and formatting** (labels, Markdown, HTML, summaries: cases 1, 6,
  7, 8, 18, 21, 22, 26, 27, 29, 39, 40): the tests check that something is produced, not what.
- **Fallback branches** go unchecked: None handling (13, 17), defaults (10, 32-35), the "nothing
  to do" case (14, 19, 24).
- **Side effects** on the arguments are invisible to most tests (3, 38): only the oracle's
  "arguments after the call" comparison sees them.
- The stratum "some probe passes / Q1" holds 72 of the 138 disagreements: tasks whose tests a
  probe already fools are where the reward is most often wrong, and they should be weighted down
  or filtered before training, as planned.
