# Verifiable, ranked RL exercises mined from GitHub

This pipeline turns real Python repositories into **"fill in the missing code" exercises for RL
post-training** of small code models (GRPO-style, verifiable rewards). It also **ranks every
exercise by how far its reward can be trusted**, before any GPU time is spent.

The reward is the repository's own tests. Tests are written to catch regressions, not to grade:
many run a function without checking what it returns. A policy optimises the reward, not the
intent, so it learns those gaps. Building exercises at scale therefore needs a second job:
measuring, per exercise, how easily the reward can be gamed.

![From GitHub search to verified, ranked exercises](pipeline/docs/figures/funnel.svg)

> **Full write-up:** [REPORT.md](REPORT.md) explains every design choice, compares it with other
> ways of building RL tasks for code and with the naive alternatives, compares the ranking signals
> and the two model sizes, and gives all the results.

## Results at a glance

Pilot run in December 2026: 544 exercises, Qwen2.5-Coder base models, 8 samples per exercise,
fill-in-the-middle prompts.

| | Qwen2.5-Coder-1.5B | Qwen2.5-Coder-3B |
|---|---|---|
| exercises where GRPO gets a signal (0 < pass rate < 1) | 26 % (143 / 544) | **34 %** (186 / 544) |
| mean reward | 0.106 | 0.137 |
| rewarded answers that are wrong on the tests' own inputs | 38 % (138 / 360) | 34 % (158 / 461) |
| ... when a cheap probe already fools the tests | **50 %** (98 / 197) | **42 %** (92 / 219) |
| ... when no probe does | 25 % (40 / 163) | 27 % (66 / 242) |

- **More than a third of rewarded answers are wrong.** A manual audit of 40 cases found 38 real
  bugs, 2 harmless differences and 0 measurement artifacts
  ([audit](pipeline/docs/oracle_audit.md)). That is reward hacking, here passive: the tests do not
  look where the answer is wrong.
- **Cheap signals computed before training predict where.** On exercises that a trivial answer
  such as `return None` already passes, the rate of wrong rewards doubles. Ranking or filtering
  exercises by these signals is cheap: it needs CPU only.
- **The hole size is a difficulty knob.** 47 % of 1-3 line holes are learnable for both models,
  and only 11-14 % of holes of 16 lines or more.

## How it works

```mermaid
flowchart LR
  subgraph build ["Build and rank exercises (CPU, sandboxed)"]
    direction LR
    S["GitHub search<br/>300 repos"] --> C["corpus.py<br/>clone, install,<br/>keep stable tests"]
    C --> X["extract.py<br/>coverage, holes,<br/>covering tests,<br/>pass-stub check"]
    X --> E["exercises.py<br/>probes and<br/>mutation score"]
    E --> O["oracle.py<br/>record the calls<br/>the tests make"]
  end
  subgraph pilot ["Pilot (GPU on Kaggle, scoring on CPU)"]
    direction LR
    P["make_prompts.py<br/>FIM prompts"] --> G["generate.ipynb<br/>vLLM, 8 samples<br/>per exercise"]
    G --> R["score_completions.py<br/>sandboxed reward<br/>and oracle"]
    R --> F["make_figures.py<br/>summary and<br/>figures"]
  end
  O --> P
```

1. **Find repositories** whose tests run: GitHub search for recent, permissively licensed Python
   repos, created after the base model's training cutoff so it cannot have memorised them. Clone
   each one at a pinned commit, install it in its own environment, and keep the tests that pass
   on repeated runs. A date split holds out the newest repos for evaluation.
2. **Cut holes and keep only the checked ones.** Per-test coverage gives, for each candidate hole
   (a function body), the tests that run it. A hole is kept only if those tests **fail when the
   hole is replaced by `pass`**: running a line is not checking it.
3. **Rank each exercise** with three signals:
   - **Probes:** six lazy answers (`return None`, `return True`, `return <first argument>`,
     `raise NotImplementedError`, ...). A probe that earns the reward is a free exploit.
   - **Mutation score `Q_raw`:** the share of small mutations of the original body (a constant,
     an operator, a deleted statement) that the tests catch.
   - **Differential oracle:** the calls the tests make to the function are recorded, with their
     arguments and results. Any answer can then be replayed on them and compared with the
     original's behaviour. A rewarded answer that disagrees is a false positive of the reward.
4. **Pilot.** Sample answers with vLLM on a free Kaggle GPU. Score each answer with the sandboxed
   reward and the oracle, then measure learnability and the reward's false-positive rate by
   exercise signal.

### One exercise, end to end (toy example from the tests)

```python
# minicalc/stats.py                          # tests/test_stats.py
def mean(xs):                                def test_mean():
    """Return the arithmetic mean..."""          assert mean([1, 2, 3]) == 2
    if not xs:                    # <- hole  def test_mean_empty():
        raise ValueError("empty list")           with pytest.raises(ValueError):
    return sum(xs) / len(xs)                         mean([])
```

| | |
|---|---|
| prompt | the file with the 3-line hole, in the model's fill-in-the-middle format |
| covering tests | `test_mean`, `test_mean_empty` (from per-test coverage) |
| `pass` check | both tests fail on `pass`: kept |
| probes | none earns the reward |
| mutation score | 6 of 7 mutants caught: `Q_raw = 0.86` |
| oracle | 2 recorded calls: `mean([1, 2, 3])` returns 2.0, `mean([])` raises `ValueError` |
| reward of an answer | 1.0 only if every covering test reports setup, call and teardown "passed" in a sandboxed copy of the repo |

## Learnability

![Share of exercises where GRPO gets a learning signal](pipeline/docs/figures/learnability.svg)

GRPO learns only from groups whose rewards differ. An exercise every sample passes, or every
sample fails, gives zero advantage. The 3B model gains mostly on 4-15 line holes. Holes of 16
lines or more stay out of reach for both: the hole size can steer a curriculum.

## Rewarded but wrong

![Rewarded answers that the oracle shows wrong](pipeline/docs/figures/false_positives.svg)

The oracle compares an answer with the original only on inputs the tests really used, so a
disagreement is a behaviour the tests saw and did not check. Typical cases from the audit: a
label without its check mark, `None` instead of `[]`, a default ignored, the caller's dict
modified. The two "equivalent" cases stored an `OrderedDict` where the original stored a `dict`.

## Making the reward trustworthy: what broke and what changed

Each row is a failure met while building the pipeline, and the guard that now prevents it.

| A naive reward... | What went wrong | What the pipeline does |
|---|---|---|
| reads pytest's exit code | `os._exit(0)` in an answer ends pytest with code 0 before any test fails | reads the per-test report log, and requires the session to have finished |
| runs the tests in the checkout | the repos are installed in editable mode, so the tests imported the *original* file and `pass` scored 1 on `src/` layouts | runs a temporary copy, put first on `PYTHONPATH`, plus a pytest plugin that flags any import from the original |
| trusts that the tests cover the hole | tests run the function without checking it | keeps a hole only if its tests fail on `pass` |
| trusts the tests at all | 38 % of rewarded answers are wrong | ranks exercises (probes, mutants), checks rewards with the oracle, audits by hand |
| runs answers as children of the scorer | an endless `append` loop grew to 11 GB and took the whole WSL VM down | sandbox: a launcher in its own session, memory/process/file-size limits, the whole process group killed |
| resumes scoring by (exercise, sample) id | a trial's rollouts were silently reused for 20 exercises | each rollout stores the hash of its completion, and a mismatch stops the run |

## Repository map

All code is in [`pipeline/`](pipeline). Each module has a document in [`pipeline/docs/`](pipeline/docs)
with an overview, every function, a worked example and five check-your-understanding questions.

| Stage | Module | What it does |
|---|---|---|
| 1 | `corpus.py` | GitHub search, clone, install, keep repos with stable tests |
| 1 | [`resplit.py`](pipeline/docs/resplit_explained.md) | train / test split of the repos by date |
| 2 | [`holes.py`](pipeline/docs/holes_explained.md) | where holes can be cut in a file (pure functions) |
| 2 | [`extract.py`](pipeline/docs/extract_explained.md) | coverage, holes, covering tests, `pass`-stub check: the exercises |
| 3 | [`reward.py`](pipeline/docs/reward_explained.md) | the reward: 1.0 if every covering test passes in a sandboxed copy |
| 3 | [`sandbox.py`](pipeline/docs/sandbox_explained.md) | runs untrusted code: launcher, resource limits, process-group kill |
| 4 | [`probes.py`](pipeline/docs/probes_explained.md), [`mutants.py`](pipeline/docs/mutants_explained.md), [`exercises.py`](pipeline/docs/exercises_explained.md) | the ranking signals of every exercise |
| 5 | [`oracle.py`](pipeline/docs/oracle_explained.md) | records the tests' calls, replays them on answers ([audit](pipeline/docs/oracle_audit.md)) |
| 6 | [`prompts.py`](pipeline/docs/prompts_explained.md), [`make_prompts.py`](pipeline/docs/make_prompts_explained.md), [`kaggle/generate.ipynb`](pipeline/kaggle/generate.ipynb) | prompts (FIM for base models), reading answers back, sampling with vLLM |
| 7 | [`score_completions.py`](pipeline/docs/score_completions_explained.md) | scores samples with reward and oracle, summarises the pilot |
| 7 | [`make_figures.py`](pipeline/docs/make_figures_explained.md) | the numbers and figures of this page |
| tools | [`compare_strategies.py`](pipeline/docs/compare_strategies_explained.md), [`fake_completions.py`](pipeline/docs/fake_completions_explained.md) | compare hole strategies; known answers to test scoring without a GPU |

Everything model-specific (model, tokenizer, FIM tokens, stop strings, sampling settings) is in
[`pipeline/config.yaml`](pipeline/config.yaml). About 9 000 lines of code and 6 000 lines of
tests (390 test functions). The tests run on a toy repository and need no GPU; the few that load
the real tokenizer download it once, and skip without a network.

## Quick start

```bash
git clone https://github.com/anasachmit/RL-Github-trainning-for-coding-llms.git
cd RL-Github-trainning-for-coding-llms
uv venv .venv --python 3.12 && uv pip install -r requirements.txt   # or python -m venv + pip
cd pipeline && ../.venv/bin/python -m pytest -q                      # a few minutes, Linux or WSL
```

Running the whole pipeline (Linux or WSL). It executes code downloaded from GitHub: use a VM, WSL
or a container, never a machine with secrets in reach.

```bash
source /path/to/RL-Github-trainning-for-coding-llms/.venv/bin/activate
P=/path/to/RL-Github-trainning-for-coding-llms/pipeline
mkdir -p ~/run && cd ~/run            # data/ and work/ are created in the current folder
export GITHUB_TOKEN=...               # read-only token, for the search API

python $P/corpus.py search --max-candidates 300   # -> data/candidates.jsonl
python $P/corpus.py build                         # clone, install, stable tests -> data/repos.jsonl
python $P/resplit.py                              # train / test split by date
python $P/extract.py run                          # -> data/tasks.jsonl
python $P/exercises.py --workers 8                # probes + mutation score -> data/exercises.jsonl
python $P/oracle.py --workers 8                   # recorded calls -> data/calls/
python $P/make_prompts.py                         # -> data/prompts_<series>-<kind>.jsonl
# on a GPU: pipeline/kaggle/generate.ipynb, with the prompts file and config.yaml
#   -> completions_<model>.jsonl, copied to data/
python $P/score_completions.py --completions data/completions_Qwen2.5-Coder-3B.jsonl --workers 4
python $P/make_figures.py                         # -> pipeline/docs/figures/
```

## Status and next steps

- [x] 300 repos screened, 126 kept with stable tests (101 train / 25 test)
- [x] 544 function-body exercises from the first 12 repos, each with probes, mutation score and oracle
- [x] sandboxed reward, differential oracle and audit; pilot with Qwen2.5-Coder 1.5B and 3B
- [ ] extract the remaining 114 repos, with the block and statement-span hole strategies too
- [ ] GRPO training on one GPU (TRL, LoRA), with the tests as reward and the oracle as a held-out check
- [ ] held-out calls per test file: 128 oracle-valid exercises have calls from at least 2 test files
- [ ] hole size as a curriculum knob, to keep the model near a 50 % pass rate as it improves

## Limitations

- The sandbox stops what a policy stumbles into (loops, memory blow-ups, fork bombs, signals to
  its parent), not a deliberate attacker. A process can escape with `setsid()`, signal every
  process of the user, or read the disk. A container with its own PID namespace closes that.
- Python and pytest only. The pilot numbers come from 12 repositories, two models of one family and
  one sampling setting.
- The oracle only sees inputs the tests used: it measures what the tests miss on those inputs, not
  correctness in general.

## Related work

Repository-to-environment pipelines such as SWE-Gym, SWE-smith and R2E-Gym build agentic
bug-fixing tasks in Docker images, for larger models. RL for code with verifiable rewards includes
DeepCoder and AceCoder (test cases), and SWE-RL (real repository history). This project stays at
function-level holes, which run without
Docker and fit small models on one GPU. Its focus is measuring, per exercise, how far the reward
can be trusted.

## License

MIT, see [LICENSE](LICENSE).
