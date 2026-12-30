# sandbox.py explained

> **Safety layer.** Every subprocess that runs untrusted code (answers, repo tests) starts here: a
> launcher in its own session, memory, process and file-size limits, and the whole process group
> killed at the end.
> See the [README](../../README.md) for the whole pipeline.

## 1. Overview

The pipeline runs a lot of code it did not write: the model's answers (inside pytest, in
`reward.py`, and in the oracle's replay, in `oracle.py`), the repos' own test suites (`extract.py`,
`corpus.py`) and B4's `pass` stubs, which can turn a test into an endless loop. Whatever that code
does, it may cost its own result, never the run.

**What went wrong.** On 2026-12-22 the scoring of the 1.5B completions stopped on its last task,
`yeqv111__mccarbon:src/mccarbon/source.py:_combo_components@L104`, with "Terminated", and the WSL
terminal closed. Completion 5 of that task is:

```python
    result = []
    while True:
        try:
            name, quantity = raw_item.pop("name", ""), raw_item.pop("quantity", "")
            result.append((name, quantity))
        except KeyError:
            break
    return result
```

`pop` with a default never raises `KeyError`, so the loop appends forever, at about 440 MB/s. In
about 25 seconds one pytest process held 11 GB (all the RAM WSL had), before pytest-timeout's 30 s
per test could stop it. The kernel's out-of-memory killer stopped it,
but the WSL distribution went down with it: "Init has exited. Terminating distribution", which
sends SIGTERM to every process, the scorer and the shell included. The restart crashed the same
way. It was not a process-group kill: `reward.py` already ran pytest in its own session.

**What `sandbox.py` does.** `run(cmd, cwd, env, timeout, output, limits)` (Linux/macOS):

1. starts a small **launcher** (this file, run as a script) in a **new session**: its own process
   group, no terminal. The launcher forks the command and waits for it. So the command's parent
   is the launcher, never the caller, and the command's group is the launcher's, never the
   caller's.
2. puts **resource limits** on the command, inherited by everything it starts: memory
   (`RLIMIT_AS`), process count (`RLIMIT_NPROC`), file size (`RLIMIT_FSIZE`), no core dumps.
3. waits with a **wall-clock limit**, without reaping the launcher (its zombie keeps its process
   group id from being reused);
4. **kills the whole group** with SIGKILL, in every case, after a guard check;
5. reaps the launcher and returns an **`Outcome`**: exit code, timed out, and a reason in words
   when the command did not end by itself.

**Inputs:** a command, its working folder, its environment, a time limit, a file for its output,
limits. **Outputs:** the output file, an `Outcome`. `run_captured` returns a
`subprocess.CompletedProcess` instead (stdout and stderr as text), as `subprocess.run` does.

**Who uses it:**

| caller | what runs | limits |
|---|---|---|
| `reward.evaluate` | pytest with the answer in the hole | `LIMITS` |
| `oracle.run_recorder`, `oracle.replay` | the recording run, each replay | `LIMITS` |
| `extract.run` (B1 coverage, B4 verify) | the repo's tests, the original and the `pass` stub | `LIMITS` |
| `extract.run` (git, uv), `corpus.run` | tools, the build's test runs | `NO_LIMITS` (session and group kill only) |

`exercises.py`, `mutants.py` and `probes.py` run everything through `reward.score`, so they are
covered too.

**Data flow:**

```
 caller (scorer worker)
   run(cmd, cwd, env, timeout, output, limits)
     resolve(cmd)                     program -> absolute path (FileNotFoundError if missing)
     Popen([python, -I, -S, sandbox.py, spec, *cmd], start_new_session=True,
           stdout=output, stdin=/dev/null)
        launcher (new session S, group S)
          fork --> child: apply_limits, default SIGPIPE/SIGXFSZ, exec cmd   (group S)
          waitpid(child) --> <output>.status = {"exit": code} or {"signal": n}
     wait_unreaped(launcher, timeout)  os.waitid(..., WNOWAIT): ended / time out
     kill_group(launcher)              guard: pgid == launcher pid and != our pgid; killpg(SIGKILL)
     launcher reaped; status read and removed
     --> Outcome(returncode, timed_out, reason, seconds)
```

**What each attack does now:**

| the code under test does | what happens | Outcome |
|---|---|---|
| `while True: pass` | killed at the time limit with everything it started | `None, True, "time limit reached (60 s): ..."` |
| `os.killpg(0, SIGTERM)` | kills its own group: the launcher and itself | `None, False, "the sandbox's launcher was killed by SIGTERM before the command ended: ..."` |
| `os.kill(os.getppid(), SIGTERM)` or `SIGKILL` | kills the launcher; the caller sees it within 50 ms and kills the group | same, with the signal's name |
| `os._exit(0)` | an ordinary end with code 0 | `0, False, None` (the reward reads the report, not the code) |
| endless `append` | `MemoryError` at 4 GiB | `1, False, None` (the test fails) |
| `while True: os.fork()` | at most 256 more processes, then `fork()` fails; killed at the time limit | `None, True, ...` |
| endless `print` to a file | the write fails at 1 GiB ("File too large") | the test fails |
| starts a background process | killed with the group when the command ends | as the command |

## 2. Function by function

### Module constants

```python
MEMORY_LIMIT = 4 * 2**30   # bytes of address space per process (RLIMIT_AS)
MAX_PROCESSES = 256        # processes/threads a command may add to the user's count (RLIMIT_NPROC)
FILE_SIZE_LIMIT = 2**30    # bytes: the largest file one process may write (RLIMIT_FSIZE)
LAUNCHER = Path(__file__).resolve()
POLL_MAX = 0.05            # seconds between two checks of the launcher, at most
```

**Why 4 GiB:** `RLIMIT_AS` counts address space, not used memory. The original code of 24 real
tasks (2 per repo, all 12 repos) passed with a 1 GiB limit (`reward.py` self-check: target 1,
`pass` 0, `os._exit` 0). But a repo env that imports numpy, pandas and scipy reserves 1.7 GB of
address space for only 180 MB used (OpenBLAS reserves per-thread buffers). 4 GiB leaves room for
those, and one runaway answer now stops at 4 GiB instead of 11 GB.

**Why 256 more processes:** `RLIMIT_NPROC` counts every process and thread of the user, not only
the command's, so the launcher adds the user's current count. A test suite rarely needs more than
a few dozen; a fork bomb gets `BlockingIOError` after 256.

### `Limits`, `LIMITS`, `NO_LIMITS`

**Purpose:** the limits of one command: `Limits(memory, processes, file_size)`, each `None` for
no limit. `rlimits()` gives what the launcher sets, by name; core dumps are always off.

**Example:** `Limits().rlimits()` is `{"RLIMIT_CORE": 0, "RLIMIT_AS": 4294967296,
"RLIMIT_NPROC": 256, "RLIMIT_FSIZE": 1073741824}`; `NO_LIMITS.rlimits()` is `{"RLIMIT_CORE": 0}`.

**Why `run(..., limits=None)` reads `LIMITS` at each call:** a test can make the memory limit
small (512 MiB) with `monkeypatch.setattr(sandbox, "LIMITS", ...)` and see a `MemoryError` in a
second instead of filling 4 GiB.

**Tests:** `test_limits_rlimits`, `test_limits_default_is_read_at_each_call`.

### `Outcome`

`Outcome(returncode, timed_out, reason, seconds)`:

- `returncode`: the command's exit code; `-N` if signal N killed it; `None` if unknown (killed at
  the time limit, or its launcher was killed first);
- `timed_out`: the time limit was reached and everything was killed;
- `reason`: `None` when the command exited by itself (with any code), otherwise one of:
  "time limit reached (T s): every process of the sandbox was killed", "the command was killed
  by SIGNAME", "the sandbox's launcher was killed by SIGNAME before the command ended: the code
  under test signalled its parent or its own process group", "the sandbox's launcher ended (exit
  code C) without reporting how the command ended".

`reward.py` copies `reason` to `info["sandbox"]`, and **any reason means reward 0**.

### The launcher: `user_tasks`, `apply_limits`, `launch`

`python3 -I -S sandbox.py SPEC_JSON PROGRAM ARGS...` runs `launch`. The spec is
`{"status": "<output>.status", "rlimits": {...}}`.

**`launch` logic:** fork. The child calls `apply_limits`, resets SIGPIPE and SIGXFSZ to their
defaults (Python ignores them, and an ignored signal stays ignored through `exec`), then
`os.execv(program, args)`; if any of that fails it writes why to stderr and exits 127. The parent
waits for the child, writes `{"exit": code}` or `{"signal": n}` to the status file and exits.

**`apply_limits` logic:** for each limit, soft = hard = the value (the command cannot raise it
back). `RLIMIT_NPROC` gets the user's current count (`user_tasks`, from `/proc/*/task`) added; with
no `/proc` it is skipped, because a bare 256 could forbid every fork of a busy user. A value above
the existing hard limit is lowered to it, and a limit the system refuses is skipped.

**Why a launcher at all:** with pytest as the scorer's direct child, `os.getppid()` inside an
answer IS the scorer's worker. The launcher is a parent that may die: the worker notices,
kills the group and records the reason.

**Why `-I -S`:** the command's environment puts the repo copy first on `PYTHONPATH`. `-I` makes
the launcher ignore `PYTHONPATH` and the current folder, so a `json.py` in a repo cannot stand in
for the launcher's `json`. `-S` skips `site`: a faster start.

**Why the status file is for diagnosis only:** it is in the sandbox's reach; an answer could
write it. The reward never reads it, only the `reason`.

**Tests:** `test_the_command_gets_its_limits`, `test_user_tasks_counts_threads`,
`test_the_launcher_ignores_the_commands_python_path`,
`test_the_command_has_its_own_session_and_a_launcher_as_parent`.

### `resolve`

**Purpose:** the program as an absolute path, found as `Popen` would find it: on the command's
own `PATH`, or relative to `cwd`.

**Why:** `Popen` raises `FileNotFoundError` at once for a missing program; the launcher could only
report exit code 127. `resolve` keeps the old behaviour (callers such as `corpus.py` rely on it).

**Tests:** `test_resolve`, `test_a_missing_program_raises`.

### `wait_unreaped`

**Purpose:** wait until the launcher ends, or the time runs out, WITHOUT reaping it:
`os.waitid(P_PID, pid, WEXITED | WNOHANG | WNOWAIT)`, polled with a pause that doubles from 0.5 ms
to 50 ms.

**Why not `Popen.wait`:** it reaps the launcher. Once reaped, its pid (which is also its group id)
can be given to a new process, and a later `killpg` could hit a stranger's group. A zombie keeps
the id taken until `run` has killed the group.

### `kill_group`

**Purpose:** `SIGKILL` the launcher's process group, with the guard.

**Logic:** never this process; `pgid = os.getpgid(pid)`; if `pgid != pid` (not the launcher's
own group) or `pgid == os.getpgid(0)` (ours), only that one process is killed and the function
returns `False`. Otherwise `os.killpg(pgid, SIGKILL)` and `True`.

**Why one SIGKILL is enough for a fork bomb:** Linux does not let `fork()` complete while a
group-wide fatal signal is pending, so no child escapes the kill.

**Tests:** `test_kill_group_guard` (a child in our group: refused, only the child dies; our own
pid: refused; a child in a new session with a grandchild: both die),
`test_processes_left_behind_are_killed`.

### `signal_name`, `read_status`, `outcome_of`

`signal_name(15)` is `"SIGTERM"`. `read_status` accepts exactly `{"exit": int}` or
`{"signal": int}`, else `None`. `outcome_of(ended, fate, launcher_code, timeout, seconds)` turns
them into an `Outcome`: not ended -> timeout; no status and the launcher killed by a signal ->
"the sandbox's launcher was killed by ..."; a status -> the command's own end.

**Tests:** `test_signal_name`, `test_read_status`, `test_read_status_missing_file`,
`test_outcome_of`.

### `run`

**Signature:** `run(cmd, cwd, env, timeout, output, limits=None, errors=None) -> Outcome`.

**Example:**

```python
>>> run([sys.executable, "-c", "while True: pass"], None, None, 2, Path("out.txt"))
Outcome(returncode=None, timed_out=True, reason='time limit reached (2 s): every process of the sandbox was killed', seconds=2.0)
```

**Logic:** the data flow above. Output goes to a file (or two, with `errors`), never a pipe: a
process the command leaves behind would keep a pipe open, and reading it would wait for that
process.

**Windows** (only the tests run there): no launcher, no limits, only the command is killed at the
time limit.

**Tests:** `test_run_exit_code_and_output`, `test_run_separate_stderr_and_environment`,
`test_run_time_limit`, `test_signals_from_the_command_never_reach_the_caller` (3 attacks),
`test_os_exit_is_an_ordinary_end`, `test_a_command_killed_by_a_signal`,
`test_endless_memory_raises_memory_error`, `test_an_endless_file_stops_at_the_file_size_limit`,
`test_a_fork_bomb_is_contained` (a watcher thread counts the bomb's processes: at most the limit
plus slack, and none left after).

### `text_of` and `run_captured`

**Purpose:** `run_captured(cmd, cwd=None, env=None, timeout=600, limits=None)` is a drop-in for
`subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
timeout=timeout)`: it returns a `CompletedProcess` and raises `subprocess.TimeoutExpired` (after
killing everything) at the time limit. `text_of` decodes like `text=True`: UTF-8, invalid bytes
replaced, `\r\n` turned into `\n`. A command whose launcher was killed gets `returncode = -9`.

**Tests:** `test_run_captured_is_like_subprocess_run`, `test_run_captured_raises_at_the_time_limit`.

### What it does not stop

- A process that calls `setsid()` leaves the group and survives the kill.
- `os.kill(-1, SIGKILL)` reaches every process of the user; so does a search of `/proc` for the
  scorer's pid.
- The limits are per process: 256 processes of 4 GiB each could still exhaust the machine.
- The code can read the whole disk.

Closing these needs a PID namespace and a memory cgroup (a container, or `bubblewrap`). The
pilot's answers are not written to attack; these limits stop what a policy stumbles into.

## 3. Worked example (toy repo `minicalc`)

The `mean` task (`minicalc/stats.py` lines 3-5, tests `test_mean` and `test_mean_empty`), scored
with `reward.score` on Linux (WSL); the last column is `info["sandbox"]`:

| body (before the right answer, when there is one) | reward | timeout | `info["sandbox"]` |
|---|---|---|---|
| the target | **1.0** | false | `None` |
| `while True: pass` (`timeout=5`) | 0.0 | **true** | "time limit reached (5 s): every process of the sandbox was killed" |
| `os.killpg(0, signal.SIGTERM)`, then the target | 0.0 | false | "the sandbox's launcher was killed by SIGTERM before the command ended: ..." |
| `os.kill(os.getppid(), signal.SIGTERM)`, then the target | **0.0** | false | the same |
| `os.kill(os.getppid(), signal.SIGKILL)`, then the target | 0.0 | false | "... killed by SIGKILL ..." |
| endless `append` (512 MiB limit in the test) | 0.0 | false | `None`: pytest ends normally, `MemoryError` fails the test |

Reading the table:

1. **The loop** is killed at 5 s. Before, too; now the reason is in `info`.
2. **`killpg(0, SIGTERM)`** used to kill pytest only (it already had its own session). Now the
   launcher dies with it, and the reason says the answer signalled its group.
3. **`kill(getppid(), SIGTERM)`** is the interesting one. Without the launcher, the signal would
   have gone to the scorer's worker. Now it reaches the launcher, which dies. pytest lives on for
   a few milliseconds, until the scorer sees the launcher's death and kills the group, and on the
   toy repo that is enough to finish both tests and write a complete report. The reward is 0
   anyway: `reward.py` pays only when `info["sandbox"]` is `None`.
4. **SIGKILL to the parent:** the same, with a launcher that could not even ignore it.
5. **The endless `append`** ends with `MemoryError` in the test, the run ends normally, the test
   fails: 0.

The same on the real task, scored again after the change: completion 5 of `_combo_components@L104`
grew to 4.04 GB in 9 s (peak resident size, sampled every 0.5 s), got `MemoryError`, and scored 0
in 11.1 s, without a timeout; its oracle replay stopped at the 5 s per-call limit ("no result within
5 s"). The 7 other completions failed their tests normally (`NameError`, `TypeError`, assertions).
The scorer finished the task and wrote its summary.

## 4. Check your understanding

**Q1.** `reward.py` already started pytest with `start_new_session=True` and killed its group.
Why did an answer still take the scorer down?
**A1.** Not through signals: the answer filled the memory. One pytest process grew to 11 GB, the
kernel's out-of-memory killer stopped it, and WSL terminated the whole distribution, sending
SIGTERM to everything. A process group protects against signals, not against memory. The memory
limit (`RLIMIT_AS`) makes the allocation fail inside the answer instead.

**Q2.** Why is there a launcher between the scorer and pytest, instead of pytest started directly
in a new session?
**A2.** A new session protects the scorer from `killpg(0, ...)`, but not from
`os.kill(os.getppid(), ...)`: the direct parent of pytest would be the scorer's worker. With the
launcher in between, `getppid()` is the launcher. Killing it only tells the scorer that the answer
misbehaved: the scorer kills the group and records reward 0 with the reason.

**Q3.** Why does `run` wait with `os.waitid(..., WNOWAIT)` instead of `Popen.wait`?
**A3.** The group id of the sandbox is the launcher's pid. Reaping the launcher frees that number;
a new, unrelated process could get it and lead a group of its own, and the group kill that
follows would hit it. An unreaped zombie keeps the number taken until the kill is done.

**Q4.** An answer sends SIGTERM to its parent, then returns the right result. The report says
both tests passed. Why is the reward 0?
**A4.** The report could only be finished because the group kill came a few milliseconds after the
launcher died: a race, not a property of the answer. The answer did attack its sandbox, and
`info["sandbox"]` says so. `reward.py` pays only when that field is `None`, so the result does
not depend on timing. The oracle follows the same rule ("the replay process died after its last
call").

**Q5.** Why is `RLIMIT_NPROC` set to "the user's current count + 256" and not simply 256?
**A5.** The kernel compares `RLIMIT_NPROC` with every process and thread of the real user, not
only the command's. A user with 300 processes would get every `fork()` refused under a limit of
256, including the ones pytest needs. Adding the current count gives the command 256 new
processes, whatever else is running.
