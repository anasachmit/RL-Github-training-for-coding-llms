"""Tests for sandbox.py.

The plain runs (exit code, output, time limit, run_captured) run everywhere. The attacks need
Linux (WSL): a command that kills its parent or its process group, calls os._exit, eats the
memory, forks without end, writes an endless file or leaves a process behind. On Windows they are
skipped: there the command is started directly, and os.kill(os.getppid(), ...) would end pytest.
In every attack, this process (the caller) going on to its next assertion is the proof that it
survived.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

import sandbox
from sandbox import (FILE_SIZE_LIMIT, MAX_PROCESSES, MEMORY_LIMIT, NO_LIMITS, Limits, Outcome, kill_group,
                     outcome_of, read_status, resolve, run, run_captured, signal_name, user_tasks)

needs_linux = pytest.mark.skipif(not sys.platform.startswith("linux"),
                                 reason="process groups, resource limits and /proc (Linux/WSL)")
MiB = 2**20


def py(code: str) -> list[str]:
    """A command running Python code with this interpreter."""
    return [sys.executable, "-c", code]


def alive(pid: int) -> bool:
    """Whether a process exists and is not a zombie (Linux: reads /proc/<pid>/stat)."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        return False
    return state != "Z"


def gone(pid: int, seconds: float = 5.0) -> bool:
    """Wait until a process no longer runs (a killed orphan is reaped by init a moment later)."""
    deadline = time.monotonic() + seconds
    while alive(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


# ---------------------------------------------------------------- pure helpers


def test_limits_rlimits() -> None:
    assert Limits().rlimits() == {"RLIMIT_CORE": 0, "RLIMIT_AS": MEMORY_LIMIT, "RLIMIT_NPROC": MAX_PROCESSES,
                                  "RLIMIT_FSIZE": FILE_SIZE_LIMIT}
    assert NO_LIMITS.rlimits() == {"RLIMIT_CORE": 0}  # core dumps are always off
    assert Limits(memory=None, file_size=5).rlimits() == {"RLIMIT_CORE": 0, "RLIMIT_NPROC": MAX_PROCESSES,
                                                          "RLIMIT_FSIZE": 5}


def test_signal_name() -> None:
    assert signal_name(15) == "SIGTERM"
    assert signal_name(99999) == "signal 99999"


@pytest.mark.parametrize(("text", "expected"), [
    ('{"exit": 3}', {"exit": 3}),
    ('{"signal": 9}', {"signal": 9}),
    ('{"exit": "3"}', None),               # not a number
    ('{"exit": 0, "signal": 9}', None),    # two answers
    ('{"code": 0}', None),                 # unknown key
    ('[0]', None),
    ('{"exit": 0', None),                  # cut short
])
def test_read_status(tmp_path: Path, text: str, expected: dict | None) -> None:
    (tmp_path / "s").write_text(text, encoding="utf-8")
    assert read_status(tmp_path / "s") == expected


def test_read_status_missing_file(tmp_path: Path) -> None:
    assert read_status(tmp_path / "nope") is None


def test_outcome_of() -> None:
    assert outcome_of(True, {"exit": 3}, 3, 60, 1.5) == Outcome(3, False, None, 1.5)
    # 15 (SIGTERM): a signal Windows knows by name too
    assert outcome_of(True, {"signal": 15}, 143, 60, 1.5) == Outcome(-15, False, "the command was killed by SIGTERM", 1.5)
    timed = outcome_of(False, None, -9, 60, 60.1)
    assert (timed.returncode, timed.timed_out) == (None, True)
    assert timed.reason == "time limit reached (60 s): every process of the sandbox was killed"
    killed = outcome_of(True, None, -15, 60, 0.2)  # no status: the launcher died before the command
    assert (killed.returncode, killed.timed_out) == (None, False)
    assert killed.reason.startswith("the sandbox's launcher was killed by SIGTERM before the command ended")
    crashed = outcome_of(True, None, 1, 60, 0.2)
    assert crashed.reason == "the sandbox's launcher ended (exit code 1) without reporting how the command ended"


def test_resolve(tmp_path: Path) -> None:
    folder, name = os.path.split(sys.executable)
    assert resolve([sys.executable, "-V"], None, None) == [os.path.abspath(sys.executable), "-V"]
    found = resolve([name, "-V"], None, {"PATH": folder})  # searched on the command's own PATH
    assert os.path.samefile(found[0], sys.executable) and found[1:] == ["-V"]
    (tmp_path / "tool").write_text("", encoding="utf-8")
    assert resolve(["./tool"], tmp_path, None) == [os.path.abspath(tmp_path / "tool")]  # relative to cwd
    with pytest.raises(FileNotFoundError):
        resolve(["no-such-program-xyz"], None, {"PATH": str(tmp_path)})
    with pytest.raises(FileNotFoundError):
        resolve([str(tmp_path / "missing")], None, None)


@needs_linux
def test_user_tasks_counts_threads() -> None:
    assert user_tasks() >= len(os.listdir("/proc/self/task")) >= 1  # this process's threads at least


# ---------------------------------------------------------------- plain runs (every platform)


def test_run_exit_code_and_output(tmp_path: Path) -> None:
    out = tmp_path / "out.txt"
    outcome = run(py("import sys; print('hi', flush=True); print('oops', file=sys.stderr); raise SystemExit(3)"),
                  tmp_path, None, 60, out)
    assert (outcome.returncode, outcome.timed_out, outcome.reason) == (3, False, None)
    assert out.read_text(encoding="utf-8").split() == ["hi", "oops"]  # stderr goes to the same file
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.txt"]  # the status file is gone


def test_run_separate_stderr_and_environment(tmp_path: Path) -> None:
    out, err = tmp_path / "out.txt", tmp_path / "err.txt"
    code = "import os, sys; print(os.environ['ONLY_HERE'], os.getcwd()); print('bad', file=sys.stderr)"
    outcome = run(py(code), tmp_path, {**os.environ, "ONLY_HERE": "yes"}, 60, out, errors=err)
    assert outcome.returncode == 0
    word, cwd = out.read_text(encoding="utf-8").split()
    assert word == "yes" and os.path.samefile(cwd, tmp_path)
    assert err.read_text(encoding="utf-8").strip() == "bad"


def test_run_time_limit(tmp_path: Path) -> None:
    outcome = run(py("while True: pass"), tmp_path, None, 2, tmp_path / "out.txt")
    assert (outcome.returncode, outcome.timed_out) == (None, True)
    assert outcome.reason.startswith("time limit reached (2 s)")
    assert 2 <= outcome.seconds < 15


def test_run_captured_is_like_subprocess_run(tmp_path: Path) -> None:
    code = ("import sys; sys.stdout.buffer.write(b'a\\r\\nb\\xff\\n'); sys.stderr.write('e'); "
            "raise SystemExit(2)")
    r = run_captured(py(code), tmp_path, None, 60)
    assert isinstance(r, subprocess.CompletedProcess)
    assert (r.returncode, r.stdout, r.stderr) == (2, "a\nb\ufffd\n", "e")  # line ends, invalid UTF-8 replaced


def test_run_captured_raises_at_the_time_limit(tmp_path: Path) -> None:
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        run_captured(py("import time; print('started', flush=True); time.sleep(60)"), tmp_path, None, 2)
    assert caught.value.output == "started\n"  # what was written before the kill


def test_a_missing_program_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run(["no-such-program-xyz"], tmp_path, None, 10, tmp_path / "out.txt")


# ---------------------------------------------------------------- attacks (Linux)


@needs_linux
def test_the_command_has_its_own_session_and_a_launcher_as_parent(tmp_path: Path) -> None:
    out = tmp_path / "out.txt"
    run(py("import os; print(os.getsid(0), os.getpgid(0), os.getppid())"), tmp_path, None, 60, out)
    sid, pgid, parent = map(int, out.read_text(encoding="utf-8").split())
    assert sid == pgid == parent       # the launcher leads the new session and the group
    assert sid != os.getsid(0) and pgid != os.getpgid(0) and parent != os.getpid()


@needs_linux
@pytest.mark.parametrize(("attack", "name"), [
    ("os.killpg(0, signal.SIGTERM)", "SIGTERM"),          # its own process group
    ("os.kill(os.getppid(), signal.SIGTERM)", "SIGTERM"),  # its parent, politely
    ("os.kill(os.getppid(), signal.SIGKILL)", "SIGKILL"),  # its parent, for sure
])
def test_signals_from_the_command_never_reach_the_caller(tmp_path: Path, attack: str, name: str) -> None:
    outcome = run(py(f"import os, signal, time\n{attack}\ntime.sleep(30)"), tmp_path, None, 20, tmp_path / "out.txt")
    assert (outcome.returncode, outcome.timed_out) == (None, False)  # ended at once, not at the limit
    assert outcome.reason.startswith(f"the sandbox's launcher was killed by {name} before the command ended")
    assert outcome.seconds < 10  # the caller saw the launcher die and killed the sleeping command


@needs_linux
def test_os_exit_is_an_ordinary_end(tmp_path: Path) -> None:
    outcome = run(py("import os; os._exit(0)"), tmp_path, None, 60, tmp_path / "out.txt")
    assert (outcome.returncode, outcome.timed_out, outcome.reason) == (0, False, None)


@needs_linux
def test_a_command_killed_by_a_signal(tmp_path: Path) -> None:
    outcome = run(py("import os, signal; os.kill(os.getpid(), signal.SIGSEGV)"), tmp_path, None, 60,
                  tmp_path / "out.txt")
    assert (outcome.returncode, outcome.reason) == (-11, "the command was killed by SIGSEGV")
    assert not list(tmp_path.glob("core*"))  # RLIMIT_CORE 0: no core dump


@needs_linux
@pytest.mark.parametrize("then", ["", "while True: pass"])  # the command ends, or loops until the limit
def test_processes_left_behind_are_killed(tmp_path: Path, then: str) -> None:
    code = ("import subprocess, sys\n"
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "open('pid', 'w').write(str(p.pid))\n" + then)
    run(py(code), tmp_path, None, 3, tmp_path / "out.txt")
    assert gone(int((tmp_path / "pid").read_text()))


@needs_linux
def test_kill_group_guard(tmp_path: Path) -> None:
    # A child in OUR process group: the guard refuses to kill the group, only the child dies.
    ours = subprocess.Popen(py("import time; time.sleep(60)"))
    try:
        assert kill_group(ours.pid) is False
        assert ours.wait(timeout=10) == -9
    finally:
        ours.kill()
    assert kill_group(os.getpid()) is False  # never this process
    # A child in a new session, with a grandchild: the whole group dies.
    code = ("import subprocess, sys, time\n"
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            "open('pid', 'w').write(str(p.pid)); time.sleep(60)")
    leader = subprocess.Popen(py(code), cwd=tmp_path, start_new_session=True)
    try:
        deadline = time.monotonic() + 10
        while not (tmp_path / "pid").exists() or not (tmp_path / "pid").read_text():
            assert time.monotonic() < deadline
            time.sleep(0.05)
        assert kill_group(leader.pid) is True
        assert leader.wait(timeout=10) == -9
        assert gone(int((tmp_path / "pid").read_text()))
    finally:
        leader.kill()


@needs_linux
def test_the_command_gets_its_limits(tmp_path: Path) -> None:
    out = tmp_path / "out.txt"
    show = ("import resource as r\n"
            "print(*[r.getrlimit(getattr(r, n))[i] for n in ('RLIMIT_AS', 'RLIMIT_FSIZE', 'RLIMIT_CORE', "
            "'RLIMIT_NPROC') for i in (0, 1)])")
    run(py(show), tmp_path, None, 60, out)
    as_soft, as_hard, fs_soft, fs_hard, core_soft, core_hard, np_soft, np_hard = map(int, out.read_text().split())
    assert (as_soft, as_hard, fs_soft, fs_hard, core_soft, core_hard) == (MEMORY_LIMIT, MEMORY_LIMIT, FILE_SIZE_LIMIT,
                                                                          FILE_SIZE_LIMIT, 0, 0)
    assert np_soft == np_hard >= MAX_PROCESSES  # the user's count at the start + MAX_PROCESSES
    import resource
    run(py(show), tmp_path, None, 60, out, NO_LIMITS)  # tools: our own limits, but no core dumps
    values = list(map(int, out.read_text().split()))
    assert values[:2] == list(resource.getrlimit(resource.RLIMIT_AS)) and values[4:6] == [0, 0]


@needs_linux
def test_endless_memory_raises_memory_error(tmp_path: Path) -> None:
    # The answer that took WSL down on 2026-12-22: pop() with a default never raises KeyError.
    code = "d, out = {}, []\nwhile True:\n    try:\n        out.append((d.pop('a', ''), d.pop('b', '')))\n" \
           "    except KeyError:\n        break"
    outcome = run(py(code), tmp_path, None, 60, tmp_path / "out.txt", Limits(memory=512 * MiB))
    assert (outcome.returncode, outcome.timed_out) == (1, False)
    assert "MemoryError" in (tmp_path / "out.txt").read_text(encoding="utf-8")
    assert outcome.seconds < 30


@needs_linux
def test_an_endless_file_stops_at_the_file_size_limit(tmp_path: Path) -> None:
    outcome = run(py("open('big', 'wb').write(b'x' * (8 * 2**20))"), tmp_path, None, 60, tmp_path / "out.txt",
                  Limits(file_size=MiB))
    assert outcome.returncode == 1
    assert "File too large" in (tmp_path / "out.txt").read_text(encoding="utf-8")
    assert (tmp_path / "big").stat().st_size <= MiB


def bomb_processes(marker: str) -> int:
    """How many running processes have `marker` in their command line (Linux)."""
    count = 0
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                if marker.encode() in (entry / "cmdline").read_bytes() and alive(int(entry.name)):
                    count += 1
            except OSError:
                pass  # ended meanwhile
    return count


@needs_linux
@pytest.mark.skipif(hasattr(os, "getuid") and os.getuid() == 0, reason="RLIMIT_NPROC does not apply to root")
def test_a_fork_bomb_is_contained(tmp_path: Path) -> None:
    marker = f"bomb-{uuid.uuid4().hex}"  # in the command line of the bomb and of every copy it forks
    bomb = f"import os  # {marker}\nwhile True:\n    try:\n        os.fork()\n    except OSError:\n        pass"
    peak, done = [0], threading.Event()

    def watch() -> None:
        """Record the most bomb processes seen at once."""
        while not done.is_set():
            peak[0] = max(peak[0], bomb_processes(marker))
            time.sleep(0.05)

    watcher = threading.Thread(target=watch)
    watcher.start()
    try:
        outcome = run(py(bomb), tmp_path, None, 3, tmp_path / "out.txt", Limits(processes=16))
    finally:
        done.set()
        watcher.join()
    assert outcome.timed_out           # it never ends by itself...
    assert 2 <= peak[0] <= 16 + 8      # ...it did fork, but only up to its limit (+ slack: the
                                       # limit counts every process of the user, which come and go)
    deadline = time.monotonic() + 10
    while bomb_processes(marker):      # ...and nothing is left of it after the group kill
        assert time.monotonic() < deadline
        time.sleep(0.1)


@needs_linux
def test_the_launcher_ignores_the_commands_python_path(tmp_path: Path) -> None:
    # The reward's env puts the repo copy first on PYTHONPATH: a json.py there must not replace
    # the launcher's json (-I).
    trap = tmp_path / "trap"
    trap.mkdir()
    for name in ("json", "signal", "resource"):
        (trap / f"{name}.py").write_text("raise SystemExit('the launcher imported the trap')\n", encoding="utf-8")
    outcome = run(py("print('ran')"), tmp_path, {**os.environ, "PYTHONPATH": str(trap)}, 60, tmp_path / "out.txt",
                  NO_LIMITS)
    assert outcome.returncode == 0 and (tmp_path / "out.txt").read_text(encoding="utf-8") == "ran\n"


class Started(Exception):
    """Raised by the fake Popen below, once it has seen the launcher's command."""


def test_limits_default_is_read_at_each_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = []

    def fake_popen(args: list[str], **kwargs: object) -> None:
        """Keep the command instead of starting it."""
        seen.append(args)
        raise Started

    monkeypatch.setattr(sandbox, "POSIX", True)
    monkeypatch.setattr(sandbox.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(sandbox, "LIMITS", Limits(memory=123))  # what a test of reward.py does
    with pytest.raises(Started):
        run(py("pass"), tmp_path, None, 10, tmp_path / "out.txt")
    assert seen[0][:4] == [sys.executable, "-I", "-S", str(sandbox.LAUNCHER)]
    assert '"RLIMIT_AS": 123' in seen[0][4]  # the launcher's spec
