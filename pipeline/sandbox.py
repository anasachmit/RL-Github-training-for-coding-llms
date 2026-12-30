"""Run a command that executes code we do not trust, so that nothing it does can stop the caller.

reward.py and oracle.py run model-written code inside pytest; extract.py and corpus.py run the
repos' own test suites (third-party code, and `pass` stubs that can make a test loop). Every one
of their subprocesses starts here: run() writes the output to a file, run_captured() returns it
as text (like subprocess.run(capture_output=True, text=True, timeout=...)).

On Linux/macOS, run():

1. starts a small LAUNCHER (this file, run as a script) in a NEW SESSION (start_new_session=True:
   its own process group, no terminal). The launcher forks the command and waits for it. So the
   command's parent is the launcher, never the caller, and the command's process group is the
   launcher's, never the caller's:
     os.kill(os.getppid(), SIGTERM or SIGKILL)   kills the launcher, not the scorer
     os.killpg(0, SIGTERM)                       kills the launcher and the command, nothing else
     os._exit(0)                                 ends the command; the launcher reports exit code 0
   The launcher writes how the command ended (exit code or signal) to a status file. No status
   file means the launcher died first: the code under test signalled its parent or its group.
2. puts resource limits on the command (inherited by everything it starts), see Limits:
     RLIMIT_AS     memory (address space) of each process: an endless `append` loop raises
                   MemoryError at MEMORY_LIMIT instead of filling the RAM. On 2026-12-22 one
                   answer's endless loop grew a pytest process to 11 GB; the kernel's
                   out-of-memory kill then took the whole WSL distribution down, the scorer and
                   the terminal with it.
     RLIMIT_NPROC  at most MAX_PROCESSES processes or threads more than the user has when the
                   command starts: a fork bomb gets "Resource temporarily unavailable"
     RLIMIT_FSIZE  the largest file a process may write: an endless print stops at FILE_SIZE_LIMIT
     RLIMIT_CORE   0: no core dumps
3. waits with a wall-clock limit WITHOUT reaping the launcher (os.waitid with WNOWAIT): while
   its zombie exists, its process group id cannot be given to another process;
4. kills the whole process group with SIGKILL, in every case (a normal end too: whatever the
   command started must not keep running). Guard: only a group that is the launcher's own
   (pgid == its pid) and is not the caller's (os.getpgid(0)); otherwise only the launcher is
   killed;
5. reaps the launcher and returns an Outcome: exit code, timed out, and a reason in words when
   the command did not end by itself.

On Windows (only the tests run there) the command starts directly, without limits, and only it
is killed at the time limit.

What this does not stop (that needs a container or a PID namespace): a process that leaves the
group with setsid() survives the group kill; os.kill(-1, SIGKILL) reaches every process of the
user; the code can read the whole disk. See docs/sandbox_explained.md.

  python3 sandbox.py SPEC_JSON PROGRAM ARGS...   the launcher (started by run(), never by hand)
"""

from __future__ import annotations

import errno
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

try:
    import resource  # POSIX only
except ImportError:  # Windows: no limits there
    resource = None

POSIX = os.name != "nt"
MEMORY_LIMIT = 4 * 2**30   # bytes of address space per process (RLIMIT_AS)
MAX_PROCESSES = 256        # processes/threads a command may add to the user's count (RLIMIT_NPROC)
FILE_SIZE_LIMIT = 2**30    # bytes: the largest file one process may write (RLIMIT_FSIZE)
LAUNCHER = Path(__file__).resolve()  # this file, run as the launcher
POLL_MAX = 0.05            # seconds: the longest pause between two checks of the launcher


@dataclass(frozen=True)
class Limits:
    """Resource limits of a command and of everything it starts (None = no limit).

    Attributes:
        memory (int | None): bytes of address space of each process (RLIMIT_AS).
        processes (int | None): how many processes or threads the command may add to the
            user's count at its start (RLIMIT_NPROC counts every process of the user).
        file_size (int | None): bytes, the largest file a process may write (RLIMIT_FSIZE).
    """
    memory: int | None = MEMORY_LIMIT
    processes: int | None = MAX_PROCESSES
    file_size: int | None = FILE_SIZE_LIMIT

    def rlimits(self) -> dict[str, int]:
        """The values the launcher sets, by resource name; core dumps are always off.

        Returns:
            dict[str, int]: e.g. {"RLIMIT_CORE": 0, "RLIMIT_AS": 4294967296, ...}.
        """
        named = (("RLIMIT_AS", self.memory), ("RLIMIT_NPROC", self.processes), ("RLIMIT_FSIZE", self.file_size))
        return {"RLIMIT_CORE": 0, **{name: int(value) for name, value in named if value is not None}}


LIMITS = Limits()                     # code under test: answers, stubs, the repos' tests
NO_LIMITS = Limits(None, None, None)  # tools (git, uv): only the session and the group kill


@dataclass(frozen=True)
class Outcome:
    """How a sandboxed command ended.

    Attributes:
        returncode (int | None): the command's exit code; -N if signal N killed it; None if
            unknown: killed at the time limit, or its launcher was killed first.
        timed_out (bool): the wall-clock limit was reached and everything was killed.
        reason (str | None): in words, why the command did not end by itself with an exit
            code (time limit, a signal, its launcher killed); None when it exited, with any code.
        seconds (float): wall-clock time.
    """
    returncode: int | None
    timed_out: bool
    reason: str | None
    seconds: float


# ---------------------------------------------------------------- the launcher (a separate process)


def user_tasks() -> int | None:
    """How many processes and threads the real user has now: what RLIMIT_NPROC counts.

    Returns:
        int | None: the count; None where there is no /proc (macOS).
    """
    uid, count = os.getuid(), 0
    try:
        names = os.listdir("/proc")
    except OSError:
        return None
    for name in names:
        if name.isdigit():
            try:
                if os.stat(f"/proc/{name}").st_uid == uid:
                    count += len(os.listdir(f"/proc/{name}/task"))  # each thread counts
            except OSError:
                pass  # the process ended meanwhile
    return count


def apply_limits(rlimits: dict[str, int]) -> None:
    """Set resource limits on this process (soft = hard, so the command cannot raise them back).

    RLIMIT_NPROC is relative: the user's current count is added, because the kernel compares the
    limit with every process and thread of the user, not only the command's. A value above the
    existing hard limit is lowered to it (raising a hard limit is not allowed). A limit the
    system refuses (macOS and RLIMIT_AS) is skipped.

    Args:
        rlimits (dict[str, int]): Limits.rlimits().
    """
    for name, value in rlimits.items():
        which = getattr(resource, name, None)
        if which is None:
            continue
        if name == "RLIMIT_NPROC":
            count = user_tasks()
            if count is None:
                continue  # no base to add to: a bare value could stop every fork
            value += count
        hard = resource.getrlimit(which)[1]
        if hard != resource.RLIM_INFINITY:
            value = min(value, hard)
        try:
            resource.setrlimit(which, (value, value))
        except (ValueError, OSError):
            pass


def launch(argv: list[str]) -> None:
    """The launcher: fork the command under its limits, wait for it, write how it ended; never returns.

    Args:
        argv (list[str]): [spec as JSON ({"status": file, "rlimits": {...}}), program, args...];
            the program is an absolute path (run() resolves it).
    """
    spec, cmd = json.loads(argv[0]), argv[1:]
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # end by the signal, not by a KeyboardInterrupt traceback
    pid = os.fork()
    if pid == 0:  # the child: limits, the default signal handling a new program expects, the command
        try:
            apply_limits(spec["rlimits"])
            for name in ("SIGPIPE", "SIGXFSZ"):  # Python ignores them; exec would keep them ignored
                if hasattr(signal, name):
                    signal.signal(getattr(signal, name), signal.SIG_DFL)
            os.execv(cmd[0], cmd)
        except BaseException as e:  # noqa: BLE001 - whatever went wrong, report it and leave
            try:
                os.write(2, f"sandbox launcher: cannot run {cmd[0]}: {e}\n".encode("utf-8", "replace"))
            finally:
                os._exit(127)
    _, status = os.waitpid(pid, 0)
    if os.WIFSIGNALED(status):
        fate, code = {"signal": os.WTERMSIG(status)}, 128 + os.WTERMSIG(status)
    else:
        fate, code = {"exit": os.WEXITSTATUS(status)}, os.WEXITSTATUS(status)
    Path(spec["status"]).write_text(json.dumps(fate), encoding="utf-8")
    os._exit(code)


# ---------------------------------------------------------------- the caller's side


def resolve(cmd: list[str], cwd: Path | None, env: dict[str, str] | None) -> list[str]:
    """The command with its program as an absolute path, found as Popen would find it.

    Args:
        cmd (list[str]): the command.
        cwd (Path | None): its working directory (a relative program path is relative to it).
        env (dict[str, str] | None): its environment (its PATH is searched); None = ours.

    Returns:
        list[str]: the command, program absolute.

    Raises:
        FileNotFoundError: if the program does not exist. Popen raises it at once; without this
            check the launcher would only report exit code 127.
    """
    program = cmd[0]
    if os.path.dirname(program):
        found = os.path.join(cwd or os.getcwd(), program)  # an absolute program stays as is
        found = found if os.path.isfile(found) else None
    else:
        found = shutil.which(program, path=os.pathsep.join(os.get_exec_path(env)))
    if found is None:
        raise FileNotFoundError(errno.ENOENT, "No such file or directory", program)
    return [os.path.abspath(found), *cmd[1:]]


def wait_unreaped(pid: int, timeout: float) -> bool:
    """Wait until our child `pid` ends, without reaping it (its zombie keeps its group id taken).

    Args:
        pid (int): a child process of this process.
        timeout (float): seconds.

    Returns:
        bool: True if it ended, False if the time ran out first.
    """
    deadline, delay = time.monotonic() + timeout, 0.0005
    while True:
        try:
            if os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                return True
        except ChildProcessError:
            return True  # already reaped: it ended
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(delay, remaining))
        delay = min(2 * delay, POLL_MAX)  # quick for short commands, cheap for long ones


def kill_group(pid: int) -> bool:
    """SIGKILL the process group led by `pid` (the launcher, not reaped yet), with a guard.

    The guard: the group must be pid's own (the launcher made it with setsid, so pgid == pid)
    and must not be ours (os.getpgid(0)); otherwise nothing but pid itself is killed, and never
    this process.

    Args:
        pid (int): the launcher's process id.

    Returns:
        bool: True if the group was signalled, False if the guard refused or nothing was left.
    """
    if pid == os.getpid():
        return False
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return False
    if pgid != pid or pgid == os.getpgid(0):
        try:
            os.kill(pid, signal.SIGKILL)  # only that process: its group is shared with others
        except ProcessLookupError:
            pass
        return False
    try:
        # One SIGKILL reaches every member, children forked at the same moment included (Linux
        # does not let fork() finish while a group-wide fatal signal is pending).
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def signal_name(number: int) -> str:
    """A signal's name, e.g. 15 -> "SIGTERM" ("signal 99" if unknown)."""
    try:
        return signal.Signals(number).name
    except ValueError:
        return f"signal {number}"


def read_status(path: Path) -> dict | None:
    """How the launcher says the command ended.

    The file is in the sandbox's reach, so it is for diagnosis only (never part of a reward).

    Args:
        path (Path): the status file.

    Returns:
        dict | None: {"exit": code} or {"signal": number}; None if missing or malformed.
    """
    try:
        fate = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(fate, dict) and len(fate) == 1:
        (key, value), = fate.items()
        if key in ("exit", "signal") and isinstance(value, int):
            return fate
    return None


def outcome_of(ended: bool, fate: dict | None, launcher_code: int, timeout: float, seconds: float) -> Outcome:
    """Turn what run() observed into an Outcome with a reason.

    Args:
        ended (bool): the launcher ended before the time limit.
        fate (dict | None): read_status.
        launcher_code (int): the launcher's own exit code (negative: killed by that signal).
        timeout (float): the time limit, for the reason.
        seconds (float): wall-clock time.

    Returns:
        Outcome: see the class.
    """
    if not ended:
        return Outcome(None, True, f"time limit reached ({timeout:g} s): every process of the sandbox was killed",
                       seconds)
    if fate is None:
        if launcher_code < 0:
            return Outcome(None, False, f"the sandbox's launcher was killed by {signal_name(-launcher_code)} before "
                                        "the command ended: the code under test signalled its parent or its own "
                                        "process group", seconds)
        return Outcome(None, False, f"the sandbox's launcher ended (exit code {launcher_code}) without "
                                    "reporting how the command ended", seconds)
    if "signal" in fate:
        return Outcome(-fate["signal"], False, f"the command was killed by {signal_name(fate['signal'])}", seconds)
    return Outcome(fate["exit"], False, None, seconds)


def run(cmd: list[str], cwd: Path | None, env: dict[str, str] | None, timeout: float, output: Path,
        limits: Limits | None = None, errors: Path | None = None) -> Outcome:
    """Run a command with its output in a file and a wall-clock limit, and kill all it started.

    Args:
        cmd (list[str]): the command.
        cwd (Path | None): its working directory (None = ours).
        env (dict[str, str] | None): its environment (None = ours).
        timeout (float): seconds before every process of the sandbox is killed.
        output (Path): file receiving stdout, and stderr unless `errors` is given. Its folder
            also receives the launcher's status file (<output>.status, removed afterwards).
        limits (Limits | None): resource limits; None = LIMITS, read at each call (tests change
            it); NO_LIMITS for tools.
        errors (Path | None): a separate file for stderr.

    Returns:
        Outcome: exit code, timed out, reason, seconds.

    Raises:
        FileNotFoundError: if the program does not exist.

    Example:
        >>> run([sys.executable, "-c", "while True: pass"], None, None, 2, Path("out.txt"))
        Outcome(returncode=None, timed_out=True, reason='time limit reached (2 s): ...', seconds=2.0)
    """
    t0 = time.monotonic()
    limits = LIMITS if limits is None else limits
    cmd = resolve(cmd, cwd, env)
    with output.open("wb") as out, (errors.open("wb") if errors else nullcontext()) as err:
        # Output to files, not pipes: a process the command leaves behind would keep a pipe open,
        # and reading it would wait for that process.
        stderr = err if errors else subprocess.STDOUT
        if not POSIX:  # Windows (the tests only): the command itself; only it is killed
            proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=stderr)
            try:
                code = proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                return outcome_of(False, None, -9, timeout, round(time.monotonic() - t0, 3))
            return Outcome(code, False, None, round(time.monotonic() - t0, 3))
        status = output.with_name(output.name + ".status")
        status.unlink(missing_ok=True)
        spec = json.dumps({"status": str(status), "rlimits": limits.rlimits()})
        # -I: the launcher ignores PYTHONPATH (the sandbox's env points into the repo copy) and
        # the current folder, so no file of the repo can stand in for os or json; -S: faster.
        proc = subprocess.Popen([sys.executable, "-I", "-S", str(LAUNCHER), spec, *cmd], cwd=cwd, env=env,
                                stdin=subprocess.DEVNULL, stdout=out, stderr=stderr, start_new_session=True)
        ended = False
        try:
            ended = wait_unreaped(proc.pid, timeout)
        finally:
            kill_group(proc.pid)  # in every case: what the command started must not keep running
            proc.wait()           # reap the launcher only now: its group id stayed ours until here
    fate = read_status(status)
    status.unlink(missing_ok=True)
    return outcome_of(ended, fate, proc.returncode, timeout, round(time.monotonic() - t0, 3))


def text_of(path: Path) -> str:
    """A captured output as text: UTF-8, invalid bytes replaced, line ends turned into "\\n".

    Args:
        path (Path): the file.

    Returns:
        str: what subprocess.run(text=True, encoding="utf-8", errors="replace") would return.
    """
    return io.TextIOWrapper(io.BytesIO(path.read_bytes()), encoding="utf-8", errors="replace").read()


def run_captured(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None, timeout: float = 600,
                 limits: Limits | None = None) -> subprocess.CompletedProcess:
    """run() for a command whose output is wanted as text: a drop-in for subprocess.run.

    Same as subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
    errors="replace", timeout=timeout), except that it goes through the launcher: new session,
    limits, the whole group killed at the end.

    Args:
        cmd (list[str]): the command.
        cwd (Path | None): its working directory.
        env (dict[str, str] | None): its environment (None = ours).
        timeout (float): seconds before everything is killed.
        limits (Limits | None): as in run (None = LIMITS).

    Returns:
        subprocess.CompletedProcess: returncode (-9 if the launcher was killed first: the
        command was killed with it), stdout and stderr as text.

    Raises:
        subprocess.TimeoutExpired: at the time limit, after everything was killed.
        FileNotFoundError: if the program does not exist.
    """
    with tempfile.TemporaryDirectory(prefix="sandbox-", ignore_cleanup_errors=True) as folder:
        out, err = Path(folder) / "stdout", Path(folder) / "stderr"
        outcome = run(cmd, cwd, env, timeout, out, limits, errors=err)
        stdout, stderr = text_of(out), text_of(err)
    if outcome.timed_out:
        raise subprocess.TimeoutExpired(cmd, timeout, output=stdout, stderr=stderr)
    return subprocess.CompletedProcess(cmd, -9 if outcome.returncode is None else outcome.returncode, stdout, stderr)


if __name__ == "__main__":
    launch(sys.argv[1:])
