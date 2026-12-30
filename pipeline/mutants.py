"""Q3: mutation score restricted to the hole: how much of the hidden code do the tests really check?

A mutant is the task's target with ONE small change inside the hole (`<` becomes `>=`, `+`
becomes `-`, a statement becomes `pass`, ...). A mutant is "killed" when the tests fail on it.
Mutants the tests let through ("survivors") show what the tests do not check: an answer that
gets that part wrong still earns the full reward.

  mutants(task, max_n=20) -> [(operator, body)]     up to max_n mutants of the hole
  quality(task)           -> {n, k_cov, Q_raw, survivors, error}
  quality(task, full_suite=True)
                          -> the same plus k_full and Q_rel (an audit: much slower)

  Q_raw = k_cov / n        share of the mutants the task's covering tests kill (the reward's view)
  Q_rel = k_cov / k_full   the same, among the mutants the repo's WHOLE stable suite can kill.

Q_rel is off by default. The covering tests are, by construction (B3), every stable test that
executes a line of the hole; a test that never executes the hole cannot see a change inside it,
so the whole suite kills almost exactly the same mutants (k_full ~ k_cov). Measured: Q_rel was
1.0 on 27 of 28 real tasks. The full-suite runs were the most expensive part of quality() and
told almost nothing; full_suite=True (--full-suite) keeps them for audits.

The operators, applied only to code inside the hole:

  arith_swap    + <-> -, * <-> /, // -> /, % -> *, ** -> *, and the same for += -= *= /= ...
  compare_flip  the negation: == <-> !=, < <-> >=, > <-> <=, in <-> not in, is <-> is not
  bool_swap     and <-> or
  remove_not    not x -> x
  constant      n -> n+1 (0 <-> 1), True <-> False, "" <-> "x" (any other string -> "")
  return_none   return <value> -> return None
  delete_stmt   one statement -> pass

Each mutation is a text edit at the exact position of the node (the rest of the file is kept
byte for byte), and each mutant must compile and differ from the target.

Run it from the folder that holds data/ and work/ (in WSL: ~/repos_for_training):

  python3 mutants.py                       # one task per repo: Q_raw, survivors
  python3 mutants.py --per-repo 2 --workers 8 --max-n 20
  python3 mutants.py --full-suite          # also k_full and Q_rel (audit)
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import math
import re
import statistics
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import extract
import reward
from corpus import read_jsonl
from extract import DATA, Task
from holes import first_line, is_elif, is_trivial, leading_whitespace, parse, split_lines, starts_its_line
from probes import compiles

OPERATORS = ("arith_swap", "compare_flip", "bool_swap", "remove_not", "constant", "return_none", "delete_stmt")
MAX_MUTANTS = 20
MIN_TIMEOUT = 60      # seconds: the smallest wall-clock limit of a mutant run
TIMEOUT_FACTOR = 5    # limit = max(MIN_TIMEOUT, TIMEOUT_FACTOR * the original run time)

ARITH_SWAP = {"+": "-", "-": "+", "*": "/", "/": "*", "//": "/", "%": "*", "**": "*",
              "+=": "-=", "-=": "+=", "*=": "/=", "/=": "*=", "//=": "/=", "%=": "*=", "**=": "*="}
COMPARE_FLIP = {"==": "!=", "!=": "==", "<": ">=", ">=": "<", ">": "<=", "<=": ">",
                "in": "not in", "not in": "in", "is": "is not", "is not": "is"}
BOOL_SWAP = {"and": "or", "or": "and"}

# Tokens, longest first, matched at the first position that is not skippable.
ARITH_TOKEN = re.compile(r"\*\*=|//=|\*\*|//|[-+*/%@]=?")
COMPARE_TOKEN = re.compile(r"==|!=|<=|>=|<|>|not\s+in\b|is\s+not\b|in\b|is\b")
BOOL_TOKEN = re.compile(r"and\b|or\b")
NOT_TOKEN = re.compile(r"not\b[ \t]*")
# What may stand between two operands and their operator: spaces, line breaks, backslash
# continuations, the parentheses around an operand, and comments.
SKIPPABLE = re.compile(r"(?:[ \t\f\r\n\\()]|#[^\r\n]*)+")


# ---------------------------------------------------------------- positions and edits


@dataclass(frozen=True)
class Edit:
    """Replace text[start:end] by `text`, offsets in characters of the whole file."""
    start: int
    end: int
    text: str


class Offsets:
    """Turn ast positions (line, UTF-8 byte column) into character offsets in the file."""

    def __init__(self, source: str) -> None:
        """Index the lines of source (split like ast numbers them: \\n, \\r\\n, \\r only).

        Args:
            source (str): the whole file.
        """
        self.lines = split_lines(source)
        self.starts = [0]
        for line in self.lines:
            self.starts.append(self.starts[-1] + len(line))

    def at(self, lineno: int, col: int) -> int:
        """The character offset of (lineno, col).

        Args:
            lineno (int): 1-based line.
            col (int): ast column, in UTF-8 BYTES from the start of the line.

        Returns:
            int: offset in characters from the start of the file.
        """
        line = self.lines[lineno - 1]
        if not line.isascii():  # "e" with an accent is 2 bytes but 1 character
            col = len(line.encode("utf-8")[:col].decode("utf-8", errors="ignore"))
        return self.starts[lineno - 1] + col

    def span(self, node: ast.AST) -> tuple[int, int]:
        """The character span of a node (without the parentheses around it)."""
        return self.at(node.lineno, node.col_offset), self.at(node.end_lineno, node.end_col_offset)


def find_token(text: str, start: int, end: int, pattern: re.Pattern) -> tuple[int, int, str] | None:
    """Find the operator between two operands: the first non-skippable text of text[start:end].

    Args:
        text (str): the file.
        start (int): end of the left operand.
        end (int): start of the right operand.
        pattern (re.Pattern): the operator tokens to accept.

    Returns:
        tuple[int, int, str] | None: (start, end, token with whitespace normalized: "not in");
        None if what comes first is not one of the tokens.

    Example:
        In "(a)  +  (b)", between the end of `a` and the start of `b`, the token is "+": the ")"
        and the spaces before it, and the "(" after it, are skipped.
    """
    skipped = SKIPPABLE.match(text, start, end)
    found = pattern.match(text, skipped.end() if skipped else start, end)
    return (found.start(), found.end(), " ".join(found.group().split())) if found else None


def frozen_nodes(tree: ast.AST) -> set[int]:
    """ids of the nodes no mutation may touch: annotations, f-strings, bare constant statements.

    Annotations do nothing at run time (a mutant there would always survive: an equivalent
    mutant); f-string parts have positions that differ between Python versions; a docstring or
    bare `...` is not code.

    Args:
        tree (ast.AST): the parsed file.

    Returns:
        set[int]: id() of every node inside those subtrees.
    """
    roots: list[ast.AST | None] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            a = node.args
            roots += [node.returns, *(x.annotation for x in a.posonlyargs + a.args + a.kwonlyargs),
                      *(x.annotation for x in (a.vararg, a.kwarg) if x is not None)]
        elif isinstance(node, ast.AnnAssign):
            roots.append(node.annotation)
        elif isinstance(node, ast.JoinedStr):
            roots.append(node)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            roots.append(node.value)
    return {id(n) for root in roots if root is not None for n in ast.walk(root)}


def new_constant(value: object) -> str | None:
    """The literal a constant becomes, or None if constants of that type are not mutated.

    Args:
        value (object): the constant's value.

    Returns:
        str | None: source text: 0 -> "1", 1 -> "0", n -> n+1, True <-> False, "" -> '"x"',
        any other string -> '""' (bytes alike), floats like ints.
    """
    if isinstance(value, bool):  # before int: True is an int too
        return "False" if value else "True"
    if isinstance(value, int):
        return "1" if value == 0 else "0" if value == 1 else str(value + 1)
    if isinstance(value, float):
        new = 1.0 if value == 0 else 0.0 if value == 1 else value + 1
        return repr(new) if math.isfinite(new) else None
    if isinstance(value, str):
        return '""' if value else '"x"'
    if isinstance(value, bytes):
        return 'b""' if value else 'b"x"'
    return None  # None, Ellipsis, complex


def ends_its_line(source: str, offset: int) -> bool:
    """Whether only spaces, a comment and the line break follow `offset` on its line."""
    rest = re.match(r"[^\r\n]*", source[offset:]).group()
    return rest.strip() == "" or rest.lstrip().startswith("#")


def candidate_edits(source: str, start: int, end: int) -> list[tuple[str, Edit]]:
    """Every mutation of the code on lines start..end, as (operator, edit), in tree order.

    Args:
        source (str): the whole file (with the real code in the hole).
        start (int): first line of the hole.
        end (int): last line of the hole.

    Returns:
        list[tuple[str, Edit]]: the edits; each lies inside the hole.
    """
    tree = parse(source)
    off = Offsets(source)
    lo, hi = off.starts[start - 1], off.starts[end]  # the hole, in characters
    frozen = frozen_nodes(tree)
    edits: list[tuple[str, Edit]] = []

    def token_edit(operator: str, left: ast.AST, right: ast.AST, pattern: re.Pattern, table: dict) -> None:
        """Swap the operator token between two operands, if it is one of the table's."""
        found = find_token(source, off.span(left)[1], off.span(right)[0], pattern)
        if found and found[2] in table:
            edits.append((operator, Edit(found[0], found[1], table[found[2]])))

    for node in ast.walk(tree):
        if id(node) in frozen or getattr(node, "end_lineno", None) is None:
            continue  # frozen, or a node without a position (operators, arguments, ...)
        first = first_line(node) if isinstance(node, ast.stmt) else node.lineno
        if first < start or node.end_lineno > end:
            continue  # not entirely inside the hole
        if isinstance(node, ast.BinOp):
            token_edit("arith_swap", node.left, node.right, ARITH_TOKEN, ARITH_SWAP)
        elif isinstance(node, ast.AugAssign):
            token_edit("arith_swap", node.target, node.value, ARITH_TOKEN, ARITH_SWAP)
        elif isinstance(node, ast.Compare):
            operands = [node.left, *node.comparators]
            for left, right in zip(operands, operands[1:]):  # a < b <= c: one mutant per operator
                token_edit("compare_flip", left, right, COMPARE_TOKEN, COMPARE_FLIP)
        elif isinstance(node, ast.BoolOp):
            for left, right in zip(node.values, node.values[1:]):
                token_edit("bool_swap", left, right, BOOL_TOKEN, BOOL_SWAP)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            begin = off.span(node)[0]
            if found := NOT_TOKEN.match(source, begin):  # remove "not" and the spaces after it
                edits.append(("remove_not", Edit(begin, found.end(), "")))
        elif isinstance(node, ast.Constant):
            if (literal := new_constant(node.value)) is not None:
                edits.append(("constant", Edit(*off.span(node), literal)))
        if isinstance(node, ast.Return) and node.value is not None and not (
                isinstance(node.value, ast.Constant) and node.value.value is None):
            edits.append(("return_none", Edit(*off.span(node.value), "None")))
        if (isinstance(node, ast.stmt) and not is_trivial(node) and not is_elif(node, off.lines)
                and starts_its_line(node, off.lines) and ends_its_line(source, off.span(node)[1])):
            # Whole lines: from the start of the statement's first line to the end of its last
            # line, replaced by `pass` at the same indentation, keeping the last line break.
            last = off.lines[node.end_lineno - 1]
            ending = last[len(last.rstrip("\r\n")):]
            pass_line = leading_whitespace(off.lines[first - 1]) + "pass" + ending
            edits.append(("delete_stmt", Edit(off.starts[first - 1], off.starts[node.end_lineno], pass_line)))
    return [(op, e) for op, e in edits if lo <= e.start <= e.end <= hi]


# ---------------------------------------------------------------- mutants


def sample_key(operator: str, body: str) -> str:
    """The sha256 that orders mutants within an operator (a fixed pseudo-random order)."""
    return hashlib.sha256(f"{operator}\n{body}".encode("utf-8")).hexdigest()


def round_robin(groups: dict[str, list[str]], max_n: int,
                valid: Callable[[str], bool] = lambda body: True) -> list[tuple[str, str]]:
    """Take valid mutants operator by operator, in OPERATORS order, until max_n.

    Without it, a hole with fifteen string constants and one comparison would get a sample of
    mostly constant mutants; Q_raw would then mostly measure whether the tests check strings.
    `valid` is only called on the bodies actually considered, so an expensive check (compiling
    the whole file) runs about max_n times, not once per candidate.

    Args:
        groups (dict[str, list[str]]): operator -> bodies, each list in sample_key order.
        max_n (int): how many to take.
        valid (Callable[[str], bool]): a body is skipped if this returns False.

    Returns:
        list[tuple[str, str]]: (operator, body) pairs: each operator's 1st valid body, then each
        one's 2nd, and so on.
    """
    # The first iterable of a generator expression is evaluated at once: groups[op] is bound here.
    streams = {op: (body for body in groups[op] if valid(body)) for op in OPERATORS if op in groups}
    taken: list[tuple[str, str]] = []
    while streams and len(taken) < max_n:
        for op in list(streams):
            body = next(streams[op], None)
            if body is None:
                del streams[op]  # this operator has no valid mutant left
            elif len(taken) < max_n:
                taken.append((op, body))
    return taken


def mutants_for(prefix: str, target: str, suffix: str, start: int, end: int, max_n: int = MAX_MUTANTS,
                filename: str = "<task>") -> list[tuple[str, str]]:
    """The mutants of a hole, from the file's parts (pure: no file is read).

    Args:
        prefix (str): the file before the hole.
        target (str): the hole's real code.
        suffix (str): the file after the hole.
        start (int): first line of the hole, 1-based.
        end (int): last line of the hole.
        max_n (int): the most mutants to return.
        filename (str): for compile's messages.

    Returns:
        list[tuple[str, str]]: (operator, body): bodies that compile in the file, differ from the
        target and from each other, are not B4's `pass` stub, sampled round-robin.
    """
    groups: dict[str, list[str]] = {}
    seen = {target}
    for operator, edit in candidate_edits(prefix + target + suffix, start, end):
        rel = edit.start - len(prefix), edit.end - len(prefix)  # the edit, in the target
        body = target[:rel[0]] + edit.text + target[rel[1]:]
        if body in seen or body.strip() == "pass":  # a duplicate, or B4's stub (known to fail)
            continue
        seen.add(body)
        groups.setdefault(operator, []).append(body)
    for operator, bodies in groups.items():
        bodies.sort(key=lambda body, op=operator: sample_key(op, body))
    return round_robin(groups, max_n, lambda body: compiles(prefix + body + suffix, filename))


def mutants(task: Task, max_n: int = MAX_MUTANTS) -> list[tuple[str, str]]:
    """The mutants of a task (reads its file in work/repos, never writes).

    Args:
        task (Task): the task.
        max_n (int): the most mutants to return.

    Returns:
        list[tuple[str, str]]: (operator, body), see mutants_for.

    Raises:
        RuntimeError: if the checkout no longer matches the task.
    """
    prefix, target, suffix = extract.load_parts(task)
    return mutants_for(prefix, target, suffix, task.body_start, task.body_end, max_n, task.file_path)


# ---------------------------------------------------------------- quality


_ORIGINAL_FULL: dict[str, float] = {}  # repo -> reward of the original code on its full suite
_ORIGINAL_LOCK = threading.Lock()


def original_passes_full_suite(task: Task, full: list[str], timeout: float,
                               cache: reward.RewardCache | None) -> bool:
    """Whether the original code passes the repo's whole stable suite in the sandbox.

    Every task of a repo puts its target back in its own hole: the same files, the same result.
    So it is computed once per repo and process.

    Args:
        task (Task): any task of the repo.
        full (list[str]): the stable suite.
        timeout (float): wall-clock seconds.
        cache (reward.RewardCache | None): as in reward.score.

    Returns:
        bool: True if the reward is 1.0.
    """
    with _ORIGINAL_LOCK:
        known = _ORIGINAL_FULL.get(task.repo)
    if known is None:
        known = reward.score(task, task.target, full, timeout=timeout, cache=cache)[0]
        with _ORIGINAL_LOCK:
            _ORIGINAL_FULL[task.repo] = known
    return known == 1.0


@dataclass(frozen=True)
class Measurement:
    """Everything quality() measured on one task.

    Attributes:
        mutants (list[tuple[str, str]]): (operator, body) of every mutant.
        killed_cov (list[bool]): killed by the covering tests, per mutant.
        killed_full (list[bool | None]): killed by the whole stable suite; None where not run
            (already killed by the covering tests, which the full suite contains), not valid,
            or everywhere when the full suite was not requested.
        error (str | None): why the measurement is partial or impossible, else None.
        full_suite (bool): whether the survivors were run on the full suite (k_full measured).
    """
    mutants: list[tuple[str, str]]
    killed_cov: list[bool]
    killed_full: list[bool | None]
    error: str | None
    full_suite: bool = False


def killed(result: tuple[float, dict]) -> bool:
    """Whether a mutant run killed the mutant (reward 0). A timeout counts as a kill.

    Raises:
        RuntimeError: on an isolation error: the run says nothing about the mutant.
    """
    value, info = result
    if info["error"]:
        raise RuntimeError(info["error"])
    return value == 0.0


def measure(task: Task, max_n: int = MAX_MUTANTS, workers: int = 1, cov_timeout: float | None = None,
            full_timeout: float | None = None, cache: reward.RewardCache | None = reward.CACHE,
            full_suite: bool = False) -> Measurement:
    """Run the mutants of a task on its covering tests (and, on request, the survivors on the full suite).

    The full suite contains the covering tests, so a mutant they kill is killed by it too: only
    the survivors are run again (the full suite is the expensive run).

    Args:
        task (Task): the task.
        max_n (int): the most mutants.
        workers (int): pytest runs at the same time.
        cov_timeout (float | None): seconds per covering run; None = max(MIN_TIMEOUT,
            TIMEOUT_FACTOR * task.tests_runtime_s).
        full_timeout (float | None): seconds per full-suite run; None = from the repo's
            test_runtime_s (data/repos.jsonl) the same way.
        cache (reward.RewardCache | None): as in reward.score.
        full_suite (bool): also run the survivors on the whole stable suite (for k_full and
            Q_rel; see the module docstring for why it is off by default).

    Returns:
        Measurement: per-mutant results.
    """
    cov_timeout = cov_timeout or max(MIN_TIMEOUT, TIMEOUT_FACTOR * task.tests_runtime_s)
    found = mutants(task, max_n)
    # A kill means something only if the original passes: check it in the same sandbox.
    if reward.score(task, task.target, timeout=cov_timeout, cache=cache)[0] != 1.0:
        return Measurement(found, [], [], "the original code fails its covering tests in the sandbox", full_suite)
    results = reward.score_many([(task, body, None) for _, body in found], timeout=cov_timeout,
                                workers=workers, cache=cache)
    killed_cov = [killed(r) for r in results]
    killed_full: list[bool | None] = [None] * len(found)
    survivors = [i for i, k in enumerate(killed_cov) if not k]
    if survivors and full_suite:
        full = sorted(extract.load_stable_tests(extract.repo_paths(task.repo)))
        full_timeout = full_timeout or max(MIN_TIMEOUT, TIMEOUT_FACTOR * extract.load_record(task.repo).test_runtime_s)
        if not original_passes_full_suite(task, full, full_timeout, cache):
            return Measurement(found, killed_cov, killed_full,
                               "the original code fails the full stable suite in the sandbox: k_full unknown", True)
        full_results = reward.score_many([(task, found[i][1], full) for i in survivors], timeout=full_timeout,
                                         workers=workers, cache=cache)
        for i, result in zip(survivors, full_results):
            killed_full[i] = killed(result)
    return Measurement(found, killed_cov, killed_full, None, full_suite)


def summarize(m: Measurement) -> dict:
    """The quality record of a measurement.

    Args:
        m (Measurement): the measurement.

    Returns:
        dict: n, k_cov, Q_raw, survivors (operator names of the mutants the covering tests did
        not kill, in mutant order), error; plus k_full and Q_rel only if the full suite was run
        (m.full_suite). Values that could not be measured are None.
    """
    n = len(m.mutants)
    if not m.killed_cov:  # nothing measured (the original failed), or no mutant at all
        record = {"n": n, "k_cov": None if m.error else 0, "Q_raw": None, "survivors": [], "error": m.error}
        full = {"k_full": None if m.error else 0, "Q_rel": None}
    else:
        k_cov = sum(m.killed_cov)
        record = {"n": n, "k_cov": k_cov, "Q_raw": round(k_cov / n, 4),
                  "survivors": [op for (op, _), k in zip(m.mutants, m.killed_cov) if not k], "error": m.error}
        # Killed by the covering tests => killed by the full suite; the others were run on it.
        k_full = None if m.error else k_cov + sum(1 for k in m.killed_full if k)
        full = {"k_full": k_full, "Q_rel": round(k_cov / k_full, 4) if k_full else None}
    if not m.full_suite:
        return record
    # The audit layout: the full-suite numbers next to their covering-test twins.
    return {"n": record["n"], "k_cov": record["k_cov"], "k_full": full["k_full"], "Q_raw": record["Q_raw"],
            "Q_rel": full["Q_rel"], "survivors": record["survivors"], "error": record["error"]}


def quality(task: Task, max_n: int = MAX_MUTANTS, workers: int = 1, cov_timeout: float | None = None,
            full_timeout: float | None = None, cache: reward.RewardCache | None = reward.CACHE,
            full_suite: bool = False) -> dict:
    """The mutation quality of a task's tests, restricted to the hole.

    Args:
        task (Task): the task.
        max_n (int): the most mutants.
        workers (int): pytest runs at the same time.
        cov_timeout (float | None): see measure.
        full_timeout (float | None): see measure.
        cache (reward.RewardCache | None): as in reward.score.
        full_suite (bool): also measure k_full and Q_rel (see measure).

    Returns:
        dict: {"n", "k_cov", "Q_raw", "survivors", "error"}, plus "k_full" and "Q_rel" with
        full_suite; see summarize.

    Example:
        The toy task `mean`: 7 mutants, the covering tests kill 6 (the survivor changes the
        error message, which no test reads): Q_raw 0.8571, survivors ["constant"]; with
        full_suite=True also k_full 6 and Q_rel 1.0.
    """
    return summarize(measure(task, max_n, workers, cov_timeout, full_timeout, cache, full_suite))


# ---------------------------------------------------------------- command line


def first_change(target: str, body: str) -> tuple[str, str]:
    """The first line where a mutant differs from the target, both stripped (for printing)."""
    old, new = split_lines(target), split_lines(body)
    i = next((i for i, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)) - 1)
    return old[i].strip(), new[i].strip()


def main(argv: list[str] | None = None) -> None:
    """Measure the mutation quality of a fixed sample of real tasks and print it.

    Args:
        argv (list[str] | None): the arguments (default: sys.argv[1:]).

    Raises:
        SystemExit: if there is no task.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", default=str(DATA / "tasks.jsonl"))
    p.add_argument("--per-repo", type=int, default=1, help="tasks measured per repo (default 1)")
    p.add_argument("--max-n", type=int, default=MAX_MUTANTS, help=f"mutants per task (default {MAX_MUTANTS})")
    p.add_argument("--workers", type=int, default=4, help="pytest runs at the same time (default 4)")
    p.add_argument("--show", type=int, default=2, help="surviving mutants printed per task (default 2)")
    p.add_argument("--full-suite", action="store_true", help="also run the survivors on the whole suite (Q_rel)")
    args = p.parse_args(argv)

    tasks = reward.pick_tasks([Task.from_dict(r) for r in read_jsonl(Path(args.tasks))], args.per_repo)
    if not tasks:
        sys.exit(f"error: no task in {args.tasks} (run extract.py run first, from this folder)")
    print(f"{len(tasks)} tasks, up to {args.max_n} mutants each, {args.workers} pytest runs at a time", flush=True)
    t0 = time.monotonic()
    q_raw, q_rel, generated, surviving = [], [], Counter(), Counter()
    for i, task in enumerate(tasks, 1):
        m = measure(task, args.max_n, args.workers, full_suite=args.full_suite)
        q = summarize(m)
        generated.update(op for op, _ in m.mutants)
        surviving.update(q["survivors"])
        if q["Q_raw"] is not None:
            q_raw.append(q["Q_raw"])
        if q.get("Q_rel") is not None:  # only with --full-suite
            q_rel.append(q["Q_rel"])
        numbers = (f"n {q['n']}  k_cov {q['k_cov']}  k_full {q['k_full']}  Q_raw {q['Q_raw']}  Q_rel {q['Q_rel']}"
                   if args.full_suite else f"n {q['n']}  k_cov {q['k_cov']}  Q_raw {q['Q_raw']}")
        print(f"[{i:>3}/{len(tasks)}] {task.task_id}\n        {numbers}  survivors {dict(Counter(q['survivors']))}",
              flush=True)
        if q["error"]:
            print(f"        error: {q['error']}")
        alive = [(op, body) for (op, body), k in zip(m.mutants, m.killed_cov) if not k]
        for op, body in alive[:args.show]:
            old, new = first_change(task.target, body)
            print(f"        survives {op}: {old!r} -> {new!r}")
    print(f"\n{'operator':<14} {'mutants':>8} {'survived':>9}")
    for op in OPERATORS:
        print(f"{op:<14} {generated[op]:>8} {surviving[op]:>9}")
    for name, values in (("Q_raw", q_raw), ("Q_rel", q_rel)):
        if values:
            print(f"{name}: median {statistics.median(values):.2f}, min {min(values):.2f}, max {max(values):.2f} "
                  f"over {len(values)} tasks")
    print(f"in {time.monotonic() - t0:.0f}s")


if __name__ == "__main__":
    main()
