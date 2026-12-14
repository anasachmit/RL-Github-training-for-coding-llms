"""Turn a Python source file into "fill in the missing code" holes.

A *hole* is a contiguous run of whole lines of a source file (for example a function body).
The model sees the text before the hole (prefix) and after it (suffix), and must write the
missing lines (target). Everything in this module is pure: no file I/O, no subprocess, so it
can be tested offline on thousands of files.

Vocabulary:
  source   the full text of one .py file, exactly as stored on disk (\\r\\n, tabs and all)
  Hole     where the gap is: first and last line (1-based, inclusive) plus metadata
  strategy a pure function source -> list[Hole] that decides where the gaps go
  split    cuts a source into (prefix, target, suffix) around one Hole
"""

from __future__ import annotations

import ast
import hashlib
import io
import itertools
import re
import tokenize
import warnings
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass

# A line is "any characters except a line break, then the line break". Python's parser counts
# ONLY \r\n, \r and \n as line breaks. str.splitlines() also breaks on \f, \v, \x1c-\x1e, \x85,
# \u2028 and \u2029, which would shift every line number after such a character, so we use our
# own pattern. \r\n is listed before \r so that a Windows line ending stays ONE line ending.
# The second alternative catches a last line that has no line break at the end of the file.
_LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+\Z")

# Characters Python accepts as indentation. \f (form feed) is legal at the start of a line.
_INDENT_CHARS = " \t\f"
_LEADING_WS = re.compile(f"[{_INDENT_CHARS}]*")
# A line that starts (after indentation) with the keyword `elif`. \b: not `elif_count = 1`.
_ELIF = re.compile(f"[{_INDENT_CHARS}]*elif\\b")

_FUNCTION_NODES = (ast.FunctionDef, ast.AsyncFunctionDef)
# Compound statements a "block" hole covers (spec A5: if/for/while/try/with). TryStar is
# `try ... except*` (Python 3.11+). Match is left out on purpose: not in the spec.
_BLOCK_NODES = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.TryStar, ast.With, ast.AsyncWith)


@dataclass(frozen=True, order=True)
class Hole:
    """Where the gap is in one source file.

    Frozen (immutable) so a hole cannot be changed by accident after it was checked, and so
    holes can be compared, sorted and put in sets (useful for the determinism check).
    order=True sorts holes by (start, end, ...), i.e. in file order.

    Attributes:
        start (int): first line of the hole, 1-based, like ast's `lineno`.
        end (int): last line of the hole, 1-based and INCLUSIVE, like ast's `end_lineno`.
        indent (str): leading whitespace of the hole's first line, e.g. "    " or "\\t".
            Used to build the lazy stub `indent + "pass\\n"` that must still parse.
        kind (str): name of the strategy that produced the hole, e.g. "function_body".
        qualname (str): dotted name of the enclosing definition, e.g. "Stack.push" or "mean".

    Raises:
        ValueError: if start < 1, end < start, or indent contains non-indentation characters.
    """

    start: int
    end: int
    indent: str
    kind: str
    qualname: str

    def __post_init__(self) -> None:
        # Fail when the hole is created, not later deep inside split() or a subprocess.
        if self.start < 1:
            raise ValueError(f"start must be >= 1 (lines are 1-based), got {self.start}")
        if self.end < self.start:
            raise ValueError(f"end ({self.end}) must be >= start ({self.start})")
        if self.indent.strip(_INDENT_CHARS):
            raise ValueError(f"indent must be whitespace only, got {self.indent!r}")

    def to_dict(self) -> dict:
        """Return the hole as a plain dict, ready for json.dumps.

        Returns:
            dict: {"start": int, "end": int, "indent": str, "kind": str, "qualname": str}.
        """
        return asdict(self)


@dataclass(frozen=True)
class Skip:
    """A definition a strategy looked at but did not turn into a hole, and why.

    Not needed to build tasks, but it answers "why is this function missing?" when debugging
    (extract.py writes these to data/debug/).

    Attributes:
        qualname (str): dotted name of the definition, e.g. "Stack.push".
        line (int): line of its `def` keyword, 1-based.
        reason (str): short fixed text, e.g. "one-liner" or "trivial body".
    """

    qualname: str
    line: int
    reason: str


# A strategy reads a source and returns the holes it wants, in file order. Pure: same input,
# same output, no I/O. Typed here so every strategy has the same shape.
Strategy = Callable[[str], list[Hole]]

# Registry name -> strategy. Tests are parametrized over it, so a strategy added here is tested
# automatically. Filled in step A2 onwards.
STRATEGIES: dict[str, Strategy] = {}


def split_lines(source: str) -> list[str]:
    """Split a source into lines, keeping each line's own line break.

    Joining the result gives back the source exactly: "".join(split_lines(s)) == s.
    Line i of the file (1-based, as in ast) is split_lines(s)[i - 1].

    Args:
        source (str): full text of a file, with its original line endings.

    Returns:
        list[str]: the lines, each ending with "\\n", "\\r\\n" or "\\r", except possibly the
            last one (a file that does not end with a line break). [] for an empty source.
    """
    return _LINE.findall(source)


def split(source: str, hole: Hole) -> tuple[str, str, str]:
    """Cut a source into (prefix, target, suffix) around a hole.

    prefix = lines 1 .. start-1, target = lines start .. end, suffix = lines end+1 .. last.
    Line breaks stay attached to their line, so prefix + target + suffix == source exactly.

    Args:
        source (str): full text of the file, with its original line endings.
        hole (Hole): the gap; hole.end must not be past the last line.

    Returns:
        tuple[str, str, str]: (prefix, target, suffix). prefix or suffix may be "".

    Raises:
        ValueError: if hole.end is greater than the number of lines in source.
    """
    lines = split_lines(source)
    if hole.end > len(lines):
        # Slicing would silently return a shorter target; a hole past the end is a bug upstream.
        raise ValueError(f"hole ends at line {hole.end} but the source has {len(lines)} lines")
    # Line n is lines[n - 1], so lines start..end are lines[start - 1 : end] (end exclusive).
    prefix = "".join(lines[: hole.start - 1])
    target = "".join(lines[hole.start - 1 : hole.end])
    suffix = "".join(lines[hole.end :])
    return prefix, target, suffix


# ---------------------------------------------------------------- decoding and parsing


def decode_source(data: bytes) -> tuple[str, str]:
    """Turn the bytes of a .py file into text exactly as Python reads it, line endings kept.

    Pure (bytes in, text out): the caller reads the file. Writing the text back with the
    returned encoding, `text.encode(encoding)`, gives the original bytes again.

    Args:
        data (bytes): the raw content of a .py file.

    Returns:
        tuple[str, str]: (text, encoding). encoding is what Python itself would use: the PEP 263
            cookie (`# -*- coding: latin-1 -*-`) if there is one, "utf-8-sig" if the file starts
            with a UTF-8 byte order mark (the mark is removed from text, and re-added by
            encoding with "utf-8-sig"), else "utf-8".

    Raises:
        SyntaxError: if the coding cookie names an unknown encoding, a BOM contradicts it, or
            one of the first two lines (which detect_encoding reads itself) is not valid UTF-8
            and there is no cookie.
        UnicodeDecodeError: if bytes after the first two lines are not valid in the encoding.
    """
    # detect_encoding reads at most the first two lines, the only place a cookie may appear.
    encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
    # bytes.decode never translates line endings (unlike open() in text mode), so \r\n stays.
    return data.decode(encoding), encoding


def parse(source: str) -> ast.Module:
    """ast.parse, without SyntaxWarning noise.

    Old code is full of things like "\\d" in non-raw strings, which make ast.parse print a
    SyntaxWarning for every parse. Not our concern (the code is valid), and parsing every hole's
    stub repeats the warning thousands of times, so it is silenced here and only here.

    Args:
        source (str): Python source text.

    Returns:
        ast.Module: the parsed tree.

    Raises:
        SyntaxError: if source is not valid Python for the running interpreter.
        ValueError: on Python 3.11 if source contains null bytes (3.12+ raises SyntaxError).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        return ast.parse(source)


# ---------------------------------------------------------------- AST helpers


def leading_whitespace(line: str) -> str:
    """Return the indentation at the start of a line.

    Args:
        line (str): one line of source, with or without its line break.

    Returns:
        str: the leading spaces, tabs and form feeds; "" if the line starts with code.
    """
    # The pattern can match zero characters, so match() never returns None here.
    return _LEADING_WS.match(line).group()


def is_docstring(stmt: ast.stmt) -> bool:
    """Tell whether a statement is a docstring: a bare string literal used as a statement.

    Only meaningful for the first statement of a body; that is the rule ast.get_docstring uses.

    Args:
        stmt (ast.stmt): a statement node.

    Returns:
        bool: True for e.g. `"Return the mean."`, False for anything else, including
            f-strings (ast.JoinedStr), which Python does not treat as docstrings.
    """
    return (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str))


def first_line(stmt: ast.stmt) -> int:
    """Return the first line a statement occupies, decorators included.

    For a decorated def/class, ast's `lineno` is the line of the `def`/`class` keyword, NOT the
    first decorator (checked on Python 3.12), so a hole starting at `lineno` would leave the
    decorator lines outside and cut the statement in two.

    Args:
        stmt (ast.stmt): a statement node.

    Returns:
        int: 1-based line number of the statement's first line.
    """
    decorators = getattr(stmt, "decorator_list", [])  # only defs and classes have one
    return min([stmt.lineno] + [d.lineno for d in decorators])


def starts_its_line(stmt: ast.stmt, lines: list[str]) -> bool:
    """Tell whether a statement begins its line, with only indentation before it.

    False when something else sits before it on the same line: the def header of a one-liner
    (`def f(): return 1`), or a docstring followed by `;` (`"Doc."; x = 1`). A hole made of
    whole lines cannot contain such a statement without also taking the code before it.

    Args:
        stmt (ast.stmt): a statement node from ast.parse of the source `lines` came from.
        lines (list[str]): split_lines(source).

    Returns:
        bool: True if only whitespace precedes the statement on its first line.
    """
    if getattr(stmt, "decorator_list", None):
        # A decorator line can only start a line (Python does not allow `x = 1; @dec`).
        return True
    line = lines[stmt.lineno - 1]
    # col_offset counts UTF-8 BYTES, len() counts characters. They agree here because
    # indentation is ASCII: if only whitespace precedes the statement, both are equal; if any
    # code precedes it, col_offset is larger whatever the encoding of that code.
    return stmt.col_offset == len(leading_whitespace(line))


def is_trivial(stmt: ast.stmt) -> bool:
    """Tell whether a statement is a placeholder rather than real code.

    Trivial: `pass`, `...`, a bare string (a docstring, or a second string after it, which does
    nothing), `raise NotImplementedError` and `raise NotImplementedError(...)`.
    A body made only of these gives no learnable target (and `pass` IS the lazy stub).
    The ONE definition used by both the strategies and check_invariants, so they cannot disagree.

    Args:
        stmt (ast.stmt): a statement node.

    Returns:
        bool: True if the statement is one of the placeholders above.
    """
    if isinstance(stmt, ast.Pass):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
        return stmt.value.value is Ellipsis or isinstance(stmt.value.value, str)
    if isinstance(stmt, ast.Raise) and stmt.exc is not None:
        exc = stmt.exc.func if isinstance(stmt.exc, ast.Call) else stmt.exc  # with or without ()
        return isinstance(exc, ast.Name) and exc.id == "NotImplementedError"
    return False


def is_abstractmethod(decorator: ast.expr) -> bool:
    """Tell whether a decorator is `@abstractmethod` or `@abc.abstractmethod`.

    Args:
        decorator (ast.expr): one element of a def's decorator_list.

    Returns:
        bool: True for the two spellings above.
    """
    if isinstance(decorator, ast.Name):
        return decorator.id == "abstractmethod"
    return isinstance(decorator, ast.Attribute) and decorator.attr == "abstractmethod"


def is_elif(stmt: ast.stmt, lines: list[str]) -> bool:
    """Tell whether an If node is really the `elif` clause of an enclosing `if`.

    ast has no Elif node: `if a: ... elif b: ...` is stored as an If whose `orelse` holds a
    second If, positioned at the `elif` keyword (checked on Python 3.12). That inner If looks
    like a standalone statement that starts its line, but replacing it with `pass` would turn
    the `elif` branch into a separate statement after the `if`: a different program. Only the
    source text tells the two apart.

    Args:
        stmt (ast.stmt): a statement node.
        lines (list[str]): split_lines of the source the node was parsed from.

    Returns:
        bool: True if stmt is an If whose line starts (after indentation) with the `elif` keyword.
    """
    return isinstance(stmt, ast.If) and _ELIF.match(lines[stmt.lineno - 1]) is not None


def iter_functions(body: list[ast.stmt], prefix: str = "") -> Iterator[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]]:
    """Yield the functions defined directly in a body, and the methods of its classes.

    Recurses into classes (so nested classes give "Outer.Inner.method") but NOT into
    functions: a function nested in another one is part of its parent's body, hence already
    inside the parent's hole.

    Args:
        body (list[ast.stmt]): a module's or a class's body.
        prefix (str): qualname of the enclosing classes, with a trailing dot ("" at top level).

    Yields:
        tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]: (node, qualname), in file order.
    """
    for node in body:
        if isinstance(node, _FUNCTION_NODES):
            yield node, prefix + node.name
        elif isinstance(node, ast.ClassDef):
            yield from iter_functions(node.body, prefix + node.name + ".")


# ---------------------------------------------------------------- strategies: function_body(_no_doc)


def _hole_body(node: ast.FunctionDef | ast.AsyncFunctionDef, include_docstring: bool) -> list[ast.stmt]:
    """Return the statements of a function that go into its hole.

    Args:
        node (ast.FunctionDef | ast.AsyncFunctionDef): the function.
        include_docstring (bool): True for function_body_no_doc (docstring in the hole),
            False for function_body (docstring stays in the prefix).

    Returns:
        list[ast.stmt]: the whole body, or the body without its docstring. May be empty (a
            docstring-only body without include_docstring).
    """
    if include_docstring or not is_docstring(node.body[0]):
        return node.body
    return node.body[1:]


def _function_skip_reason(node: ast.FunctionDef | ast.AsyncFunctionDef, lines: list[str],
                          include_docstring: bool = False) -> str | None:
    """Decide whether a function is unfit for a function_body(_no_doc) hole.

    Args:
        node (ast.FunctionDef | ast.AsyncFunctionDef): the function.
        lines (list[str]): split_lines of the source the node was parsed from.
        include_docstring (bool): whether the docstring is part of the hole (see _hole_body).

    Returns:
        str | None: the reason to skip it, or None if it is fine.
    """
    if any(is_abstractmethod(d) for d in node.decorator_list):
        return "abstractmethod"  # its body is a placeholder by design
    if not starts_its_line(node.body[0], lines):
        return "one-liner"  # body on the def line: no whole line holds only the body
    # Trivial is judged on the code only: a docstring plus `pass` is trivial in both strategies.
    code = node.body[1:] if is_docstring(node.body[0]) else node.body
    if all(is_trivial(s) for s in code):  # all([]) is True: a docstring-only body is trivial
        return "trivial body"
    body = _hole_body(node, include_docstring)
    if not starts_its_line(body[0], lines):
        # `"""Doc."""; x = 1`. Only possible without include_docstring: with it, body[0] is
        # node.body[0], which the one-liner check above already proved starts its line.
        return "statement on the docstring line"
    return None


def scan_function_bodies(source: str, include_docstring: bool = False) -> tuple[list[Hole], list[Skip]]:
    """Find function_body (or function_body_no_doc) holes, and the skipped functions.

    Hole = the body of each module-level function and each method (classes nested in classes
    included). end = node.end_lineno. start depends on include_docstring:
      False ("function_body"): first line of the first statement after the docstring; the
          docstring, and comments between it and that statement, stay in the prefix as the
          specification.
      True ("function_body_no_doc"): first line of the body, docstring included; the model
          only sees the signature (and comments between the def line and the docstring).

    Args:
        source (str): full text of a Python file.
        include_docstring (bool): see above. Default False.

    Returns:
        tuple[list[Hole], list[Skip]]: holes in file order, and the skipped functions.

    Raises:
        SyntaxError: if source is not valid Python for the running interpreter (also raised
            for null bytes on Python >= 3.12; Python 3.11 raises ValueError for those).
    """
    kind = "function_body_no_doc" if include_docstring else "function_body"
    tree = parse(source)
    lines = split_lines(source)
    holes: list[Hole] = []
    skips: list[Skip] = []
    for node, qualname in iter_functions(tree.body):
        reason = _function_skip_reason(node, lines, include_docstring)
        if reason:
            skips.append(Skip(qualname, node.lineno, reason))
            continue
        start = first_line(_hole_body(node, include_docstring)[0])
        holes.append(Hole(start=start, end=node.end_lineno, indent=leading_whitespace(lines[start - 1]),
                          kind=kind, qualname=qualname))
    return sorted(holes), skips  # iter_functions is already in file order; sorting makes it explicit


def function_body(source: str) -> list[Hole]:
    """Strategy "function_body": one hole per function/method body, docstring excluded.

    See scan_function_bodies for the rules; this keeps only the holes so that it matches the
    Strategy signature.

    Args:
        source (str): full text of a Python file.

    Returns:
        list[Hole]: holes in file order.

    Raises:
        SyntaxError: if source is not valid Python (see scan_function_bodies).
    """
    return scan_function_bodies(source)[0]


def function_body_no_doc(source: str) -> list[Hole]:
    """Strategy "function_body_no_doc": like function_body, but the docstring is in the hole.

    The model sees only the signature (name, parameters, annotations, decorators) and must
    write the docstring too. Harder than function_body: the spec is no longer given.

    Args:
        source (str): full text of a Python file.

    Returns:
        list[Hole]: holes in file order.

    Raises:
        SyntaxError: if source is not valid Python (see scan_function_bodies).
    """
    return scan_function_bodies(source, include_docstring=True)[0]


# ---------------------------------------------------------------- strategy: block


def block(source: str) -> list[Hole]:
    """Strategy "block": one hole per if/for/while/try/with statement inside a function.

    Every such statement found in the code of a function or method (the ones iter_functions
    yields), at any depth, gives one hole covering the whole statement, its else/elif/except/
    finally parts included. Nested blocks give overlapping holes (a `for` and the `if` inside
    it); the later filters (length, tests that cover it) decide which ones become tasks.
    Blocks inside a nested function belong to the enclosing function (same qualname), the way
    iter_functions treats nested functions as part of their parent.
    An `elif` is never a hole of its own (see is_elif): the whole if/elif/else chain is.

    Args:
        source (str): full text of a Python file.

    Returns:
        list[Hole]: holes of kind "block", in file order.

    Raises:
        SyntaxError: if source is not valid Python (see parse).
    """
    tree = parse(source)
    lines = split_lines(source)
    holes = []
    for function, qualname in iter_functions(tree.body):
        # ast.walk visits every node below the function, nested functions and classes included.
        for node in ast.walk(function):
            if isinstance(node, _BLOCK_NODES) and not is_elif(node, lines):
                start = first_line(node)
                holes.append(Hole(start=start, end=node.end_lineno, indent=leading_whitespace(lines[start - 1]),
                                  kind="block", qualname=qualname))
    return sorted(holes)  # ast.walk is breadth-first; sorting puts the holes in file order


# ---------------------------------------------------------------- strategy: tail

# k of the registered "tail" strategy: the hole is the last TAIL_K statements of a body.
TAIL_K = 3


def scan_tails(source: str, k: int = TAIL_K, kind: str = "tail") -> tuple[list[Hole], list[Skip]]:
    """Find tail holes (the last k statements of each function body), and the skipped functions.

    Same functions as function_body (iter_functions). The hole is the last k top-level
    statements of the body; the function must have MORE than k statements besides its
    docstring, so that at least one statement of the body stays visible above the hole (with
    k or fewer, the tail would be the whole body, i.e. a function_body hole).

    Args:
        source (str): full text of a Python file.
        k (int): number of statements in the hole, >= 1. Default TAIL_K (3).
        kind (str): the name the holes are registered under ("tail" for the default k). It
            must match the STRATEGIES key, because check_invariants re-runs STRATEGIES[kind].

    Returns:
        tuple[list[Hole], list[Skip]]: holes in file order, and the skipped functions. Skip
            reasons: "abstractmethod", "one-liner", "trivial body", "body too short",
            "trivial tail", "tail shares a line with the code before it".

    Raises:
        ValueError: if k < 1.
        SyntaxError: if source is not valid Python (see parse).
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    tree = parse(source)
    lines = split_lines(source)
    holes: list[Hole] = []
    skips: list[Skip] = []
    for node, qualname in iter_functions(tree.body):
        code = node.body[1:] if is_docstring(node.body[0]) else node.body
        tail_stmts = code[-k:]
        if any(is_abstractmethod(d) for d in node.decorator_list):
            reason = "abstractmethod"
        elif not starts_its_line(node.body[0], lines):
            reason = "one-liner"
        elif all(is_trivial(s) for s in code):
            reason = "trivial body"
        elif len(code) <= k:
            reason = "body too short"  # the tail would be the whole body: a function_body hole
        elif all(is_trivial(s) for s in tail_stmts):
            reason = "trivial tail"  # e.g. `setup()` then `pass`, `...`, `raise NotImplementedError`
        elif not starts_its_line(tail_stmts[0], lines) or code[-k - 1].end_lineno >= first_line(tail_stmts[0]):
            # `x = a; y = x; z = y; w = z`: the tail would start in the middle of a line. These
            # are the same two tests statement_run applies (invariant 4), so the strategy never
            # proposes a hole the checker would reject. (The first one alone already implies the
            # second; keeping both mirrors statement_run exactly.)
            reason = "tail shares a line with the code before it"
        else:
            reason = None
        if reason:
            skips.append(Skip(qualname, node.lineno, reason))
            continue
        start = first_line(tail_stmts[0])
        holes.append(Hole(start=start, end=node.end_lineno, indent=leading_whitespace(lines[start - 1]),
                          kind=kind, qualname=qualname))
    return sorted(holes), skips


def tail(source: str) -> list[Hole]:
    """Strategy "tail": the last TAIL_K (3) statements of each function body.

    The model sees the start of the function and must finish it. To register another k, e.g. 1:
    STRATEGIES["tail_1"] = lambda s: scan_tails(s, k=1, kind="tail_1")[0]

    Args:
        source (str): full text of a Python file.

    Returns:
        list[Hole]: holes of kind "tail", in file order.

    Raises:
        SyntaxError: if source is not valid Python (see parse).
    """
    return scan_tails(source)[0]


# ---------------------------------------------------------------- strategy: statement_span

# Seed of the registered "statement_span" strategy. Another seed picks other spans.
STATEMENT_SPAN_SEED = 0


def valid_spans(code: list[ast.stmt], lines: list[str]) -> Iterator[tuple[int, int]]:
    """Yield every run code[i..j] that a statement_span hole may cover, in a fixed order.

    A run is valid when it starts and ends on statement boundaries (the same tests as
    statement_run, i.e. invariant 4), is not the whole body (that would be function_body), and
    holds at least one non-trivial statement (invariant 5).

    Args:
        code (list[ast.stmt]): a function body without its docstring.
        lines (list[str]): split_lines of the source the nodes were parsed from.

    Yields:
        tuple[int, int]: (i, j), indexes of the first and last statement of the run, i <= j,
            ordered by i then j.
    """
    n = len(code)
    # A run may start at i only if statement i starts its line and nothing before it ends there.
    starts_ok = [starts_its_line(s, lines) and (i == 0 or code[i - 1].end_lineno < first_line(s))
                 for i, s in enumerate(code)]
    # A run may end at j only if the next statement starts on a later line (`a = 1; b = 2`).
    ends_ok = [j == n - 1 or first_line(code[j + 1]) > code[j].end_lineno for j in range(n)]
    # nontrivial_before[k] = number of non-trivial statements among code[0..k-1], so a run i..j
    # holds nontrivial_before[j + 1] - nontrivial_before[i] of them: an O(1) test per run.
    nontrivial_before = [0, *itertools.accumulate(not is_trivial(s) for s in code)]
    for i in range(n):
        if not starts_ok[i]:
            continue
        for j in range(i, n):
            if j - i + 1 == n:
                break  # the whole body: that is function_body's hole, not a span
            if ends_ok[j] and nontrivial_before[j + 1] > nontrivial_before[i]:
                yield i, j


def span_choice(seed: int, qualname: str, function_text: str, n_choices: int) -> int:
    """Pick a number in [0, n_choices) deterministically from a hash.

    Same arguments, same answer, on any machine and any Python version. Not random.Random,
    whose randrange/choice are not guaranteed to give the same results across Python versions
    (only random() is), and not hash(), which changes at every run for strings.

    Args:
        seed (int): the strategy's seed; another seed gives another (equally valid) choice.
        qualname (str): the function's qualname.
        function_text (str): the function's own source text (def line to last line).
        n_choices (int): how many options there are, >= 1.

    Returns:
        int: an index in [0, n_choices).
    """
    # "\0" separates the fields so that ("ab", "c") and ("a", "bc") hash differently.
    # surrogatepass: never fails on odd strings (decode_source never produces them anyway).
    key = f"{seed}\0{qualname}\0{function_text}".encode("utf-8", "surrogatepass")
    digest = int.from_bytes(hashlib.sha256(key).digest(), "big")  # a 256-bit integer
    # The modulo bias is negligible: 2**256 is astronomically larger than n_choices.
    return digest % n_choices


def scan_statement_spans(source: str, seed: int = STATEMENT_SPAN_SEED,
                         kind: str = "statement_span") -> tuple[list[Hole], list[Skip]]:
    """Find statement_span holes (one run of consecutive statements per function), and skips.

    Same functions as function_body (iter_functions). For each one, every valid run of its
    top-level statements (valid_spans: 1 statement up to the whole body minus one, on statement
    boundaries, not only placeholders) is equally likely; span_choice picks one from a hash of
    the seed, the qualname and the function's text, so the choice is deterministic.

    Args:
        source (str): full text of a Python file.
        seed (int): changes which span is picked. Default STATEMENT_SPAN_SEED (0).
        kind (str): the name the holes are registered under; must match the STRATEGIES key
            (check_invariants re-runs STRATEGIES[kind]).

    Returns:
        tuple[list[Hole], list[Skip]]: holes in file order, and the skipped functions. Skip
            reasons: "abstractmethod", "one-liner", "trivial body", "body too short" (fewer
            than 2 statements: no run is shorter than the whole body), "no valid span".

    Raises:
        SyntaxError: if source is not valid Python (see parse).
    """
    tree = parse(source)
    lines = split_lines(source)
    holes: list[Hole] = []
    skips: list[Skip] = []
    for node, qualname in iter_functions(tree.body):
        code = node.body[1:] if is_docstring(node.body[0]) else node.body
        if any(is_abstractmethod(d) for d in node.decorator_list):
            reason = "abstractmethod"
        elif not starts_its_line(node.body[0], lines):
            reason = "one-liner"
        elif all(is_trivial(s) for s in code):
            reason = "trivial body"
        elif len(code) < 2:
            reason = "body too short"
        else:
            # Count first, then walk again to the chosen index: no list of all runs is built,
            # which matters for the rare functions with hundreds of statements (n^2 runs).
            n_spans = sum(1 for _ in valid_spans(code, lines))
            reason = None if n_spans else "no valid span"  # e.g. `a = 1; b = 2` on one line
        if reason:
            skips.append(Skip(qualname, node.lineno, reason))
            continue
        function_text = "".join(lines[first_line(node) - 1 : node.end_lineno])
        index = span_choice(seed, qualname, function_text, n_spans)
        i, j = next(itertools.islice(valid_spans(code, lines), index, None))
        start = first_line(code[i])
        holes.append(Hole(start=start, end=code[j].end_lineno, indent=leading_whitespace(lines[start - 1]),
                          kind=kind, qualname=qualname))
    return sorted(holes), skips


def statement_span(source: str) -> list[Hole]:
    """Strategy "statement_span": one seeded-random run of consecutive statements per function.

    The model sees the code before and after the run, inside and around the function. To
    register another seed: STRATEGIES["statement_span_1"] =
    lambda s: scan_statement_spans(s, seed=1, kind="statement_span_1")[0]

    Args:
        source (str): full text of a Python file.

    Returns:
        list[Hole]: holes of kind "statement_span", in file order.

    Raises:
        SyntaxError: if source is not valid Python (see parse).
    """
    return scan_statement_spans(source)[0]


STRATEGIES["function_body"] = function_body
STRATEGIES["function_body_no_doc"] = function_body_no_doc
STRATEGIES["block"] = block
STRATEGIES["tail"] = tail
STRATEGIES["statement_span"] = statement_span

# The strategies that can also say why they skipped a function (their scan_* function), by the
# same name as in STRATEGIES. A strategy missing here (block) simply reports no skips.
SCANNERS: dict[str, Callable[[str], tuple[list[Hole], list[Skip]]]] = {
    "function_body": scan_function_bodies,
    "function_body_no_doc": lambda s: scan_function_bodies(s, include_docstring=True),
    "tail": scan_tails,
    "statement_span": scan_statement_spans,
}


def scan(source: str, kind: str) -> tuple[list[Hole], list[Skip]]:
    """Run the strategy named `kind` and also return its skipped functions, when it has them.

    For debugging and statistics (extract.py writes the skips to data/debug/). The holes are
    always exactly STRATEGIES[kind](source) (a test checks it on every fixture).

    Args:
        source (str): full text of a Python file.
        kind (str): a key of STRATEGIES.

    Returns:
        tuple[list[Hole], list[Skip]]: the holes, and the skips ([] for a strategy without a
            scan_* function, such as block).

    Raises:
        KeyError: if no strategy is named `kind`.
        SyntaxError: if source is not valid Python (see parse).
    """
    if kind in SCANNERS:
        return SCANNERS[kind](source)
    return STRATEGIES[kind](source), []


# ---------------------------------------------------------------- invariants

# Placeholder text that replaces the hole when checking that a lazy answer still parses.
# "\n" even in a \r\n file: Python accepts mixed line endings, and the stub is never saved.
STUB = "pass\n"


def statement_blocks(tree: ast.AST) -> list[list[ast.stmt]]:
    """List every block of statements in a tree: module body, function bodies, if/else
    branches, loop bodies, try/except/finally parts, match cases, with bodies...

    Args:
        tree (ast.AST): usually the ast.Module of a whole file.

    Returns:
        list[list[ast.stmt]]: each block is the statement list of one node field, in source
            order. The order of the blocks themselves is ast.walk's (deterministic).
    """
    blocks = []
    for node in ast.walk(tree):
        # Generic on purpose: any field holding a non-empty list of statements is a block.
        # This finds `body`, `orelse`, `finalbody` and the bodies of except handlers and match
        # cases without listing node types (so new Python syntax is covered automatically).
        for _, value in ast.iter_fields(node):
            if isinstance(value, list) and value and all(isinstance(v, ast.stmt) for v in value):
                blocks.append(value)
    return blocks


class SourceInfo:
    """What checking holes needs to know about one source, computed once per file.

    check_invariants works without it, but checking the N holes of one file would then parse
    the file, list its blocks and re-run the strategy N times. Build one SourceInfo per file and
    pass it to every check_invariants call for that file.

    Attributes:
        source (str): the file text.
        lines (list[str]): split_lines(source).
        tree (ast.Module | None): parse(source), or None if it does not parse.
        parse_error (str | None): why it does not parse, or None.
        starts (dict[int, list[tuple[list[ast.stmt], int]]]): line -> (block, index) of every
            statement whose first line (decorators included) is that line.
    """

    def __init__(self, source: str) -> None:
        """Parse the source and index its statements.

        Args:
            source (str): full text of a Python file. A source that does not parse is accepted
                (tree is None) so that check_invariants can report it as a violation.
        """
        self.source = source
        self.lines = split_lines(source)
        self.tree: ast.Module | None = None
        self.parse_error: str | None = None
        try:
            self.tree = parse(source)
        except (SyntaxError, ValueError) as e:  # ValueError: null bytes on Python 3.11
            self.parse_error = f"{type(e).__name__}: {e}"
        self.starts: dict[int, list[tuple[list[ast.stmt], int]]] = {}
        for stmts in statement_blocks(self.tree) if self.tree else []:
            for i, stmt in enumerate(stmts):
                self.starts.setdefault(first_line(stmt), []).append((stmts, i))
        self._reruns: dict[str, frozenset[Hole]] = {}  # strategy name -> its holes, cached

    def rerun(self, kind: str) -> frozenset[Hole]:
        """Run the strategy named `kind` on this source again (once; later calls are cached).

        Args:
            kind (str): a key of STRATEGIES, normally hole.kind.

        Returns:
            frozenset[Hole]: the holes it returns. A set, so `hole in result` is O(1).

        Raises:
            KeyError: if no strategy has that name (check_invariants tests the name first).
            Exception: whatever the strategy raises on this source.
        """
        if kind not in self._reruns:
            self._reruns[kind] = frozenset(STRATEGIES[kind](self.source))
        return self._reruns[kind]


def statement_run(info: SourceInfo, hole: Hole) -> list[ast.stmt] | None:
    """Find the statements a hole covers, if it covers whole statements of a single block.

    "Whole statements of a single block" means: some block has statements i..j such that
    statement i starts the hole's first line (only indentation before it, no statement of the
    block ends on that line before it) and statement j ends on the hole's last line (no
    statement of the block starts on that line after it). No statement is cut in two.

    Args:
        info (SourceInfo): the parsed source.
        hole (Hole): the hole to locate.

    Returns:
        list[ast.stmt] | None: statements i..j, or None if the hole does not start and end on
            statement boundaries (or the source does not parse).
    """
    for stmts, i in info.starts.get(hole.start, []):
        if i > 0 and stmts[i - 1].end_lineno >= hole.start:
            continue  # `a = 1; b = 2` with i at b: a shares the first line, so it would be cut
        if not starts_its_line(stmts[i], info.lines):
            continue  # e.g. `if x: y = 1` with i at `y = 1`: the `if x:` is on the same line
        if is_elif(stmts[i], info.lines):
            continue  # an elif clause is part of its `if` statement, not a statement of its own
        for j in range(i, len(stmts)):
            if stmts[j].end_lineno > hole.end:
                break  # statement j runs past the hole: it would be cut
            next_starts_after = j + 1 == len(stmts) or first_line(stmts[j + 1]) > hole.end
            if stmts[j].end_lineno == hole.end and next_starts_after:
                return stmts[i : j + 1]
    return None


def check_invariants(source: str, hole: Hole, info: SourceInfo | None = None) -> list[str]:
    """Check that a hole is safe to turn into a task. Returns the violations; [] means OK.

    Each violation is a string "<code>: <details>", with code one of:
      range        the hole goes past the end of the file (nothing else is checked then)
      round_trip   (1) prefix + target + suffix != source, byte for byte
      parse        (2) prefix + target + suffix does not parse (4-6 are skipped then)
      stub_parse   (3) prefix + indent + "pass\\n" + suffix does not parse
      indent       (3b) hole.indent is not the actual indentation of the hole's first line
      boundary     (4) the hole does not start and end on statement boundaries
      trivial      (5) the target is only pass / ... / raise NotImplementedError / strings
      determinism  (6) re-running the strategy hole.kind on the source does not give this hole
                       again (or the strategy is unknown, or it raises)

    Args:
        source (str): full text of the file.
        hole (Hole): the hole to check; hole.kind must name a strategy in STRATEGIES.
        info (SourceInfo | None): SourceInfo(source), to share the parsing work between the
            holes of one file. Built here if None.

    Returns:
        list[str]: the violations, in the order above. [] if the hole passes every check.

    Raises:
        ValueError: if info was built from a different source.
    """
    if info is None:
        info = SourceInfo(source)
    elif info.source != source:
        raise ValueError("info was built from a different source")
    try:
        prefix, target, suffix = split(source, hole)
    except ValueError as e:
        return [f"range: {e}"]  # no target to check at all

    violations = []
    # (1) The cut must lose or add nothing, or the rebuilt file would differ from the original.
    if prefix + target + suffix != source:
        violations.append("round_trip: prefix + target + suffix differs from the source")
    # (2) Given (1), the joined text IS the source, so this is info's single parse of the file.
    if info.tree is None:
        violations.append(f"parse: {info.parse_error}")
    # (3) The lazy answer must parse, so that `verify` can run the tests against it and see
    # them FAIL (as opposed to the file failing to import, which proves nothing about the tests).
    try:
        parse(prefix + hole.indent + STUB + suffix)
    except (SyntaxError, ValueError) as e:
        violations.append(f"stub_parse: {type(e).__name__}: {e}")
    # (3b) (3) alone misses a wrong indent when the stub parses at another level: `pass` at
    # column 0 after a docstring-only function is valid Python, but a different program.
    actual_indent = leading_whitespace(info.lines[hole.start - 1])
    if hole.indent != actual_indent:
        violations.append(f"indent: hole.indent is {hole.indent!r} but line {hole.start} starts with {actual_indent!r}")
    if info.tree is None:
        return violations  # (4)-(6) need a parsed source

    # (4) Whole statements only: a hole that cuts a statement in two is not something a model
    # can be asked to write, and its stub may parse only by accident.
    run = statement_run(info, hole)
    if run is None:
        violations.append(f"boundary: lines {hole.start}-{hole.end} are not whole statements of one block")
    # (5) A placeholder target teaches nothing, and `pass` is exactly the stub of check (3).
    elif all(is_trivial(s) for s in run):  # same rule as the strategies' "trivial body" skip
        violations.append("trivial: the target only holds placeholders or bare strings")
    # (6) Same input, same holes: otherwise task ids and train/test contents drift between runs.
    if hole.kind not in STRATEGIES:
        # Checked up front rather than by catching KeyError, which a buggy strategy could raise.
        violations.append(f"determinism: no strategy named {hole.kind!r} in STRATEGIES")
    else:
        try:
            if hole not in info.rerun(hole.kind):
                violations.append(f"determinism: strategy {hole.kind!r} does not produce this hole again")
        except Exception as e:  # the strategy itself crashed on this source
            violations.append(f"determinism: strategy {hole.kind!r} raised {type(e).__name__}: {e}")
    return violations


def check_source(source: str, kind: str) -> tuple[list[Hole], list[str]] | None:
    """Run one strategy on one source and check everything about its output.

    Checks that two runs of the strategy return the same list (same holes, same order), then
    runs check_invariants on every hole. A plain top-level function of plain data, so it can run
    in a worker process (the corpus test spreads the standard library over all CPU cores).

    Args:
        source (str): full text of a Python file.
        kind (str): name of a strategy in STRATEGIES.

    Returns:
        tuple[list[Hole], list[str]] | None: (holes, violations), each violation prefixed with
            its hole, e.g. "L3-5 mean: boundary: ...". None if the source does not parse
            (there is nothing to check, and that is not the strategy's fault).

    Raises:
        KeyError: if no strategy is named `kind`.
    """
    strategy = STRATEGIES[kind]
    info = SourceInfo(source)
    if info.tree is None:
        return None
    found = strategy(source)
    violations = []
    # Order matters too: it decides the order of tasks in the output files.
    if strategy(source) != found:
        violations.append("determinism: two runs of the strategy return different lists")
    for hole in found:
        violations += [f"L{hole.start}-{hole.end} {hole.qualname}: {v}" for v in check_invariants(source, hole, info)]
    return found, violations
