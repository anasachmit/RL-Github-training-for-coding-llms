"""Tests for holes.py. Pure and offline: no network, no subprocess, nothing under work/."""

from __future__ import annotations

import ast
import concurrent.futures
import dataclasses
import itertools
import pathlib
import sys
import sysconfig
import textwrap
import warnings

import pytest
from hypothesis import given
from hypothesis import strategies as st

import holes
from holes import (
    STRATEGIES,
    Hole,
    Skip,
    SourceInfo,
    block,
    check_invariants,
    check_source,
    decode_source,
    function_body,
    function_body_no_doc,
    is_elif,
    parse,
    scan_function_bodies,
    scan_statement_spans,
    scan_tails,
    span_choice,
    split,
    split_lines,
    statement_blocks,
    statement_run,
    statement_span,
    tail,
    valid_spans,
)

PROJECT = pathlib.Path(__file__).resolve().parent.parent  # repos_for_training/


def code(text: str) -> str:
    """Dedent a test source and drop the first newline, so line 1 is the first code line."""
    return textwrap.dedent(text).lstrip("\n")


def fb(start: int, end: int, indent: str, qualname: str) -> Hole:
    """Shorthand for an expected function_body hole."""
    return Hole(start, end, indent, "function_body", qualname)


def nd(start: int, end: int, indent: str, qualname: str) -> Hole:
    """Shorthand for an expected function_body_no_doc hole."""
    return Hole(start, end, indent, "function_body_no_doc", qualname)


def bl(start: int, end: int, indent: str, qualname: str) -> Hole:
    """Shorthand for an expected block hole."""
    return Hole(start, end, indent, "block", qualname)


def tl(start: int, end: int, indent: str, qualname: str) -> Hole:
    """Shorthand for an expected tail hole."""
    return Hole(start, end, indent, "tail", qualname)


def sp(start: int, end: int, indent: str, qualname: str) -> Hole:
    """Shorthand for an expected statement_span hole."""
    return Hole(start, end, indent, "statement_span", qualname)


# ---------------------------------------------------------------- hygiene


def project_text_files() -> list[pathlib.Path]:
    """Source, doc and config files we write by hand (not data/, work/ or .venv/)."""
    files = [*PROJECT.glob("*.py"), *PROJECT.glob("*.ini"), *PROJECT.glob("*.txt"), *PROJECT.glob("*.yaml"),
             *PROJECT.glob("tests/*.py"), *PROJECT.glob("docs/*.md")]
    return sorted(files)


@pytest.mark.parametrize("path", project_text_files(), ids=lambda p: p.relative_to(PROJECT).as_posix())
def test_project_files_are_plain_ascii(path: pathlib.Path) -> None:
    # Invisible characters (U+2028 line separator, form feed, ...) once slipped into these files
    # as raw characters instead of escapes. Editors show them as line breaks or "?". Test data
    # that needs them must spell them as escapes, e.g. "\x0c".
    for n, line in enumerate(path.read_bytes().split(b"\n"), 1):
        bad = [hex(b) for b in line if b > 126 or (b < 32 and b not in b"\r\t")]
        assert not bad, f"{path.name} line {n}: non-ASCII or control bytes {bad}"

# ---------------------------------------------------------------- A1: split_lines


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("", []),
        ("\n", ["\n"]),
        ("a\nb\n", ["a\n", "b\n"]),
        ("a\nb", ["a\n", "b"]),  # last line without a line break is still a line
        ("a\r\nb\r\n", ["a\r\n", "b\r\n"]),  # \r\n is ONE line ending, not two
        ("a\rb\r", ["a\r", "b\r"]),  # old Mac line endings
        ("a\r\n\nb\r", ["a\r\n", "\n", "b\r"]),  # mixed endings in one file
        ("\n\n", ["\n", "\n"]),
        ("\tx = 1\n", ["\tx = 1\n"]),  # tabs are kept as they are
    ],
)
def test_split_lines_cases(source: str, expected: list[str]) -> None:
    assert split_lines(source) == expected


@pytest.mark.parametrize("char", ["\x0c", "\x0b", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"])
def test_split_lines_ignores_non_python_line_breaks(char: str) -> None:
    # str.splitlines() would break on these; Python's parser does not, so neither must we.
    source = f"a = 1  # x{char}y\nb = 2\n"
    assert split_lines(source) == [f"a = 1  # x{char}y\n", "b = 2\n"]
    assert len(source.splitlines()) == 3  # shows why we do not use splitlines


def test_split_lines_matches_ast_line_numbers() -> None:
    # Each top-level statement assigns a variable named after the line we expect it on.
    # The odd characters sit inside comments and strings, where Python allows them.
    source = (
        "l1 = 1  # form feed \x0c here\r\n"
        "l2 = 'line sep \u2028 inside a string'\r"
        "l3 = 3  # next line \x85 here\n"
        "\n"
        "l5 = 5"
    )
    lines = split_lines(source)
    for node in ast.parse(source).body:
        assert isinstance(node, ast.Assign)
        name = node.targets[0].id  # e.g. "l3"
        assert name == f"l{node.lineno}"
        assert lines[node.lineno - 1].startswith(name)


@given(st.text(alphabet="ab \t\r\n\x0c\u2028"))
def test_split_lines_round_trip(source: str) -> None:
    lines = split_lines(source)
    assert "".join(lines) == source
    # Only the last line may lack a line break; no line is empty.
    for line in lines[:-1]:
        assert line.endswith(("\n", "\r"))
    assert all(lines)


# ---------------------------------------------------------------- A1: Hole


def test_hole_valid() -> None:
    hole = Hole(start=3, end=5, indent="    ", kind="function_body", qualname="Stack.push")
    assert hole.to_dict() == {
        "start": 3, "end": 5, "indent": "    ", "kind": "function_body", "qualname": "Stack.push",
    }


@pytest.mark.parametrize(
    ("start", "end", "indent"),
    [
        (0, 1, ""),  # lines are 1-based
        (5, 4, ""),  # end before start
        (1, 1, "  x"),  # indent with code in it
        (1, 1, "\n"),  # indent with a line break
    ],
)
def test_hole_invalid(start: int, end: int, indent: str) -> None:
    with pytest.raises(ValueError):
        Hole(start=start, end=end, indent=indent, kind="k", qualname="q")


def test_hole_single_line_and_tab_indent_allowed() -> None:
    Hole(start=1, end=1, indent="\t\t", kind="k", qualname="q")


def test_hole_is_frozen_and_sortable() -> None:
    a = Hole(2, 3, "", "k", "a")
    b = Hole(1, 9, "", "k", "b")
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.start = 7  # type: ignore[misc]
    assert sorted([a, b]) == [b, a]  # file order: by start line first
    assert len({a, Hole(2, 3, "", "k", "a")}) == 1  # equal holes are the same set element


# ---------------------------------------------------------------- A1: split

SOURCE = "def f(x):\n    y = x + 1\n    return y\n\nz = f(1)\n"


def test_split_function_body() -> None:
    prefix, target, suffix = split(SOURCE, Hole(2, 3, "    ", "k", "f"))
    assert prefix == "def f(x):\n"
    assert target == "    y = x + 1\n    return y\n"
    assert suffix == "\nz = f(1)\n"


def test_split_keeps_crlf_and_tabs() -> None:
    source = SOURCE.replace("\n", "\r\n").replace("    ", "\t")
    prefix, target, suffix = split(source, Hole(2, 3, "\t", "k", "f"))
    assert target == "\ty = x + 1\r\n\treturn y\r\n"
    assert prefix + target + suffix == source


def test_split_first_line_and_whole_file() -> None:
    assert split(SOURCE, Hole(1, 1, "", "k", "q")) == ("", "def f(x):\n", SOURCE[len("def f(x):\n"):])
    assert split(SOURCE, Hole(1, 5, "", "k", "q")) == ("", SOURCE, "")


def test_split_last_line_without_line_break() -> None:
    source = "def f():\n    return 1"
    assert split(source, Hole(2, 2, "    ", "k", "f")) == ("def f():\n", "    return 1", "")


def test_split_hole_past_end_raises() -> None:
    with pytest.raises(ValueError, match="source has 5 lines"):
        split(SOURCE, Hole(4, 6, "", "k", "q"))


@given(st.text(alphabet="ab \t\r\n"), st.data())
def test_split_round_trip(source: str, data: st.DataObject) -> None:
    n = len(split_lines(source))
    if n == 0:
        return  # no line, so no valid hole
    start = data.draw(st.integers(1, n))
    end = data.draw(st.integers(start, n))
    prefix, target, suffix = split(source, Hole(start, end, "", "k", "q"))
    assert prefix + target + suffix == source
    assert len(split_lines(target)) == end - start + 1
    assert len(split_lines(prefix)) == start - 1


# ---------------------------------------------------------------- A2: function_body

MINICALC = code('''
    def mean(xs):
        """Return the arithmetic mean of a non-empty list."""
        if not xs:
            raise ValueError("empty list")
        return sum(xs) / len(xs)
    def log_call(name, level="info"):
        """Log a call and return the message."""
        msg = f"[{level}] called {name}"
        print(msg)
        return msg
''')


def test_function_body_registered() -> None:
    assert STRATEGIES["function_body"] is function_body


def test_function_body_minicalc() -> None:
    found = function_body(MINICALC)
    assert found == [fb(3, 5, "    ", "mean"), fb(8, 10, "    ", "log_call")]
    prefix, target, _ = split(MINICALC, found[0])
    assert prefix.endswith('"""Return the arithmetic mean of a non-empty list."""\n')  # spec stays visible
    assert target == '    if not xs:\n        raise ValueError("empty list")\n    return sum(xs) / len(xs)\n'


def test_function_body_qualnames() -> None:
    source = code('''
        def area(shape):
            return shape.area()

        class Square:
            def __init__(self, side):
                self.side = side

            def area(self):
                return self.side ** 2

            class Builder:
                def build(self, n):
                    return Square(n)

        class Circle:
            async def fetch(self):
                return await get(self)

        def outer():
            def helper():
                return 1
            return helper()
    ''')
    assert function_body(source) == [
        fb(2, 2, "    ", "area"),
        fb(6, 6, "        ", "Square.__init__"),
        fb(9, 9, "        ", "Square.area"),
        fb(13, 13, "            ", "Square.Builder.build"),
        fb(17, 17, "        ", "Circle.fetch"),  # async def works like def
        fb(20, 22, "    ", "outer"),  # helper is inside outer's hole, not a hole of its own
    ]


def test_function_body_comment_between_docstring_and_body_stays_in_prefix() -> None:
    source = code('''
        def f(x):
            """Doc."""
            # step 1: double
            y = 2 * x
            return y
    ''')
    assert function_body(source) == [fb(4, 5, "    ", "f")]
    prefix, _, _ = split(source, function_body(source)[0])
    assert prefix.endswith("# step 1: double\n")


def test_function_body_multiline_decorated_signature() -> None:
    source = code('''
        @cache
        @other(
            1,
        )
        def f(
            a: int,
            b: int = 2,
        ) -> int:
            """Add."""
            return a + b
    ''')
    assert function_body(source) == [fb(10, 10, "    ", "f")]


def test_function_body_starts_at_decorator_of_first_statement() -> None:
    # ast puts a decorated def on its `def` line (3); the hole must start at `@wraps` (2).
    source = code('''
        def make():
            @wraps(make)
            def inner():
                return 1
            return inner
    ''')
    assert function_body(source) == [fb(2, 5, "    ", "make")]


def test_function_body_skips_with_reasons() -> None:
    source = code('''
        def one(): return 1
        def doc_one(): """Doc."""
        class Base(abc.ABC):
            @abstractmethod
            def run(self):
                return 1
            @abc.abstractmethod
            def stop(self):
                return 2
        def p():
            pass
        def e():
            ...
        def n():
            raise NotImplementedError
        def n2():
            """Doc."""
            raise NotImplementedError("later")
        def d():
            """Only a docstring."""
        def semi():
            """Doc."""; return 1
        def keep():
            raise ValueError("real")
        def d2():
            """Docstring 1."""
            """Docstring 2: a bare string does nothing (found in the stdlib)."""
    ''')
    found, skips = scan_function_bodies(source)
    assert found == [fb(24, 24, "    ", "keep")]
    assert skips == [
        Skip("one", 1, "one-liner"),
        Skip("doc_one", 2, "one-liner"),
        Skip("Base.run", 5, "abstractmethod"),  # line of `def`, not of the decorator
        Skip("Base.stop", 8, "abstractmethod"),
        Skip("p", 10, "trivial body"),
        Skip("e", 12, "trivial body"),
        Skip("n", 14, "trivial body"),
        Skip("n2", 16, "trivial body"),
        Skip("d", 19, "trivial body"),
        Skip("semi", 21, "statement on the docstring line"),
        Skip("d2", 25, "trivial body"),
    ]


def test_function_body_placeholder_followed_by_real_code_is_kept() -> None:
    source = code('''
        def g():
            ...
            return 1
    ''')
    assert function_body(source) == [fb(2, 3, "    ", "g")]


def test_function_body_crlf_and_tabs() -> None:
    source = 'class A:\r\n\tdef m(self):\r\n\t\t"""Doc."""\r\n\t\treturn 1\r\n'
    found = function_body(source)
    assert found == [fb(4, 4, "\t\t", "A.m")]
    assert split(source, found[0])[1] == "\t\treturn 1\r\n"


def test_function_body_multiline_string_in_body() -> None:
    source = code('''
        def sql():
            """Build a query."""
            q = """
        SELECT *
        FROM t
        """
            return q
    ''')
    assert function_body(source) == [fb(3, 7, "    ", "sql")]  # the string's lines are inside


def test_function_body_trailing_comment_goes_to_suffix() -> None:
    source = code('''
        def f():
            x = 1
            return x
            # trailing note
        y = 2
    ''')
    assert function_body(source) == [fb(2, 3, "    ", "f")]  # end = end_lineno of `return x`


def test_function_body_syntax_error_propagates() -> None:
    with pytest.raises(SyntaxError):
        function_body("def f(:\n    return 1\n")


# ---------------------------------------------------------------- A5: function_body_no_doc


def test_function_body_no_doc_registered() -> None:
    assert STRATEGIES["function_body_no_doc"] is function_body_no_doc


def test_function_body_no_doc_minicalc() -> None:
    found = function_body_no_doc(MINICALC)
    assert found == [nd(2, 5, "    ", "mean"), nd(7, 10, "    ", "log_call")]
    prefix, target, _ = split(MINICALC, found[0])
    assert prefix == "def mean(xs):\n"  # only the signature is visible
    assert target.startswith('    """Return the arithmetic mean of a non-empty list."""\n')


def test_function_body_no_doc_comment_before_docstring_stays_in_prefix() -> None:
    source = code('''
        def f():
            # a comment before the docstring
            """Doc."""
            return 1
    ''')
    assert function_body_no_doc(source) == [nd(3, 4, "    ", "f")]


def test_function_body_no_doc_without_docstring_matches_function_body() -> None:
    source = "def f(x):\n    y = x * 2\n    return y\n"
    assert [(h.start, h.end, h.qualname) for h in function_body_no_doc(source)] == \
           [(h.start, h.end, h.qualname) for h in function_body(source)]


def test_function_body_no_doc_skips_with_reasons() -> None:
    source = code('''
        def one(): """Doc."""; return 1
        def doc_only():
            """Only a docstring."""
        def doc_pass():
            """Doc."""
            pass
        def semi():
            """Doc."""; return 1
    ''')
    found, skips = scan_function_bodies(source, include_docstring=True)
    assert found == [nd(8, 8, "    ", "semi")]  # the docstring line is a whole line of the hole
    assert skips == [
        Skip("one", 1, "one-liner"),
        Skip("doc_only", 2, "trivial body"),  # trivial is judged on the code, not the docstring
        Skip("doc_pass", 4, "trivial body"),
    ]


# ---------------------------------------------------------------- A5: block

ELIF_SOURCE = code('''
    def f(x):
        if x == 1:
            a = 1
        elif x == 2:
            a = 2
        else:
            a = 3
        return a
''')


def test_is_elif() -> None:
    info = SourceInfo(ELIF_SOURCE)
    top_if = info.tree.body[0].body[0]
    elif_node = top_if.orelse[0]  # ast stores `elif` as an If inside the outer If's orelse
    assert isinstance(elif_node, ast.If)
    assert is_elif(elif_node, info.lines)
    assert not is_elif(top_if, info.lines)
    assert not is_elif(info.tree.body[0].body[1], info.lines)  # `return a`: not an If at all
    # An `if` nested in an else block is a real statement, not an elif.
    nested = SourceInfo("if a:\n    x = 1\nelse:\n    if b:\n        x = 2\n")
    assert not is_elif(nested.tree.body[0].orelse[0], nested.lines)
    # `elif_count` is a name, not the keyword.
    assert not is_elif(ast.parse("elif_count = 1").body[0], ["elif_count = 1"])


def test_invariant_boundary_rejects_a_hole_starting_at_elif() -> None:
    # Found while designing `block`: this hole passed every structural check before is_elif
    # existed, yet its stub turns the elif branch into a separate `pass` after the if.
    hole = fb(4, 7, "    ", "f")  # elif .. end of else
    assert codes(check_invariants(ELIF_SOURCE, hole)) == ["boundary", "determinism"]


def test_block_registered() -> None:
    assert STRATEGIES["block"] is block


def test_block_minicalc() -> None:
    assert block(MINICALC) == [bl(3, 4, "    ", "mean")]  # log_call has no block


def test_block_elif_chain_is_one_hole() -> None:
    assert block(ELIF_SOURCE) == [bl(2, 7, "    ", "f")]


def test_block_ignores_module_level_and_class_level_code() -> None:
    source = code('''
        if DEBUG:
            LEVEL = 1
        class A:
            for name in ("x", "y"):
                locals()[name] = 0
            def m(self):
                with lock:
                    return 1
    ''')
    assert block(source) == [bl(7, 8, "        ", "A.m")]


# ---------------------------------------------------------------- A5: tail


def test_tail_registered() -> None:
    assert STRATEGIES["tail"] is tail


def test_tail_minicalc_bodies_are_too_short() -> None:
    found, skips = scan_tails(MINICALC)  # mean has 2 statements, log_call 3: none has more than 3
    assert found == []
    assert skips == [Skip("mean", 1, "body too short"), Skip("log_call", 6, "body too short")]


def test_tail_other_k() -> None:
    found, skips = scan_tails(MINICALC, k=2, kind="tail_2")
    assert found == [Hole(9, 10, "    ", "tail_2", "log_call")]  # print(msg) and return msg
    assert skips == [Skip("mean", 1, "body too short")]
    found, _ = scan_tails(MINICALC, k=1, kind="tail_1")
    assert found == [Hole(5, 5, "    ", "tail_1", "mean"), Hole(10, 10, "    ", "tail_1", "log_call")]


def test_tail_skips_with_reasons() -> None:
    source = code('''
        class A:
            @abstractmethod
            def run(self):
                a = 1
                b = 2
                c = 3
                return a
        def one(): a = 1; b = 2; c = 3; return a
        def placeholders():
            pass
            pass
            ...
            raise NotImplementedError
    ''')
    found, skips = scan_tails(source)
    assert found == []
    assert skips == [
        Skip("A.run", 3, "abstractmethod"),
        Skip("one", 8, "one-liner"),
        Skip("placeholders", 9, "trivial body"),
    ]
    _, skips = scan_tails(read_fixture("tails.py"))
    assert skips == [
        Skip("exactly_three", 10, "body too short"),
        Skip("same_line", 26, "tail shares a line with the code before it"),
        Skip("stubbed", 31, "trivial tail"),
    ]


def test_tail_k_must_be_positive() -> None:
    with pytest.raises(ValueError, match="k must be >= 1"):
        scan_tails(MINICALC, k=0)


def test_tail_variant_registered_as_documented(monkeypatch: pytest.MonkeyPatch) -> None:
    # The recipe from tail's docstring: the kind must equal the registry key, or the
    # determinism check (which re-runs STRATEGIES[hole.kind]) fails.
    monkeypatch.setitem(STRATEGIES, "tail_1", lambda s: scan_tails(s, k=1, kind="tail_1")[0])
    found, violations = check_source(MINICALC, "tail_1")
    assert len(found) == 2
    assert violations == []


# ---------------------------------------------------------------- A5: statement_span


def function_code(source: str) -> tuple[list[ast.stmt], list[str]]:
    """Body (without docstring) of the first function of a source, and the source's lines."""
    node = ast.parse(source).body[0]
    body = node.body[1:] if holes.is_docstring(node.body[0]) else node.body
    return body, split_lines(source)


THREE = "def f():\n    a = 1\n    b = 2\n    c = 3\n"


def test_statement_span_registered() -> None:
    assert STRATEGIES["statement_span"] is statement_span


def test_valid_spans_basic() -> None:
    # 3 statements: every run except the whole body (0, 2).
    assert list(valid_spans(*function_code(THREE))) == [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)]


def test_valid_spans_respect_boundaries_and_triviality() -> None:
    # Line 2 holds two statements: no run may start or end between them.
    swap = "def swap(pair):\n    a, b = pair; a, b = b, a\n    return a, b\n"
    assert list(valid_spans(*function_code(swap))) == [(0, 1), (2, 2)]
    # Only runs containing setup() are non-trivial.
    stubbed = "def f():\n    setup()\n    pass\n    ...\n    raise NotImplementedError\n"
    assert list(valid_spans(*function_code(stubbed))) == [(0, 0), (0, 1), (0, 2)]


def test_span_choice() -> None:
    assert span_choice(0, "f", "text", 1) == 0
    picks = [span_choice(0, "f", "text", n) for n in range(1, 50)]
    assert all(0 <= p < n for p, n in zip(picks, range(1, 50)))
    assert picks == [span_choice(0, "f", "text", n) for n in range(1, 50)]  # same input, same pick
    assert len({span_choice(seed, "f", "text", 1000) for seed in range(20)}) > 1  # the seed matters


def test_statement_span_reaches_every_valid_span() -> None:
    # Over many seeds, every legal span of THREE gets picked: none is excluded by the method.
    picked = set()
    for seed in range(200):
        (hole,), _ = scan_statement_spans(THREE, seed=seed)
        picked.add((hole.start, hole.end))
    assert picked == {(2, 2), (2, 3), (3, 3), (3, 4), (4, 4)}  # the 5 runs, as line numbers


def test_statement_span_is_deterministic_and_local() -> None:
    first = scan_statement_spans(THREE + "def g():\n    x = 1\n    return x\n")[0][0]
    again = scan_statement_spans(THREE + "def g():\n    x = 1\n    return x\n")[0][0]
    edited = scan_statement_spans(THREE + "def g():\n    y = 2\n    return y\n")[0][0]
    assert first == again
    assert first == edited  # editing another function does not move f's span


def test_statement_span_skips_with_reasons() -> None:
    source = code('''
        class A:
            @abstractmethod
            def run(self):
                a = 1
                return a
        def one(): a = 1; return a
        def placeholders():
            pass
            ...
        def single():
            return 1
        def same_line():
            a = 1; b = 2
    ''')
    found, skips = scan_statement_spans(source)
    assert found == []
    assert skips == [
        Skip("A.run", 3, "abstractmethod"),
        Skip("one", 6, "one-liner"),
        Skip("placeholders", 7, "trivial body"),
        Skip("single", 10, "body too short"),
        Skip("same_line", 12, "no valid span"),  # the only run on statement boundaries is the whole body
    ]


def test_statement_span_variant_registered_as_documented(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(STRATEGIES, "statement_span_1",
                        lambda s: scan_statement_spans(s, seed=1, kind="statement_span_1")[0])
    found, violations = check_source(read_fixture("tails.py"), "statement_span_1")
    assert len(found) == 6
    assert violations == []


# ---------------------------------------------------------------- A3: check_invariants


def codes(violations: list[str]) -> list[str]:
    """Keep only the code of each violation: "boundary: lines 2-3 ..." -> "boundary"."""
    return [v.split(":")[0] for v in violations]


def test_statement_blocks_finds_every_kind_of_block() -> None:
    source = code('''
        def f(x):
            if x:
                a = 1
            else:
                a = 2
            for i in x:
                b = i
            try:
                c = 1
            except ValueError:
                c = 2
            finally:
                d = 3
            match x:
                case 1:
                    e = 1
            return a
    ''')
    # First line of each block, sorted (ast.walk's order is breadth-first, not file order).
    firsts = sorted(block[0].lineno for block in statement_blocks(ast.parse(source)))
    #        module, f, if, else, for, try, except, finally, case
    assert firsts == [1, 2, 3, 5, 7, 9, 11, 13, 16]


def test_statement_run_covers_whole_statements() -> None:
    info = SourceInfo(MINICALC)
    run = statement_run(info, fb(3, 5, "    ", "mean"))
    assert [type(s).__name__ for s in run] == ["If", "Return"]
    assert statement_run(info, fb(4, 5, "    ", "mean")) is None  # starts inside the `if`


def test_statement_run_semicolons() -> None:
    source = "def f():\n    a = 1; b = 2\n    return a\n"
    info = SourceInfo(source)
    assert len(statement_run(info, fb(2, 2, "    ", "f"))) == 2  # a and b, both on line 2
    assert len(statement_run(info, fb(2, 3, "    ", "f"))) == 3
    assert check_invariants(source, function_body(source)[0]) == []


def test_invariants_minicalc_holes_are_clean() -> None:
    info = SourceInfo(MINICALC)
    for hole in function_body(MINICALC):
        assert check_invariants(MINICALC, hole, info) == []
        assert check_invariants(MINICALC, hole) == []  # same answer without a shared info


@pytest.mark.parametrize(
    "source",
    [
        "def make():\n    @wraps(make)\n    def inner():\n        return 1\n    return inner\n",
        'class A:\r\n\tdef m(self):\r\n\t\t"""Doc."""\r\n\t\treturn 1\r\n',
        'def sql():\n    q = """\nSELECT 1\n"""\n    return q\n',
        "def f():\n    return 1",  # no line break at the end of the file
        "class A:\n    class B:\n        async def m(self):\n            await x\n            return 2\n",
    ],
    ids=["decorated-first-statement", "crlf-tabs", "multiline-string", "no-final-newline", "nested-async"],
)
def test_invariants_clean_on_tricky_sources(source: str) -> None:
    found = function_body(source)
    assert found  # the test is pointless if the strategy finds nothing
    for hole in found:
        assert check_invariants(source, hole) == []


def test_invariant_range() -> None:
    assert check_invariants(MINICALC, fb(9, 12, "    ", "log_call")) == [
        "range: hole ends at line 12 but the source has 10 lines"
    ]


def test_invariant_round_trip(monkeypatch: pytest.MonkeyPatch) -> None:
    # split cannot lose text by construction, so simulate a bug in it.
    real_split = holes.split
    monkeypatch.setattr(holes, "split", lambda s, h: tuple(p[:-1] for p in real_split(s, h)))
    assert "round_trip" in codes(check_invariants(MINICALC, fb(3, 5, "    ", "mean")))


def test_invariant_parse() -> None:
    source = "def f(:\n    return 1\n"
    assert codes(check_invariants(source, fb(2, 2, "    ", "f"))) == ["parse", "stub_parse"]


def test_invariant_stub_parse_and_indent() -> None:
    source = "def f():\n    return 1\n"
    # `pass` at column 0 right after `def f():` -> IndentationError: expected an indented block
    assert codes(check_invariants(source, fb(2, 2, "", "f"))) == ["stub_parse", "indent", "determinism"]


def test_invariant_indent_alone() -> None:
    # The stub parses (`pass` at column 0 becomes a module-level statement after a docstring-only
    # function), so only the indent check sees that this hole changes the program's structure.
    assert codes(check_invariants(MINICALC, fb(3, 5, "", "mean"))) == ["indent", "determinism"]


@pytest.mark.parametrize(
    ("source", "hole"),
    [
        ("def f():\n    # c\n    return 1\n", fb(2, 3, "    ", "f")),  # starts on a comment
        ("def f(x):\n    if x:\n        a = 1\n    b = 2\n    return b\n", fb(3, 4, "        ", "f")),  # 2 blocks
    ],
    ids=["starts-on-comment", "spans-two-blocks"],
)
def test_invariant_boundary_only(source: str, hole: Hole) -> None:
    # The stub parses in both cases: only the boundary check catches these holes.
    assert codes(check_invariants(source, hole)) == ["boundary", "determinism"]


def test_invariant_boundary_cuts_a_statement() -> None:
    source = "def f():\n    x = [\n        1,\n    ]\n    return x\n"
    found = codes(check_invariants(source, fb(2, 3, "    ", "f")))  # stops inside the list
    assert "boundary" in found
    assert "stub_parse" in found  # `pass` followed by a stray `]`


@pytest.mark.parametrize(
    ("source", "hole"),
    [
        ("def f():\n    x = 1\n    pass\n", fb(3, 3, "    ", "f")),  # target = `pass`
        ("def f():\n    'Doc.'\n    return 1\n", fb(2, 2, "    ", "f")),  # target = the docstring
    ],
    ids=["pass", "bare-string"],
)
def test_invariant_trivial(source: str, hole: Hole) -> None:
    assert codes(check_invariants(source, hole)) == ["trivial", "determinism"]


def test_invariant_determinism_unknown_strategy() -> None:
    violations = check_invariants(MINICALC, Hole(3, 5, "    ", "nope", "mean"))
    assert codes(violations) == ["determinism"]
    assert "no strategy named 'nope'" in violations[0]


def test_invariant_determinism_flaky_strategy(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def flaky(source: str) -> list[Hole]:
        calls.append(1)  # the qualname changes on every call: not deterministic
        return [Hole(3, 5, "    ", "flaky", f"mean#{len(calls)}")]

    monkeypatch.setitem(STRATEGIES, "flaky", flaky)
    hole = flaky(MINICALC)[0]
    assert codes(check_invariants(MINICALC, hole)) == ["determinism"]


def test_invariant_determinism_crashing_strategy(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(source: str) -> list[Hole]:
        raise RuntimeError("bug")

    monkeypatch.setitem(STRATEGIES, "boom", boom)
    violations = check_invariants(MINICALC, Hole(3, 5, "    ", "boom", "mean"))
    assert violations == ["determinism: strategy 'boom' raised RuntimeError: bug"]


def test_source_info_reruns_strategy_once_per_file(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def counted(source: str) -> list[Hole]:
        calls.append(1)
        return [Hole(h.start, h.end, h.indent, "counted", h.qualname) for h in function_body(source)]

    monkeypatch.setitem(STRATEGIES, "counted", counted)
    info = SourceInfo(MINICALC)
    for hole in counted(MINICALC):
        assert check_invariants(MINICALC, hole, info) == []
    assert len(calls) == 2  # 1 call to make the holes + 1 cached rerun for both holes


def test_source_info_must_match_source() -> None:
    with pytest.raises(ValueError, match="different source"):
        check_invariants(MINICALC, fb(3, 5, "    ", "mean"), SourceInfo("x = 1\n"))


# ---------------------------------------------------------------- A4: decode_source, parse, check_source


@pytest.mark.parametrize(
    ("data", "text", "encoding"),
    [
        (b"x = 1\r\n", "x = 1\r\n", "utf-8"),  # \r\n kept (open() in text mode would drop the \r)
        (b"\xef\xbb\xbfx = 1\n", "x = 1\n", "utf-8-sig"),  # BOM removed from the text...
        (b"# -*- coding: latin-1 -*-\nname = '\xe9'\n", "# -*- coding: latin-1 -*-\nname = '\xe9'\n", "iso-8859-1"),
    ],
    ids=["utf8-crlf", "bom", "latin1-cookie"],
)
def test_decode_source(data: bytes, text: str, encoding: str) -> None:
    assert decode_source(data) == (text, encoding)
    assert text.encode(encoding) == data  # ...and re-added by encoding: exact bytes back


def test_decode_source_errors() -> None:
    # A latin-1 byte without a cookie is invalid UTF-8. On the first two lines detect_encoding
    # sees it (it reads them to look for a cookie) and raises SyntaxError; further down, only
    # the final decode sees it and raises UnicodeDecodeError.
    with pytest.raises(SyntaxError):
        decode_source(b"name = '\xe9'\n")
    with pytest.raises(UnicodeDecodeError):
        decode_source(b"a = 1\nb = 2\nname = '\xe9'\n")
    with pytest.raises(SyntaxError):
        decode_source(b"# -*- coding: no-such-codec -*-\n")


def test_parse_silences_syntax_warnings() -> None:
    source = 'pattern = "\\d+"\n'  # "\d" is an invalid escape: valid code, but Python warns
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        parse(source)
    assert not [w for w in caught if issubclass(w.category, SyntaxWarning)]
    if sys.version_info >= (3, 12):  # show that plain ast.parse does warn (3.11 used DeprecationWarning)
        with pytest.warns(SyntaxWarning):
            ast.parse(source)


def test_check_source() -> None:
    assert check_source(MINICALC, "function_body") == (function_body(MINICALC), [])
    assert check_source("def f(:\n", "function_body") is None  # unparsable: nothing to check
    with pytest.raises(KeyError):
        check_source(MINICALC, "nope")


def test_check_source_detects_unstable_order(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def shuffled(source: str) -> list[Hole]:
        calls.append(1)  # same holes every time, but the order flips: still not deterministic
        found = [Hole(h.start, h.end, h.indent, "shuffled", h.qualname) for h in function_body(source)]
        return found if len(calls) % 2 else found[::-1]

    monkeypatch.setitem(STRATEGIES, "shuffled", shuffled)
    _, violations = check_source(MINICALC, "shuffled")
    assert violations == ["determinism: two runs of the strategy return different lists"]


# ---------------------------------------------------------------- A4: golden fixtures

FIXTURES = PROJECT / "tests" / "fixtures"
FIXTURE_NAMES = sorted(p.name for p in FIXTURES.glob("*.py"))


def read_fixture(name: str) -> str:
    """Read a fixture exactly as stored (bytes -> text, line endings kept)."""
    return decode_source((FIXTURES / name).read_bytes())[0]


# Expected holes, written by hand by counting lines in tests/fixtures/*.py. Every registered
# strategy needs an entry for every fixture: a new strategy fails test_golden_holes until its
# expected holes are written here.
GOLDEN: dict[str, dict[str, list[Hole]]] = {
    "function_body": {
        "async_def.py": [
            fb(6, 7, "    ", "fetch"),
            fb(12, 13, "        ", "Client.get"),  # async with
            fb(16, 17, "        ", "Client.stream"),  # async for + yield
        ],
        "blocks.py": [
            fb(9, 15, "    ", "classify"),
            fb(19, 23, "    ", "first_even"),
            fb(27, 36, "    ", "read_all"),
            fb(40, 43, "    ", "countdown"),
            fb(47, 54, "    ", "outer"),  # starts at `def inner`, the first statement
            fb(58, 62, "    ", "dispatch"),
        ],  # the module-level `if __name__ == "__main__":` is not in a function
        "comment_after_docstring.py": [
            fb(4, 7, "    ", "scale"),  # the comment on line 3 stays in the prefix
            fb(12, 15, "    ", "total"),  # no docstring: the comment on line 11 stays too
        ],
        "crlf.py": [fb(5, 5, "        ", "Counter.__init__"), fb(9, 10, "        ", "Counter.add")],
        "decorated_first_statement.py": [fb(6, 10, "    ", "make_logger")],  # starts at @functools.wraps
        "decorated_multiline_signature.py": [fb(15, 16, "    ", "combine")],
        "formfeed.py": [fb(2, 2, "    ", "first"), fb(5, 5, "    ", "second")],  # \f on line 3 is not a line break
        "multiline_string.py": [fb(3, 8, "    ", "render"), fb(12, 14, "    ", "banner")],
        "nested.py": [
            fb(6, 6, "            ", "Outer.Inner.value"),
            fb(9, 16, "        ", "Outer.method"),  # helper and Local are inside, not holes
            fb(20, 23, "    ", "factory"),  # Made.m is inside a function: not a hole
        ],
        "no_final_newline.py": [fb(3, 3, "    ", "last")],
        "one_liners.py": [fb(6, 6, "        ", "Point.double")],  # identity, doc_only, norm skipped
        "semicolons.py": [fb(2, 3, "    ", "swap")],  # semi_doc skipped: code on the docstring line
        "skipped.py": [fb(30, 30, "    ", "real")],  # abstract, NotImplementedError, ..., overloads, pass
        "tabs.py": [fb(3, 7, "\t", "clamp"), fb(12, 12, "\t\t", "Box.size")],
        "tails.py": [
            fb(3, 7, "    ", "pipeline"),
            fb(11, 13, "    ", "exactly_three"),
            fb(17, 23, "    ", "with_blocks"),
            fb(27, 28, "    ", "same_line"),
            fb(32, 35, "    ", "stubbed"),  # setup() makes the body non-trivial
            fb(40, 47, "        ", "Report.render"),
        ],
    },
    # Same functions, but a hole now starts AT the docstring when there is one. Functions
    # without a docstring get exactly the same hole as above.
    "function_body_no_doc": {
        "async_def.py": [
            nd(5, 7, "    ", "fetch"),  # docstring on line 5
            nd(12, 13, "        ", "Client.get"),
            nd(16, 17, "        ", "Client.stream"),
        ],
        "blocks.py": [
            nd(8, 15, "    ", "classify"),  # the only function of the file with a docstring
            nd(19, 23, "    ", "first_even"),
            nd(27, 36, "    ", "read_all"),
            nd(40, 43, "    ", "countdown"),
            nd(47, 54, "    ", "outer"),
            nd(58, 62, "    ", "dispatch"),
        ],
        "comment_after_docstring.py": [
            nd(2, 7, "    ", "scale"),  # docstring + comment + code
            nd(12, 15, "    ", "total"),  # no docstring: the comment on line 11 stays in the prefix
        ],
        "crlf.py": [nd(5, 5, "        ", "Counter.__init__"), nd(8, 10, "        ", "Counter.add")],
        "decorated_first_statement.py": [nd(5, 10, "    ", "make_logger")],
        "decorated_multiline_signature.py": [nd(14, 16, "    ", "combine")],
        "formfeed.py": [nd(2, 2, "    ", "first"), nd(5, 5, "    ", "second")],
        "multiline_string.py": [nd(2, 8, "    ", "render"), nd(12, 14, "    ", "banner")],
        "nested.py": [
            nd(6, 6, "            ", "Outer.Inner.value"),
            nd(9, 16, "        ", "Outer.method"),
            nd(20, 23, "    ", "factory"),
        ],
        "no_final_newline.py": [nd(2, 3, "    ", "last")],
        "one_liners.py": [nd(6, 6, "        ", "Point.double")],
        "semicolons.py": [
            nd(2, 3, "    ", "swap"),
            nd(7, 8, "    ", "semi_doc"),  # NOT skipped here: the hole starts at the docstring
        ],
        "skipped.py": [nd(29, 30, "    ", "real")],  # parse(x): docstring + pass is still trivial
        "tabs.py": [nd(2, 7, "\t", "clamp"), nd(12, 12, "\t\t", "Box.size")],
        "tails.py": [
            nd(2, 7, "    ", "pipeline"),  # the only docstring in the file
            nd(11, 13, "    ", "exactly_three"),
            nd(17, 23, "    ", "with_blocks"),
            nd(27, 28, "    ", "same_line"),
            nd(32, 35, "    ", "stubbed"),
            nd(40, 47, "        ", "Report.render"),
        ],
    },
    # One hole per if/for/while/try/with statement inside a function, at any depth.
    "block": {
        "async_def.py": [
            bl(12, 13, "        ", "Client.get"),  # async with
            bl(16, 17, "        ", "Client.stream"),  # async for
        ],
        "blocks.py": [
            bl(9, 14, "    ", "classify"),  # the whole if/elif/else chain; no hole at the elif (11)
            bl(19, 23, "    ", "first_even"),  # for ... else
            bl(20, 21, "        ", "first_even"),  # the if inside the for: overlaps on purpose
            bl(28, 35, "    ", "read_all"),
            bl(29, 35, "        ", "read_all"),  # try / except / finally
            bl(30, 31, "            ", "read_all"),  # with, two context managers
            bl(40, 41, "    ", "countdown"),  # while
            bl(42, 42, "    ", "countdown"),  # one-line if: a 1-line hole (the length filter drops it later)
            bl(48, 49, "        ", "outer"),  # in the nested function inner: belongs to outer
            bl(50, 53, "    ", "outer"),  # try / except*
            bl(60, 61, "            ", "dispatch"),  # inside a match case (match itself is not a block)
        ],  # no hole for the module-level `if __name__ == "__main__":` (line 3)
        "comment_after_docstring.py": [bl(5, 6, "    ", "scale"), bl(13, 14, "    ", "total")],
        "crlf.py": [],
        "decorated_first_statement.py": [],
        "decorated_multiline_signature.py": [],
        "formfeed.py": [],
        "multiline_string.py": [],
        "nested.py": [],
        "no_final_newline.py": [],
        "one_liners.py": [],
        "semicolons.py": [],
        "skipped.py": [],
        "tabs.py": [bl(3, 4, "\t", "clamp"), bl(5, 6, "\t", "clamp")],
        "tails.py": [
            bl(18, 19, "    ", "with_blocks"),
            bl(20, 21, "    ", "with_blocks"),
            bl(41, 42, "        ", "Report.render"),
        ],
    },
    # The last 3 statements of bodies with MORE than 3 statements (docstring not counted).
    # Every other fixture only has short functions, hence all the empty lists.
    "tail": {
        "async_def.py": [],
        "blocks.py": [],  # read_all, countdown and outer have exactly 3 statements: too short
        "comment_after_docstring.py": [],  # scale and total: exactly 3 statements
        "crlf.py": [],
        "decorated_first_statement.py": [],
        "decorated_multiline_signature.py": [],
        "formfeed.py": [],
        "multiline_string.py": [],
        "nested.py": [],
        "no_final_newline.py": [],
        "one_liners.py": [],
        "semicolons.py": [],  # swap: 3 statements (2 of them on line 2)
        "skipped.py": [],
        "tabs.py": [],
        "tails.py": [
            tl(5, 7, "    ", "pipeline"),  # 5 statements: the last 3
            # exactly_three: body too short; same_line: the tail would start at `z = y`, mid-line;
            # stubbed: the last 3 are pass / ... / raise NotImplementedError (trivial tail)
            tl(20, 23, "    ", "with_blocks"),  # starts at the `if` block
            tl(43, 47, "        ", "Report.render"),  # starts at the decorator of footer
        ],
    },
    # NOT written by hand: the span is picked by a hash, which can't be computed by hand. These
    # were recorded from scan_statement_spans (seed 0) and each one was checked by hand to be a
    # legal span: inside its function, on statement boundaries, not the whole body, not only
    # placeholders. They pin the choice, so any change in the hashing or ordering shows up here.
    "statement_span": {
        "async_def.py": [sp(6, 6, "    ", "fetch")],  # Client.get, Client.stream: 1 statement
        "blocks.py": [
            sp(15, 15, "    ", "classify"),
            sp(28, 36, "    ", "read_all"),  # the for loop + return (2 of 3 statements)
            sp(40, 42, "    ", "countdown"),
            sp(54, 54, "    ", "outer"),
            sp(62, 62, "    ", "dispatch"),
        ],  # first_even: 1 statement (the for loop), body too short
        "comment_after_docstring.py": [sp(5, 6, "    ", "scale"), sp(15, 15, "    ", "total")],
        "crlf.py": [sp(9, 9, "        ", "Counter.add")],
        "decorated_first_statement.py": [sp(6, 9, "    ", "make_logger")],  # starts at @functools.wraps
        "decorated_multiline_signature.py": [sp(15, 15, "    ", "combine")],
        "formfeed.py": [],
        "multiline_string.py": [sp(3, 7, "    ", "render")],  # the whole multi-line assignment
        "nested.py": [sp(12, 16, "        ", "Outer.method"), sp(20, 22, "    ", "factory")],
        "no_final_newline.py": [],
        "one_liners.py": [],
        "semicolons.py": [
            sp(3, 3, "    ", "swap"),  # the 2 statements of line 2 can only go together: L2 or L3
            sp(8, 8, "    ", "semi_doc"),  # `x = 1` shares the docstring line, so only `return x`
        ],
        "skipped.py": [],
        "tabs.py": [sp(3, 6, "\t", "clamp")],
        "tails.py": [
            sp(7, 7, "    ", "pipeline"),
            sp(13, 13, "    ", "exactly_three"),
            sp(18, 23, "    ", "with_blocks"),
            sp(27, 27, "    ", "same_line"),  # the 4 statements of line 27 together
            sp(32, 32, "    ", "stubbed"),  # every legal span must contain setup()
            sp(40, 42, "        ", "Report.render"),
        ],
    },
}

STRATEGY_FIXTURE_PAIRS = [(s, f) for s in sorted(STRATEGIES) for f in FIXTURE_NAMES]


@pytest.mark.parametrize(("strategy", "fixture"), STRATEGY_FIXTURE_PAIRS)
def test_golden_holes(strategy: str, fixture: str) -> None:
    if fixture not in GOLDEN.get(strategy, {}):
        pytest.fail(f"no golden holes for strategy {strategy!r} on {fixture}: write them in GOLDEN")
    assert STRATEGIES[strategy](read_fixture(fixture)) == GOLDEN[strategy][fixture]


@pytest.mark.parametrize(("strategy", "fixture"), STRATEGY_FIXTURE_PAIRS)
def test_golden_holes_pass_invariants(strategy: str, fixture: str) -> None:
    result = check_source(read_fixture(fixture), strategy)
    assert result is not None, "fixtures must parse"
    assert result[1] == []


@pytest.mark.parametrize(("strategy", "fixture"), STRATEGY_FIXTURE_PAIRS)
def test_scan_matches_strategies(strategy: str, fixture: str) -> None:
    # holes.scan (used by extract.py for its skip reasons) must give exactly the strategy's holes.
    source = read_fixture(fixture)
    found, skips = holes.scan(source, strategy)
    assert found == STRATEGIES[strategy](source)
    assert all(isinstance(s, Skip) for s in skips)
    if strategy not in holes.SCANNERS:
        assert skips == []  # e.g. block: no scan_* function, so no skip reasons


def test_scan_unknown_strategy() -> None:
    with pytest.raises(KeyError):
        holes.scan(MINICALC, "nope")


def test_golden_has_no_stale_entries() -> None:
    for strategy, by_fixture in GOLDEN.items():
        assert strategy in STRATEGIES, f"GOLDEN has holes for unknown strategy {strategy!r}"
        assert sorted(by_fixture) == FIXTURE_NAMES, f"GOLDEN[{strategy!r}] does not match tests/fixtures/"


def test_fixtures_keep_their_special_bytes() -> None:
    # Guards against git (core.autocrlf) or an editor silently rewriting the fixtures, which
    # would make the golden tests pass without testing what they claim. See .gitattributes.
    data = {name: (FIXTURES / name).read_bytes() for name in FIXTURE_NAMES}
    assert data["crlf.py"].count(b"\r\n") == 10
    assert all(b"\r" not in content for name, content in data.items() if name != "crlf.py")
    assert b"\t" in data["tabs.py"]
    assert b"\x0c" in data["formfeed.py"]
    assert not data["no_final_newline.py"].endswith(b"\n")


# ---------------------------------------------------------------- A4: standard library corpus


def stdlib_sources() -> tuple[dict[pathlib.Path, str], int]:
    """Every decodable .py file of the running Python's standard library.

    Returns:
        tuple[dict[pathlib.Path, str], int]: path -> text, and the number of files that could
            not be decoded (some test files have deliberately broken encodings).
    """
    root = pathlib.Path(sysconfig.get_paths()["stdlib"])
    sources, undecodable = {}, 0
    for path in sorted(root.rglob("*.py")):
        if {"site-packages", "dist-packages"} & set(path.parts):
            continue  # third-party packages installed inside the stdlib folder: not the stdlib
        try:
            sources[path] = decode_source(path.read_bytes())[0]
        except (SyntaxError, UnicodeDecodeError):
            undecodable += 1
    return sources, undecodable


@pytest.mark.corpus
@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
def test_corpus_stdlib_zero_violations(strategy: str, capsys: pytest.CaptureFixture[str]) -> None:
    sources, undecodable = stdlib_sources()
    paths = list(sources)
    n_parsed = n_holes = 0
    failures = []
    # One process per CPU core. check_source is a top-level function of plain data, so the
    # worker processes can import and call it. map keeps the input order, so zip is safe.
    with concurrent.futures.ProcessPoolExecutor() as pool:
        results = pool.map(check_source, (sources[p] for p in paths), itertools.repeat(strategy), chunksize=8)
        for path, result in zip(paths, results):
            if result is None:
                continue  # does not parse with this Python (e.g. deliberately broken test files)
            found, violations = result
            n_parsed += 1
            n_holes += len(found)
            failures += [f"{path}: {v}" for v in violations]
    with capsys.disabled():  # show the counts even without -s
        print(f"\n[corpus {strategy}] {n_parsed} files checked "
              f"({len(paths) - n_parsed} unparsable and {undecodable} undecodable skipped), "
              f"{n_holes} holes, {len(failures)} violations")
    assert n_holes > 0, "the corpus test checked nothing"
    assert not failures, "\n".join(failures[:20])
