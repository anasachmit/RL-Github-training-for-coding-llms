"""P1: how a task is shown to the model, and how the model's answer is read back.

A model trained on ONE prompt wording learns that wording along with the task. To avoid it, the
presentation of each prompt is drawn from a small set of variations:

  PromptSpec(format, instruction_id, marker_id, window_tokens)
    format          "fim": the model family's fill-in-the-middle tokens around the hole;
                    "chat": an instruction, the file with a marker where the hole is, and
                    "Write only the missing lines."
                    Which formats are drawn depends on config.yaml's model.kind: a BASE model
                    gets FIM only (it does not follow instructions: given a chat prompt, a base
                    model continues a fake conversation); chat is for INSTRUCT models.
    instruction_id  chat: one of 12 hand-written instructions (0-7 training, 8-11 held out);
                    fim: one of FIM_COMMENTS, a comment line put just above the hole, or none
                    (0-4 training, 0 = no comment; 5-6 held out)
    marker_id       chat: "# TODO: implement" and "<MISSING CODE>" for training, "..." held out;
                    fim: unused (0)
    window_tokens   how much of the file is shown around the hole (config.yaml)

  sample_spec(task_id, step, pool)  -> PromptSpec   fixed by sha256: one spec per GRPO group
  render(task, spec, tokenizer)     -> str          the prompt (for chat: the user message)
  model_input(task, spec, tokenizer)-> str          the exact text sent to the model (chat: wrapped
                                                    in the family's chat template)
  extract_body(raw, task, spec)     -> str          the answer as the hole's lines, or ""
  no_code_cause(raw, task, spec)    -> (cause, detail)   why extract_body found no usable code:
                                                    empty, an echo of the prompt, only comments,
                                                    not Python, unfinished, syntax error
  model_slug(), prompts_slug()      -> str          names for files: per model, and per tokenizer
                                                    series and kind (prompts are shared by every
                                                    size of a series: same tokenizer, same text)

The held-out instructions, comments and marker are never drawn for training: evaluating on them
measures how much the model depends on the training wording.

Everything that depends on the model (its name, family, tokenizer, FIM tokens, stop strings,
token budgets) is read from config.yaml, next to this file.
"""

from __future__ import annotations

import ast
import hashlib
import io
import keyword
import os
import re
import token
import tokenize
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import extract
import yaml
from corpus import TEST_PATH
from extract import Task
from holes import first_line, is_docstring, leading_whitespace, parse, split_lines
from probes import enclosing_function

CONFIG_PATH = Path(__file__).with_name("config.yaml")

INSTRUCTIONS = (
    "Implement the missing lines.",                                          # 0-7: training
    "Fill in the missing code.",
    "Complete the code where it is marked as missing.",
    "Write the code that belongs at the marked location.",
    "Some lines have been removed from this file. Restore them.",
    "Replace the marker with a working implementation.",
    "The marked part of this file is missing. Write it.",
    "Provide the code that should go where the marker is.",
    "Finish the implementation at the marked spot.",                         # 8-11: held out
    "Supply the lines that are missing from this file.",
    "Write the code that the marker stands for.",
    "Fill the gap in the code below.",
)
MARKERS = ("# TODO: implement", "<MISSING CODE>", "...")
# Chat: pool -> (instruction ids, marker ids). The two pools never share an id.
POOLS = {"train": (tuple(range(0, 8)), (0, 1)), "heldout": (tuple(range(8, 12)), (2,))}
# FIM: a comment line just above the hole, or none. Short and code-like: a base model reads it as
# a comment of the file, not as an instruction to obey.
FIM_COMMENTS = (
    None,                                  # 0-4: training (0: no comment at all)
    "Implement the missing lines.",
    "Fill in the missing code.",
    "TODO: implement",
    "Complete the implementation.",
    "Finish the implementation here.",     # 5-6: held out
    "Write the missing code.",
)
FIM_POOLS = {"train": (0, 1, 2, 3, 4), "heldout": (5, 6)}
KINDS = ("base", "instruct")
CHAT_CLOSING = "Write only the missing lines."
OMITTED = "# (lines omitted)\n"  # where the shown file skips lines (not "...": a marker)
ECHO_LINES = 8                    # prefix lines compared when looking for a repeated context
FUNCTION_STRATEGIES = ("function_body", "function_body_no_doc")


@dataclass(frozen=True)
class PromptSpec:
    """How one prompt is presented (see the module docstring).

    Attributes:
        format (str): "fim" or "chat".
        instruction_id (int): chat: index into INSTRUCTIONS; fim: index into FIM_COMMENTS.
        marker_id (int): index into MARKERS (chat only; 0 for fim).
        window_tokens (int): tokens of file context around the hole.
    """
    format: str
    instruction_id: int
    marker_id: int
    window_tokens: int


# ---------------------------------------------------------------- configuration and tokenizer


@lru_cache(maxsize=8)
def _read_config(path: str) -> dict:
    """Parse a YAML config file once per process."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def load_config(path: Path | None = None) -> dict:
    """The model-specific settings.

    Args:
        path (Path | None): a YAML file; None = config.yaml next to this file (a project file,
            versioned with the code, unlike data/ and work/).

    Returns:
        dict: the parsed config (the same object on every call: do not modify it).
    """
    return _read_config(str(path or CONFIG_PATH))


def family_entry(config: dict, table: str) -> object:
    """The entry of the configured model family in one of the config's tables.

    Args:
        config (dict): the config.
        table (str): "fim_tokens" or "stop_strings".

    Returns:
        object: e.g. {"prefix": ..., "suffix": ..., "middle": ...} for fim_tokens.

    Raises:
        KeyError: if the family has no entry, with a message saying what to add.
    """
    family = config["model"]["family"]
    if family not in config.get(table, {}):
        raise KeyError(f"config.yaml: model family {family!r} has no entry in {table}: add one")
    return config[table][family]


def load_tokenizer(config: dict | None = None) -> object:
    """The tokenizer named in the config, from the Hugging Face hub (cached on disk by the hub).

    Args:
        config (dict | None): the config; None = load_config().

    Returns:
        object: something with encode(text, add_special_tokens=False) (see count_tokens).
    """
    from tokenizers import Tokenizer  # imported here: only callers that count tokens need it

    tokenizer = Tokenizer.from_pretrained((config or load_config())["model"]["tokenizer"])
    # tokenizers >= 1.0 encodes with a compiled tokenizer; older versions encode directly.
    return tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer


def model_slug(config: dict | None = None) -> str:
    """The model's name as it appears in file names, e.g. "Qwen2.5-Coder-1.5B".

    Args:
        config (dict | None): the config; None = load_config().

    Returns:
        str: the part of model.name after the last "/", with anything but letters, digits, ".",
        "_" and "-" replaced by "-".
    """
    name = (config or load_config())["model"]["name"]
    return re.sub(r"[^A-Za-z0-9._-]", "-", name.rsplit("/", 1)[-1])


def prompts_slug(config: dict | None = None) -> str:
    """The name of a prompts file: the tokenizer's series and the model kind, e.g. "Qwen2.5-Coder-base".

    A prompt depends on the tokenizer (the window is measured in its tokens), the family (FIM
    tokens, chat template) and the kind (which formats). Every size of a series shares its
    tokenizer, so Qwen2.5-Coder-1.5B and -3B (base) read the same prompts file.

    Args:
        config (dict | None): the config; None = load_config().

    Returns:
        str: the tokenizer's repo name without its size suffix ("-0.5B"), then "-" and the kind.
    """
    config = config or load_config()
    series = re.sub(r"-\d+(?:\.\d+)?[BbMm]$", "", config["model"]["tokenizer"].rsplit("/", 1)[-1])
    return re.sub(r"[^A-Za-z0-9._-]", "-", f"{series}-{model_kind(config)}")


def model_kind(config: dict) -> str:
    """The configured model kind, "base" or "instruct".

    Raises:
        ValueError: on any other value.
    """
    kind = config["model"].get("kind")
    if kind not in KINDS:
        raise ValueError(f"config.yaml: model.kind must be one of {KINDS}, not {kind!r}")
    return kind


def kind_formats(config: dict) -> list[str]:
    """The prompt formats of the configured model kind (config.yaml prompt.formats).

    Raises:
        ValueError: if the kind has no formats, or a base model is given chat prompts (a base model
            does not follow a conversation: it continues it, or copies the prompt back).
    """
    kind = model_kind(config)
    formats = list(config["prompt"]["formats"].get(kind) or [])
    if not formats:
        raise ValueError(f"config.yaml: prompt.formats has no formats for kind {kind!r}")
    if kind == "base" and "chat" in formats:
        raise ValueError("config.yaml: chat prompts are for instruct models; a base model gets fim only")
    return formats


def count_tokens(tokenizer: object, text: str) -> int:
    """The number of tokens of a text.

    Args:
        tokenizer (object): a `tokenizers` tokenizer (encode returns an Encoding with .ids) or a
            `transformers` one (encode returns a list of ids).
        text (str): the text.

    Returns:
        int: its token count, without special tokens.
    """
    encoded = tokenizer.encode(text, add_special_tokens=False)
    return len(encoded.ids if hasattr(encoded, "ids") else encoded)


# ---------------------------------------------------------------- choosing a presentation


def sample_spec(task_id: str, step: int, pool: str = "train", config: dict | None = None) -> PromptSpec:
    """The presentation of a task at a training step, fixed by sha256 (no random state).

    Call it once per prompt and step: all G completions of a GRPO group must see the same
    prompt, otherwise their rewards are not comparable.

    Args:
        task_id (str): the task.
        step (int): the training step (or any counter: evaluation can use 0).
        pool (str): "train" (instructions 0-7, markers 0-1) or "heldout" (8-11, marker 2).
        config (dict | None): the config; None = load_config().

    Returns:
        PromptSpec: format drawn from the formats of the model kind (kind_formats); for chat an
        instruction and a marker of the pool, for fim a comment of the pool (FIM_POOLS); window
        from prompt.window_tokens.

    Raises:
        ValueError: on an unknown pool or model kind (see kind_formats).
    """
    if pool not in POOLS:
        raise ValueError(f"pool must be one of {sorted(POOLS)}, not {pool!r}")
    config = config or load_config()
    digest = hashlib.sha256(f"{task_id}\n{step}\n{pool}".encode("utf-8")).digest()
    # Three independent numbers from three different slices of the digest.
    numbers = [int.from_bytes(digest[i:i + 8], "big") for i in (0, 8, 16)]
    formats = kind_formats(config)
    fmt = formats[numbers[0] % len(formats)]
    if fmt == "fim":
        comments = FIM_POOLS[pool]
        return PromptSpec(format="fim", instruction_id=comments[numbers[1] % len(comments)], marker_id=0,
                          window_tokens=int(config["prompt"]["window_tokens"]))
    instructions, markers = POOLS[pool]
    return PromptSpec(format=fmt, instruction_id=instructions[numbers[1] % len(instructions)],
                      marker_id=markers[numbers[2] % len(markers)],
                      window_tokens=int(config["prompt"]["window_tokens"]))


def fim_comment(spec: PromptSpec) -> str | None:
    """The text of a FIM spec's comment line, or None (no comment, or not a FIM spec).

    An instruction_id outside FIM_COMMENTS (a FIM spec written before the comments existed, whose
    id meant nothing) also gives None.
    """
    if spec.format != "fim" or not 0 <= spec.instruction_id < len(FIM_COMMENTS):
        return None
    return FIM_COMMENTS[spec.instruction_id]


# ---------------------------------------------------------------- rendering


def import_ranges(source: str) -> list[tuple[int, int]]:
    """The lines of the file's top-level import statements.

    Args:
        source (str): the whole file.

    Returns:
        list[tuple[int, int]]: (first line, last line), 1-based, inclusive, in file order.
    """
    return [(first_line(node), node.end_lineno) for node in parse(source).body
            if isinstance(node, (ast.Import, ast.ImportFrom))]


def window(above: list[str], below: list[str], tokenizer: object, budget: int) -> tuple[int, int]:
    """Choose the lines shown around the hole: above[i:] and below[:j], within `budget` tokens.

    Lines are taken whole, nearest first, alternating above and below; a side stops at its first
    line that does not fit, and the other side goes on with what is left.

    Args:
        above (list[str]): the lines before the hole.
        below (list[str]): the lines after it.
        tokenizer (object): counts the tokens (count_tokens).
        budget (int): tokens for both sides together.

    Returns:
        tuple[int, int]: (i, j).
    """
    i, j, used = len(above), 0, 0
    open_above = open_below = True
    while open_above or open_below:
        if open_above:  # the next line above, if there is one and it fits
            if i > 0 and used + (cost := count_tokens(tokenizer, above[i - 1])) <= budget:
                used, i = used + cost, i - 1
            else:
                open_above = False
        if open_below:
            if j < len(below) and used + (cost := count_tokens(tokenizer, below[j])) <= budget:
                used, j = used + cost, j + 1
            else:
                open_below = False
    return i, j


def file_context(prefix: str, target: str, suffix: str, tokenizer: object, budget: int) -> tuple[str, str]:
    """The file text shown before and after the hole.

    Args:
        prefix (str): the file before the hole.
        target (str): the hole (only used to parse the file for its imports; never shown).
        suffix (str): the file after the hole.
        tokenizer (object): counts the tokens.
        budget (int): tokens of context, both sides together.

    Returns:
        tuple[str, str]: (before, after). before = the imports above the window, an OMITTED
        line where lines are skipped, then the window's lines above the hole; after = the
        window's lines below the hole, then an OMITTED line if the file goes on.
    """
    above, below = split_lines(prefix), split_lines(suffix)
    i, j = window(above, below, tokenizer, budget)
    parts = []
    if i > 0:
        # Imports entirely above the window: shown even when far from the hole, because they tell
        # the model which names exist. Not counted in the budget.
        imports = [(a, b) for a, b in import_ranges(prefix + target + suffix) if b <= i]
        for a, b in imports:
            parts.extend(above[a - 1:b])
        if not imports or imports[-1][1] < i:
            parts.append(OMITTED)
    parts.extend(above[i:])
    after = "".join(below[:j]) + (OMITTED if j < len(below) else "")
    return "".join(parts), after


def render(task: Task, spec: PromptSpec, tokenizer: object, config: dict | None = None) -> str:
    """The prompt of a task (reads its file in work/repos, never writes).

    Args:
        task (Task): the task.
        spec (PromptSpec): the presentation.
        tokenizer (object): counts the window's tokens.
        config (dict | None): the config; None = load_config().

    Returns:
        str: for "fim", the whole prompt: <prefix token> before [comment line] <suffix token> after
        <middle token>, the comment line being the spec's FIM_COMMENTS entry at the hole's
        indentation (none for comment 0); for "chat", the user message (model_input wraps it in
        the family's chat template).

    Raises:
        ValueError: if the task's file is a test file (tests are what judge the answer: they are
            never shown), or the format is unknown.
    """
    if TEST_PATH.search(task.file_path):
        raise ValueError(f"{task.task_id}: {task.file_path} is a test file; tests are never shown")
    config = config or load_config()
    prefix, target, suffix = extract.load_parts(task)
    before, after = file_context(prefix, target, suffix, tokenizer, spec.window_tokens)
    if spec.format == "fim":
        tokens = family_entry(config, "fim_tokens")
        # The comment sits at the hole's indentation, as the last line before it: what follows it
        # in the file is exactly what the model writes.
        comment = "" if (text := fim_comment(spec)) is None else f"{task.indent}# {text}\n"
        return f"{tokens['prefix']}{before}{comment}{tokens['suffix']}{after}{tokens['middle']}"
    if spec.format == "chat":
        if after and not after.endswith("\n"):
            after += "\n"  # the closing fence must start its own line
        return (f"{INSTRUCTIONS[spec.instruction_id]}\n\nFile `{task.file_path}`:\n```python\n"
                f"{before}{task.indent}{MARKERS[spec.marker_id]}\n{after}```\n\n{CHAT_CLOSING}")
    raise ValueError(f"unknown prompt format {spec.format!r}")


def model_input(task: Task, spec: PromptSpec, tokenizer: object, config: dict | None = None) -> str:
    """The exact text the model receives for a task.

    For "fim", render's prompt is already that text. For "chat", render gives the user message,
    and the family's chat template (config.yaml chat_template) wraps it, so that a sampler (vLLM
    on Kaggle) needs nothing but this string.

    Args:
        task (Task): the task.
        spec (PromptSpec): the presentation.
        tokenizer (object): counts the window's tokens.
        config (dict | None): the config; None = load_config().

    Returns:
        str: the model's input.

    Raises:
        KeyError: if the family has no chat template (for a chat spec).
    """
    config = config or load_config()
    prompt = render(task, spec, tokenizer, config)
    if spec.format != "chat":
        return prompt
    # str.replace, not str.format: the message is code, full of braces.
    return family_entry(config, "chat_template").replace("{message}", prompt)


# ---------------------------------------------------------------- reading an answer back


@dataclass(frozen=True)
class HoleContext:
    """What extract_body needs to know about a hole, read once from its file.

    Attributes:
        before (tuple[str, ...]): the last ECHO_LINES non-blank lines before the hole, stripped.
        after (tuple[str, ...]): the first 2 non-blank lines after the hole, stripped.
        function (str | None): the name of the function around the hole.
        skip_docstring (bool): the hole starts after that function's docstring.
        line_ending (str): the line ending of the target's last line ("" at the end of a file
            without a final line break).
    """
    before: tuple[str, ...]
    after: tuple[str, ...]
    function: str | None
    skip_docstring: bool
    line_ending: str


_CONTEXTS: dict[tuple, HoleContext] = {}  # (task_id, target) -> context: G answers per prompt


def hole_context(task: Task) -> HoleContext:
    """The HoleContext of a task (cached: a GRPO group reads G answers of the same task).

    Args:
        task (Task): the task.

    Returns:
        HoleContext: see the class.
    """
    key = (task.task_id, task.target)
    if key not in _CONTEXTS:
        prefix, target, suffix = extract.load_parts(task)
        function, _ = enclosing_function(parse(prefix + target + suffix), task.body_start, task.body_end)
        skip = bool(function and function.body and is_docstring(function.body[0])
                    and task.body_start > function.body[0].end_lineno)
        # The target's own line ending: "" when the hole ends the file without a final line
        # break, so that an answer is never given one the original does not have.
        last = split_lines(target)[-1] if target else "\n"
        if len(_CONTEXTS) > 4096:
            _CONTEXTS.clear()  # a bound on memory, not an LRU: a miss only costs a file read
        _CONTEXTS[key] = HoleContext(
            before=tuple(line.strip() for line in split_lines(prefix) if line.strip())[-ECHO_LINES:],
            after=tuple(line.strip() for line in split_lines(suffix) if line.strip())[:2],
            function=function.name if function else None, skip_docstring=skip,
            line_ending=last[len(last.rstrip("\r\n")):])
    return _CONTEXTS[key]


def cut_at_stop(raw: str, stops: list[str]) -> str:
    """The raw answer up to the first stop string (end-of-text and similar special tokens)."""
    cut = min((i for i in (raw.find(s) for s in stops) if i >= 0), default=len(raw))
    return raw[:cut]


FENCE_LINE = re.compile(r"[ \t]*```")  # a line that opens or closes a markdown fence


def fenced_block(text: str) -> str | None:
    """The content of the first markdown fenced block, or None if there is no fence.

    Fences count only at the start of a line: code often contains ``` inside a string
    (`if "```" in reply:`). When several later fence lines could close the block, the first one
    whose content is code wins; with none, the first one; with no closing fence at all, the
    block runs to the end.

    Args:
        text (str): a chat reply (the caller skips this when the reply is already plain code).

    Returns:
        str | None: the block's content, without the fence lines.
    """
    lines = split_lines(text)
    fences = [i for i, line in enumerate(lines) if FENCE_LINE.match(line)]
    if not fences:
        return None
    blocks = ["".join(lines[fences[0] + 1:end]) for end in fences[1:]]
    if not blocks:
        return "".join(lines[fences[0] + 1:])  # never closed: cut off at the end
    return next((b for b in blocks if is_body(split_lines(b))), blocks[0])


_STRING_STARTS = {getattr(tokenize, name) for name in ("FSTRING_START", "TSTRING_START") if hasattr(tokenize, name)}
_STRING_ENDS = {getattr(tokenize, name) for name in ("FSTRING_END", "TSTRING_END") if hasattr(tokenize, name)}


def line_kinds(lines: list[str]) -> list[str] | None:
    """What each line is: "code" (starts a statement), "comment", "blank", "cont" (continues a
    statement: inside brackets or after a backslash) or "string" (inside a multi-line string).

    Re-indenting needs it: shifting a line inside a triple-quoted string would change the
    string; a continuation or comment line may be less indented than the code and must not
    decide the common indentation.

    Args:
        lines (list[str]): source lines, with their line endings.

    Returns:
        list[str] | None: one kind per line; None if the text does not tokenize (prose, or code
        cut in the middle of a string).
    """
    kinds = ["blank" if not line.strip() else "cont" for line in lines]
    strings: list[tuple[int, int]] = []  # (first row, last row) of each multi-line string, 0-based
    opened: list[int] = []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO("".join(lines)).readline))
    except (tokenize.TokenError, SyntaxError):  # IndentationError is a SyntaxError
        return None
    new_statement, last_row = True, -1
    for tok in tokens:
        if tok.type in (tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER, tokenize.NL):
            continue
        if tok.type == tokenize.NEWLINE:
            new_statement = True
            continue
        row = tok.start[0] - 1
        if tok.type == tokenize.STRING and tok.end[0] > tok.start[0]:
            strings.append((row, tok.end[0] - 1))
        elif tok.type in _STRING_STARTS:
            opened.append(row)
        elif tok.type in _STRING_ENDS and opened:
            strings.append((opened.pop(), tok.end[0] - 1))
        if row != last_row and row < len(kinds):  # the first token of its line
            if tok.type == tokenize.COMMENT:
                kinds[row] = "comment"
            elif new_statement:
                kinds[row] = "code"
        last_row = row
        if tok.type != tokenize.COMMENT:
            new_statement = False
    for first, last in strings:
        for row in range(first + 1, min(last, len(kinds) - 1) + 1):
            kinds[row] = "string"
    return kinds


def shift_indent(lines: list[str], new_indent: str) -> list[str]:
    """Replace the common indentation of the code lines by new_indent.

    Lines inside multi-line strings and blank lines are kept exactly; a comment or continuation
    line less indented than the code is kept as it is.

    Args:
        lines (list[str]): source lines, with their line endings.
        new_indent (str): the indentation to put instead ("" to dedent).

    Returns:
        list[str]: the shifted lines.

    Example:
        >>> shift_indent(["if x:\\n", "    y = 1\\n"], "    ")
        ['    if x:\\n', '        y = 1\\n']
    """
    kinds = line_kinds(lines) or ["blank" if not line.strip() else "code" for line in lines]
    code = [line for line, kind in zip(lines, kinds) if kind == "code"]
    code = code or [line for line, kind in zip(lines, kinds) if kind not in ("blank", "string")]
    margin = os.path.commonprefix([leading_whitespace(line) for line in code]) if code else ""
    return [new_indent + line[len(margin):] if kind not in ("blank", "string") and line.startswith(margin)
            else line for line, kind in zip(lines, kinds)]


def is_body(lines: list[str]) -> bool:
    """Whether lines parse as the statements of a function body (return/yield/await allowed)."""
    if not any(line.strip() for line in lines):
        return False
    shifted = shift_indent(lines, " ")
    try:
        parse("async def _body():\n" + "".join(shifted))
    except (SyntaxError, ValueError):
        return False
    return True


def trim_prose(lines: list[str], max_trim: int = 20) -> list[str]:
    """The longest run of lines that is code, found by dropping lines at both ends (prose).

    Args:
        lines (list[str]): an answer without a fence, e.g. "Here is the code:" + code + "Done."
        max_trim (int): the most lines dropped in total.

    Returns:
        list[str]: the first run (least trimmed, then the earliest) that is_body accepts; the lines
        unchanged if none is found.
    """
    n = len(lines)
    for total in range(1, min(max_trim, n - 1) + 1):
        for head in range(total + 1):
            run = lines[head:n - (total - head)]
            if is_body(run):
                return run
    return lines


def whole_function_body(lines: list[str], name: str, skip_docstring: bool) -> list[str] | None:
    """The body of `def name(...)` when the answer is a whole function (or a whole file).

    Args:
        lines (list[str]): the answer.
        name (str): the function around the hole.
        skip_docstring (bool): leave out the answer's docstring (the hole starts after it).

    Returns:
        list[str] | None: the body lines (dedented to the def's level); None if the answer does
        not define that function in a way that parses.
    """
    header = re.compile(rf"\s*(?:async\s+)?def\s+{re.escape(name)}\s*\(")
    start = next((i for i, line in enumerate(lines) if header.match(line)), None)
    if start is None:
        return None
    for end in range(len(lines), start, -1):  # drop trailing lines (prose, other code) until it parses
        chunk = shift_indent(lines[start:end], "")
        try:
            tree = parse("".join(chunk))
        except (SyntaxError, ValueError):
            continue
        function = tree.body[0] if tree.body else None
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)) or function.name != name:
            continue
        body = function.body
        if skip_docstring and len(body) > 1 and is_docstring(body[0]):
            body = body[1:]
        first = first_line(body[0])
        if first == function.lineno:  # a one-line def: no body lines of its own
            return None
        return chunk[first - 1:function.end_lineno]
    return None


def drop_prefix_echo(lines: list[str], before: tuple[str, ...]) -> list[str]:
    """Drop what the answer repeats of the lines just before the hole, and everything above it.

    The longest run of the last lines of the prefix found in the answer wins (its last
    occurrence). A single repeated line counts only at the very start of the answer: one line
    elsewhere could be a coincidence (a `try:` of the answer's own code).

    Args:
        lines (list[str]): the answer.
        before (tuple[str, ...]): HoleContext.before.

    Returns:
        list[str]: the lines after the echo, or all of them if there is none.
    """
    stripped = [(i, line.strip()) for i, line in enumerate(lines) if line.strip()]
    for k in range(min(len(before), len(stripped)), 0, -1):
        tail = list(before[-k:])
        for p in range(len(stripped) - k, -1, -1):
            if (k >= 2 or p == 0) and [s for _, s in stripped[p:p + k]] == tail:
                return lines[stripped[p + k - 1][0] + 1:]
    return lines


def cut_suffix_echo(lines: list[str], after: tuple[str, ...]) -> list[str]:
    """Cut the answer where it starts repeating the lines that follow the hole.

    Two following lines must match (one if the file has only one left, and only if it is not
    short: `return x` alone could be the answer's own line).

    Args:
        lines (list[str]): the answer.
        after (tuple[str, ...]): HoleContext.after.

    Returns:
        list[str]: the lines before the repetition, or all of them.
    """
    if not after or (len(after) == 1 and len(after[0]) < 10):
        return lines
    stripped = [(i, line.strip()) for i, line in enumerate(lines) if line.strip()]
    for p in range(len(stripped) - len(after) + 1):
        if tuple(s for _, s in stripped[p:p + len(after)]) == after:
            return lines[:stripped[p][0]]
    return lines


def statement_starts(lines: list[str]) -> list[int]:
    """The rows (0-based) where a statement starts, as far as the text tokenizes.

    Unlike line_kinds, a text cut in the middle (an open string or bracket, the usual end of a
    completion stopped at max_tokens) still gives the starts found before the cut. A line dedented
    to a level that was never opened stops the tokenizer with an IndentationError: that line starts
    a statement too, and it is typically where an answer leaves the hole.

    Args:
        lines (list[str]): source lines, with their line endings.

    Returns:
        list[int]: rows in increasing order; comment-only lines and continuation lines are not starts.
    """
    starts, new_statement = [], True
    try:
        for tok in tokenize.generate_tokens(io.StringIO("".join(lines)).readline):
            if tok.type in (tokenize.INDENT, tokenize.DEDENT, tokenize.NL, tokenize.COMMENT, tokenize.ENDMARKER):
                continue
            if tok.type == tokenize.NEWLINE:
                new_statement = True
                continue
            if new_statement:
                starts.append(tok.start[0] - 1)
                new_statement = False
    except IndentationError as e:
        if e.lineno and (not starts or e.lineno - 1 > starts[-1]):
            starts.append(e.lineno - 1)
    except (tokenize.TokenError, SyntaxError):
        pass  # cut inside a string or bracket: the starts before it stand
    return starts


def cut_at_dedent(lines: list[str]) -> list[str]:
    """Cut the answer at its first statement less indented than its first statement.

    A hole is made of whole statements of one body: no line of it starts a statement at a smaller
    indentation than its first line. A completion that goes on after the hole (a base model in FIM
    writes the next method, a decorator, a module-level comment, a new class...) does so at a
    smaller indentation, so that is where the hole ended. Blank lines and comments less indented
    than the answer, just before the cut, belong to what follows and go too.

    Args:
        lines (list[str]): the answer.

    Returns:
        list[str]: the lines before the dedent, or all of them if there is none.
    """
    starts = statement_starts(lines)
    if not starts:
        return lines

    def width(line: str) -> int:
        """The width of a line's indentation (tabs to multiples of 8, as Python counts them)."""
        return len(leading_whitespace(line).expandtabs(8))

    base = width(lines[starts[0]])
    cut = next((row for row in starts[1:] if width(lines[row]) < base), None)
    if cut is None:
        return lines
    kept = lines[:cut]
    while kept and (not kept[-1].strip() or (kept[-1].lstrip().startswith("#") and width(kept[-1]) < base)):
        kept.pop()
    return kept


def strip_blank_edges(lines: list[str]) -> list[str]:
    """The lines without the blank lines at the start and at the end."""
    filled = [i for i, line in enumerate(lines) if line.strip()]
    return lines[filled[0]:filled[-1] + 1] if filled else []


def answer_lines(raw: str, task: Task, spec: PromptSpec, config: dict | None = None) -> list[str]:
    """extract_body's steps before its final check: the answer's lines, not checked, not re-indented.

    Args:
        raw (str): the model's output.
        task (Task): the task.
        spec (PromptSpec): the presentation the answer was given for.
        config (dict | None): the config; None = load_config().

    Returns:
        list[str]: what is left after the cuts and the prose trimming (see extract_body); may be
        empty, or lines that do not parse.
    """
    config = config or load_config()
    context = hole_context(task)
    text = cut_at_stop(raw, family_entry(config, "stop_strings"))
    lines = split_lines(text)
    if spec.format == "chat" and not is_body(lines):  # plain code has no fence (``` is not Python)
        block = fenced_block(text)
        lines = lines if block is None else split_lines(block)
    if context.function and task.strategy in FUNCTION_STRATEGIES:
        body = whole_function_body(lines, context.function, context.skip_docstring)
        lines = body if body is not None else lines
    lines = cut_suffix_echo(cut_at_dedent(drop_prefix_echo(lines, context.before)), context.after)
    lines = strip_blank_edges(lines)
    shown = (MARKERS[spec.marker_id] if spec.format == "chat"
             else None if (comment := fim_comment(spec)) is None else f"# {comment}")
    if lines and shown is not None and lines[0].strip() == shown:
        lines = strip_blank_edges(lines[1:])  # the marker (chat) or comment (fim) repeated above the answer
    if lines and not is_body(lines):
        lines = strip_blank_edges(trim_prose(lines))
    return lines


def extract_body(raw: str, task: Task, spec: PromptSpec, config: dict | None = None) -> str:
    """Turn a model's raw answer into the hole's lines, ready for reward.score.

    Steps: cut at the first stop string; for a chat answer that is not plain code, keep the first
    ``` fenced block if there is one (a FIM middle is code: a fence in it belongs to a ramble);
    for a function-body hole, if the answer is the whole function, keep its body; drop a repeated
    prefix and what comes before it; cut at the first statement less indented than the answer's
    first (cut_at_dedent: the answer went on past the hole); cut at a repeated suffix; drop a
    leading marker line (chat) or comment line (fim) the prompt showed, and blank edges; if what
    is left is not code, trim prose lines at both ends; then move the code to the hole's
    indentation (task.indent).

    Args:
        raw (str): the model's output (for fim, the middle; for chat, the whole reply).
        task (Task): the task (its file is read once, then cached).
        spec (PromptSpec): the presentation the answer was given for.
        config (dict | None): the config; None = load_config().

    Returns:
        str: the body (whole lines, ending with a line break), or "" if nothing usable is left:
        no code, or code that does not parse as statements (every valid hole body does).

    Example:
        For the toy task `mean`, the chat reply "Here you go:\\n```python\\nif not xs:\\n ..."
        gives "    if not xs:\\n ...": the fence content, re-indented by 4 spaces.
    """
    lines = answer_lines(raw, task, spec, config)
    if not is_body(lines):
        return ""  # no code left, or code that does not parse: unusable (its reward would be 0)
    context = hole_context(task)  # cached: the task's file is read once
    lines = shift_indent(lines, task.indent)
    if not context.line_ending:  # the hole ends the file, which has no final line break
        lines[-1] = lines[-1].rstrip("\r\n")
    elif not lines[-1].endswith(("\n", "\r")):
        lines[-1] += context.line_ending
    return "".join(lines)


# ---------------------------------------------------------------- why there is no usable code

NO_CODE_CAUSES = ("empty", "only an echo of the prompt", "only comments", "not Python (prose or another language)",
                  "unfinished (open bracket, string or block at the end)", "syntax error")
# Ways to make one line of a longer statement parse on its own (see looks_like_python).
LINE_WRAPS = ("{}", "({})", "[{}]", "{{{}}}", "f({})", "{})", "{}]", "{}}}", "{} pass", "{}\n pass", "{}:\n pass",
              "if 1:\n pass\n{}\n pass", "try:\n pass\n{}\n pass")
KEYWORDS = frozenset(keyword.kwlist) | frozenset(keyword.softkwlist)


def looks_like_python(line: str) -> bool:
    """Whether one line could be part of Python code, even wrong code, rather than prose.

    A line of a longer statement does not parse alone (`"a": 1,` of a dict, `foo(` that opens a
    call, `else:`), so it is also tried inside brackets, with a closing bracket, as a block header
    with a body (also with the `:` a model forgot), and after an `if` or a `try`. A line that
    still fails is Python with a mistake if Python can tokenize it and it does not start with two
    plain words ("return x if y else raise E" is code; "Here is the code", "Get-Item $x | `"
    and Chinese prose are not: Python never starts a statement with two names unless the first
    is a keyword).

    Args:
        line (str): one line.

    Returns:
        bool: True for code (blank lines, comments and lone brackets included).
    """
    text = line.strip()
    if not text or text.startswith("#") or all(c in ")]},:; " for c in text):
        return True
    for wrap in LINE_WRAPS:
        try:
            ast.parse(wrap.format(text))
        except (SyntaxError, ValueError):
            continue
        return True
    tokens = []
    try:
        for t in tokenize.generate_tokens(io.StringIO(text).readline):
            if t.type not in (tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER, tokenize.COMMENT):
                tokens.append(t)
    except tokenize.TokenError as e:
        if "unterminated string" in str(e):
            return False  # a quote Python cannot close on this line: an apostrophe in prose
        # else an open bracket or triple-quoted string at the end: the tokens read so far decide
    except SyntaxError:
        return False
    if any(t.type == tokenize.ERRORTOKEN or t.type == tokenize.OP and t.string not in token.EXACT_TOKEN_TYPES
           for t in tokens):
        return False  # characters that are not Python: `, $, ?...
    two_names = len(tokens) >= 2 and tokens[0].type == tokens[1].type == tokenize.NAME
    return not (two_names and tokens[0].string not in KEYWORDS)


def no_code_cause(raw: str, task: Task, spec: PromptSpec, config: dict | None = None) -> tuple[str, str]:
    """Why extract_body gives "" for an answer: one of NO_CODE_CAUSES, with a short detail.

    Args:
        raw (str): the model's output.
        task (Task): the task.
        spec (PromptSpec): the presentation the answer was given for.
        config (dict | None): the config; None = load_config().

    Returns:
        tuple[str, str]: (cause, detail), checked in this order:
            "empty": nothing but white space before the first stop string;
            "only an echo of the prompt": the cuts (the repeated code around the hole, the
                comment or marker the prompt showed) leave nothing;
            "only comments": every line left is a comment;
            "unfinished (open bracket, string or block at the end)": a bracket never closed, a
                triple-quoted string never ended, or a block without a body on the last line;
            "not Python (prose or another language)": more than half of the lines left that are
                not comments do not look like Python (looks_like_python); detail: the first one;
            "syntax error": any other parse error; detail: the parser's message and line.
        ("usable", "") if extract_body would in fact find code.

    Example:
        "    # TODO: implement\n" -> ("only comments", ""); "    if x is None\n" -> ("syntax error",
        "expected ':' (line 1)").
    """
    config = config or load_config()
    if not cut_at_stop(raw, family_entry(config, "stop_strings")).strip():
        return "empty", ""
    lines = answer_lines(raw, task, spec, config)
    if is_body(lines):
        return "usable", ""
    code = [line for line in lines if line.strip()]
    if not code:
        return "only an echo of the prompt", ""
    statements = [line for line in code if not line.strip().startswith("#")]
    if not statements:
        return "only comments", ""
    try:
        parse("async def _body():\n" + "".join(shift_indent(lines, " ")))
    except (SyntaxError, ValueError) as e:
        message, row = getattr(e, "msg", str(e)), (getattr(e, "lineno", None) or 1) - 1  # -1: the def line
        message = re.sub(r"on line (\d+)", lambda m: f"on line {int(m.group(1)) - 1}", message)  # same numbering
    else:
        return "syntax error", "does not parse as a function body"
    last = max(i for i, line in enumerate(lines) if line.strip()) + 1
    detail = f"{message} (line {row})"
    if ("was never closed" in message or "unexpected EOF" in message or "unterminated triple-quoted" in message
            or row >= last and "expected an indented block" in message):
        return "unfinished (open bracket, string or block at the end)", detail
    foreign = [line for line in statements if not looks_like_python(line)]
    if len(foreign) > len(statements) / 2:
        return "not Python (prose or another language)", foreign[0].strip()[:80]
    return "syntax error", detail
