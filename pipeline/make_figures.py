"""Make the figures of the README and REPORT.md from the pipeline's outputs, in two steps so the
repository keeps the numbers.

  python3 make_figures.py collect   # data/ -> docs/figures/pilot_numbers.json
  python3 make_figures.py plot      # docs/figures/pilot_numbers.json -> docs/figures/*.svg
  python3 make_figures.py           # both

collect runs from the folder that holds data/ (in WSL: ~/repos_for_training) and reads:
  data/candidates.jsonl, data/rejected.jsonl, data/repos.jsonl   corpus.py: repos found, rejected, built
  data/extract_stats.jsonl                                       extract.py: the hole funnel of each repo
  data/exercises.jsonl                                           exercises.py: probes and Q_raw
  data/pilot_summary_<model>.json                                score_completions.py, one per model
The numbers file is committed with the figures: both can be rebuilt without data/ (plot needs
only the numbers), and the numbers of the README and of REPORT.md come from the same file.

plot writes five SVG files (matplotlib, text kept as text so GitHub renders it sharp):
  funnel.svg              from GitHub search results to exercises whose oracle is valid
  learnability.svg        share of tasks where GRPO gets a signal (0 < p_hat < 1), by hole size, per model
  p_hat.svg               the distribution of the pass rate per task over 8 samples, per model
  false_positives.svg     rewarded answers the oracle shows wrong, with and without a probe that
                          fools the tests, per model
  fpr_by_mutation.svg     the same rate by quartile of the mutation score Q_raw, per model
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import textwrap
from pathlib import Path

from corpus import read_jsonl

DATA = Path("data")
FIGURES = Path(__file__).resolve().parent / "docs" / "figures"
NUMBERS = "pilot_numbers.json"
SIZES = ("1-3", "4-7", "8-15", "16+")          # score_completions.SIZE_BUCKETS labels
PROBES = ("no probe passes", "some probe passes")
QUARTILES = ("Q1", "Q2", "Q3", "Q4")
P_HAT_BINS = ("0", "(0, 0.25]", "(0.25, 0.5]", "(0.5, 0.75]", "(0.75, 1)", "1")  # score_completions labels
COLORS = ("#9DBCE3", "#2F5D9B", "#173A66")     # one blue per model, darker for the bigger one
FUNNEL_COLOR, HIGHLIGHT = "#2F5D9B", "#E07B39"
TEXT, MUTED, GRID = "#222222", "#666666", "#E6E6E6"


# ---------------------------------------------------------------- collect


def rejection_group(reason: str) -> str:
    """The group of a corpus.py rejection reason, for the funnel's note.

    Args:
        reason (str): e.g. "heavy dependencies declared: ['torch']", "only 0 stable passing tests".

    Returns:
        str: one of "heavy ML dependencies", "install failed", "too few stable tests",
        "suite slower than the limit", "too many packages", "other".
    """
    if reason.startswith("heavy dependencies"):
        return "heavy ML dependencies"
    if "install" in reason:
        return "install failed"
    if "stable passing tests" in reason:
        return "too few stable tests"
    if reason.startswith("suite takes"):
        return "suite slower than the limit"
    if "packages >" in reason:
        return "too many packages"
    return "other"


def model_size(slug: str) -> float:
    """The parameter count in a model slug, in billions ("Qwen2.5-Coder-1.5B" -> 1.5; unknown -> inf)."""
    found = re.search(r"(\d+(?:\.\d+)?)B$", slug)
    return float(found.group(1)) if found else float("inf")


def pilot_models(data: Path) -> list[str]:
    """The models with a pilot summary in data/, smallest first (backups like *.with_trial excluded).

    Args:
        data (Path): the data folder.

    Returns:
        list[str]: model slugs, e.g. ["Qwen2.5-Coder-1.5B", "Qwen2.5-Coder-3B"].
    """
    slugs = [p.name[len("pilot_summary_"):-len(".json")] for p in data.glob("pilot_summary_*.json")]
    slugs = [s for s in slugs if not re.search(r"\.[A-Za-z_]+$", s)]  # not "<model>.with_trial" (a backup)
    return sorted(slugs, key=lambda s: (model_size(s), s))


def pair(k: int, n: int) -> list[int]:
    """A count and its total, as stored in the numbers file: [k, n]."""
    return [int(k), int(n)]


def model_numbers(summary: dict) -> dict:
    """The few numbers of a pilot summary that the README and the figures use.

    Args:
        summary (dict): a data/pilot_summary_<model>.json.

    Returns:
        dict: n_tasks, n_completions, mean_reward, learnable [k, n], by_size {label: [k, n]},
        histogram {p_hat bin: tasks}, oracle_valid, oracle_excluded {reason: tasks}, fpr
        [disagree, with a verdict], and the same pairs fpr_by_probe {status: ...}, fpr_by_q
        {quartile: ...}, fpr_by_size {label: ...}; q_bounds (five numbers of Q_raw over the
        oracle-valid tasks), cut [cut at max_tokens, known], no_usable_code [k, n],
        no_code_causes {"fim / stop": {cause: k}}. Keys a summary lacks are left empty.
    """
    p_hat, fp = summary["p_hat"], summary["false_positives"]

    def rates(group: dict) -> dict:
        """{label: [disagree, with a verdict]} of a false_positives breakdown."""
        return {label: pair(r["n_disagree"], r["n_with_verdict"]) for label, r in group.items()}

    cut = summary.get("finish_reason", {})
    return {
        "n_tasks": summary["n_tasks"], "n_completions": summary["n_completions"],
        "mean_reward": summary["mean_reward"],
        "learnable": pair(p_hat["n_learnable"], p_hat["n_tasks"]),
        "by_size": {label: pair(s["n_learnable"], s["n_tasks"]) for label, s in p_hat["by_size"].items()},
        "oracle_valid": summary["oracle_validity"]["n_valid"],
        "fpr": pair(fp["overall"]["n_disagree"], fp["overall"]["n_with_verdict"]),
        "fpr_by_probe": rates(fp["by_probe"]),
        "fpr_by_q": rates(fp.get("by_q_quartile", {})),
        "fpr_by_size": rates(fp.get("by_size", {})),
        "q_bounds": summary.get("q_raw_quartile_bounds"),
        "histogram": dict(p_hat.get("histogram", {})),
        "oracle_excluded": dict(summary["oracle_validity"].get("excluded", {})),
        "cut": pair(cut.get("n_length", 0), cut.get("n_known", 0)),
        "no_usable_code": pair(summary["no_usable_code"]["overall"]["n_empty"],
                               summary["no_usable_code"]["overall"]["n"]),
        "no_code_causes": summary["no_usable_code"].get("by_cause", {}),
    }


def collect(data: Path = DATA, models: list[str] | None = None) -> dict:
    """Read the pipeline's outputs and keep the numbers the README and the figures need.

    Args:
        data (Path): the data folder (see the module docstring for the files read).
        models (list[str] | None): model slugs; None = every pilot summary in data/ (pilot_models).

    Returns:
        dict: {"corpus": {...}, "extraction": {...}, "exercises": {...}, "models": {slug: {...}}};
        extraction["checked"] is the number of holes the `pass` check examined (it stops once
        50 holes of a repo are kept), extraction["kept"] those whose tests fail on `pass`.

    Raises:
        FileNotFoundError: if a file is missing.
    """
    def must(name: str) -> list[dict]:
        """The rows of a data file that must exist."""
        path = data / name
        if not path.exists():
            raise FileNotFoundError(f"{path.as_posix()} not found (run from the folder that holds data/)")
        return read_jsonl(path)

    candidates, rejected, repos = must("candidates.jsonl"), must("rejected.jsonl"), must("repos.jsonl")
    stats, exercises = must("extract_stats.jsonl"), must("exercises.jsonl")
    groups: dict[str, int] = {}
    for row in rejected:
        group = rejection_group(str(row.get("reason", "")))
        groups[group] = groups.get(group, 0) + 1
    q_raw = sorted(e["quality"]["Q_raw"] for e in exercises if e.get("quality", {}).get("Q_raw") is not None)
    keys = ("n_holes", "n_length_ok", "n_covered", "n_verified", "n_kept")
    funnel = {key: sum(int(s.get(key, 0)) for s in stats) for key in keys}
    holes_rejected: dict[str, int] = {}
    for s in stats:
        for reason, k in s.get("rejections", {}).items():
            holes_rejected[reason] = holes_rejected.get(reason, 0) + int(k)
    probe_hits: dict[str, int] = {}
    survivors: dict[str, int] = {}
    for e in exercises:
        for probe, value in e.get("probes", {}).items():
            if value == 1.0:
                probe_hits[probe] = probe_hits.get(probe, 0) + 1
        for op in e.get("quality", {}).get("survivors", []):
            survivors[op] = survivors.get(op, 0) + 1

    def by_count(counts: dict[str, int]) -> dict[str, int]:
        """The same counts, the largest first."""
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    slugs = pilot_models(data) if models is None else models
    return {
        "corpus": {"candidates": len(candidates), "rejected": len(rejected), "built": len(repos),
                   "train": sum(1 for r in repos if r.get("split") == "train"),
                   "test": sum(1 for r in repos if r.get("split") == "test"),
                   "rejections": dict(sorted(groups.items(), key=lambda kv: -kv[1]))},
        # n_verified counts the holes the pass-stub check EXAMINED: it stops at max_per_repo kept per repo.
        "extraction": {"repos": len(stats), "holes": funnel["n_holes"], "length_ok": funnel["n_length_ok"],
                       "covered": funnel["n_covered"], "checked": funnel["n_verified"], "kept": funnel["n_kept"],
                       "rejections": by_count(holes_rejected)},
        "exercises": {"n": len(exercises),
                      "probe_fooled": sum(1 for e in exercises if any(v == 1.0 for v in e.get("probes", {}).values())),
                      "probe_hits": by_count(probe_hits), "surviving_mutants": by_count(survivors),
                      "q_raw_median": round(statistics.median(q_raw), 4) if q_raw else None,
                      "q_raw_quartiles": ([round(v, 4) for v in statistics.quantiles(q_raw, n=4, method="inclusive")]
                                          if len(q_raw) >= 2 else None)},
        "models": {slug: model_numbers(json.loads((data / f"pilot_summary_{slug}.json").read_text(encoding="utf-8")))
                   for slug in slugs},
    }


# ---------------------------------------------------------------- plot


def share(k_n: list[int]) -> float:
    """k / n of a [k, n] pair (0 when n is 0)."""
    k, n = k_n
    return k / n if n else 0.0


def setup() -> object:
    """matplotlib with a quiet style and reproducible SVG output; returns pyplot.

    Raises:
        SystemExit: if matplotlib is not installed.
    """
    try:
        import matplotlib
    except ImportError:
        sys.exit("error: plot needs matplotlib (pip install matplotlib)")
    matplotlib.use("Agg")  # no screen needed
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT,
        "axes.edgecolor": MUTED, "xtick.color": TEXT, "ytick.color": MUTED, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 12,
        "axes.titlelocation": "left", "svg.fonttype": "none",  # text as text: sharp, small, searchable
        "svg.hashsalt": "repo2rl",                              # same ids each run: clean git diffs
    })
    return plt


def save(fig: object, path: Path) -> None:
    """Write a figure as SVG without a date in it (so an unchanged figure gives an unchanged file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", bbox_inches="tight", metadata={"Date": None})


def plot_funnel(numbers: dict, path: Path) -> None:
    """Two horizontal funnels: repositories (search -> built -> extracted), then their holes.

    Args:
        numbers (dict): collect's result.
        path (Path): the SVG to write.
    """
    plt = setup()
    corpus, ext, models = numbers["corpus"], numbers["extraction"], numbers["models"]
    valid = next(iter(models.values()))["oracle_valid"] if models else None
    repos = [("found by GitHub search", corpus["candidates"]),
             ("installed, enough stable tests", corpus["built"]),
             ("extracted so far", ext["repos"])]
    holes = [("candidate holes (function bodies)", ext["holes"]),
             ("right length", ext["length_ok"]),
             ("run by at least one test", ext["covered"]),
             ('checked with "pass" (until 50 kept/repo)', ext["checked"]),
             ('kept: the tests fail on "pass"', ext["kept"])]
    if valid is not None:
        holes.append(('oracle tells "pass" apart', valid))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.8),
                                      gridspec_kw={"width_ratios": [1, 1.3], "wspace": 0.75})
    fig.subplots_adjust(top=0.8)
    for ax, rows, title in ((left, repos, "Repositories"), (right, holes, "Holes in the extracted repos")):
        labels, values = [r[0] for r in rows][::-1], [r[1] for r in rows][::-1]
        colors = [FUNNEL_COLOR] * len(values)
        colors[0] = HIGHLIGHT  # the last stage, drawn at the bottom
        bars = ax.barh(labels, values, color=colors, height=0.62)
        for bar, value in zip(bars, values):
            ax.text(bar.get_width() + max(values) * 0.015, bar.get_y() + bar.get_height() / 2, f"{value:,}",
                    va="center", fontsize=10, color=TEXT)
        ax.set_title(title, fontsize=11)
        ax.set_xlim(0, max(values) * 1.18)
        ax.xaxis.set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    rejected = ", ".join(f"{k} {v}" for k, v in corpus["rejections"].items())
    note = (f"Rejected repositories: {rejected}. Built: {corpus['train']} train / {corpus['test']} test "
            "(split by date).")
    fig.suptitle("From GitHub search to verified, ranked exercises", x=0.01, y=0.98, ha="left",
                 fontweight="bold", fontsize=13)
    fig.text(0.01, -0.02, "\n".join(textwrap.wrap(note, 125)), fontsize=8.5, color=MUTED, ha="left", va="top")
    save(fig, path)
    plt.close(fig)


def grouped_bars(ax: object, groups: list[str], series: dict[str, list[list[int]]], label_counts: bool) -> None:
    """Draw one bar per series in each group, with its percentage (and k/n) on top.

    Args:
        ax (object): the matplotlib axes.
        groups (list[str]): the group labels, left to right.
        series (dict): series name -> one [k, n] pair per group.
        label_counts (bool): also write "k/n" under each percentage.
    """
    width = 0.8 / max(1, len(series))
    for j, (name, pairs) in enumerate(series.items()):
        xs = [i - 0.4 + width * (j + 0.5) for i in range(len(groups))]
        values = [100 * share(p) for p in pairs]
        ax.bar(xs, values, width=width * 0.92, color=COLORS[j % len(COLORS)], label=name)
        for x, value, (k, n) in zip(xs, values, pairs):
            text = f"{value:.0f}%" + (f"\n{k}/{n}" if label_counts else "")
            ax.text(x, value + 1.2, text, ha="center", va="bottom", fontsize=8.5, color=TEXT, linespacing=1.1)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{v}%" for v in range(0, 101, 20)])


def plot_learnability(numbers: dict, path: Path) -> None:
    """The share of learnable tasks (0 < p_hat < 1), by hole size and overall, one bar per model.

    Args:
        numbers (dict): collect's result.
        path (Path): the SVG to write.
    """
    plt = setup()
    models = numbers["models"]
    first = next(iter(models.values()))
    groups = [f"{label} lines\n({first['by_size'][label][1]} tasks)" for label in SIZES if label in first["by_size"]]
    groups.append(f"all\n({first['learnable'][1]} tasks)")
    series = {slug: [m["by_size"][label] for label in SIZES if label in first["by_size"]] + [m["learnable"]]
              for slug, m in models.items()}
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    grouped_bars(ax, groups, series, label_counts=False)
    top = max(100 * share(p) for pairs in series.values() for p in pairs)
    ax.set_ylim(0, min(100, top + 15))
    ax.set_title("Where GRPO gets a learning signal: tasks with 0 < pass rate < 1", loc="left", pad=26)
    ax.text(0, 1.025, "8 samples per task; a task every sample passes, or every sample fails, gives zero advantage",
            transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    ax.legend(frameon=False, loc="upper right")
    save(fig, path)
    plt.close(fig)


def plot_false_positives(numbers: dict, path: Path) -> None:
    """Rewarded answers the oracle shows wrong, by probe status and overall, one bar per model.

    Args:
        numbers (dict): collect's result.
        path (Path): the SVG to write.
    """
    plt = setup()
    models = numbers["models"]
    names = {"no probe passes": "no probe fools the tests", "some probe passes": "a probe fools the tests"}
    groups = [names[p] for p in PROBES] + ["all oracle-valid tasks"]
    series = {slug: [m["fpr_by_probe"].get(p, [0, 0]) for p in PROBES] + [m["fpr"]] for slug, m in models.items()}
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    grouped_bars(ax, groups, series, label_counts=True)
    top = max(100 * share(p) for pairs in series.values() for p in pairs)
    ax.set_ylim(0, min(100, top + 18))
    ax.set_title("Rewarded but wrong: answers that pass the tests and fail the oracle", loc="left", pad=26)
    ax.text(0, 1.025, "share of reward-1 answers that behave unlike the original on inputs the tests used "
            "(audit: 38 of 40 are real bugs)", transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    ax.legend(frameon=False, loc="upper right")
    save(fig, path)
    plt.close(fig)


def plot_p_hat(numbers: dict, path: Path) -> None:
    """The distribution of the pass rate per task (p_hat over 8 samples), one bar per model.

    Args:
        numbers (dict): collect's result.
        path (Path): the SVG to write.
    """
    plt = setup()
    models = numbers["models"]
    series = {slug: [pair(m["histogram"].get(b, 0), m["n_tasks"]) for b in P_HAT_BINS] for slug, m in models.items()}
    labels = ["0\n(never)", "(0, 1/4]", "(1/4, 1/2]", "(1/2, 3/4]", "(3/4, 1)", "1\n(always)"]
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.axvspan(0.5, 4.5, color="#F3F6FA", zorder=0)  # the learnable band
    grouped_bars(ax, labels, series, label_counts=False)
    top = max(100 * share(p) for pairs in series.values() for p in pairs)
    ax.set_ylim(0, min(100, top + 12))
    ax.text(2.5, top + 4, "learnable band: GRPO gets a signal", ha="center", fontsize=9, color=MUTED)
    ax.set_title("Pass rate per task over 8 samples", loc="left", pad=26)
    ax.text(0, 1.025, "share of the 544 tasks in each bin; most tasks are never solved, few are always solved",
            transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    ax.legend(frameon=False, loc="upper right")
    save(fig, path)
    plt.close(fig)


def plot_fpr_by_mutation(numbers: dict, path: Path) -> None:
    """Rewarded answers the oracle shows wrong, by quartile of the mutation score Q_raw, per model.

    Args:
        numbers (dict): collect's result.
        path (Path): the SVG to write.
    """
    plt = setup()
    models = numbers["models"]
    first = next(iter(models.values()))
    b = first.get("q_bounds") or [0, 0, 0, 0, 1]
    groups = [f"Q1\nQ_raw <= {b[1]:.2f}", f"Q2\n{b[1]:.2f} - {b[2]:.2f}", f"Q3\n{b[2]:.2f} - {b[3]:.2f}",
              f"Q4\n> {b[3]:.2f}"]
    series = {slug: [m["fpr_by_q"].get(q, [0, 0]) for q in QUARTILES] for slug, m in models.items()}
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    grouped_bars(ax, groups, series, label_counts=True)
    top = max(100 * share(p) for pairs in series.values() for p in pairs)
    ax.set_ylim(0, min(100, top + 18))
    ax.set_title("Rewarded but wrong, by mutation score of the task's tests", loc="left", pad=26)
    ax.text(0, 1.025, "Q_raw = share of small mutations of the original that the tests catch; quartiles over the "
            "oracle-valid tasks", transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom")
    ax.legend(frameon=False, loc="upper right")
    save(fig, path)
    plt.close(fig)


def plot(numbers: dict, folder: Path = FIGURES) -> list[Path]:
    """Write the five figures.

    Args:
        numbers (dict): collect's result.
        folder (Path): where the SVG files go.

    Returns:
        list[Path]: the files written.
    """
    paths = [folder / name for name in ("funnel.svg", "learnability.svg", "p_hat.svg", "false_positives.svg",
                                         "fpr_by_mutation.svg")]
    plot_funnel(numbers, paths[0])
    plot_learnability(numbers, paths[1])
    plot_p_hat(numbers, paths[2])
    plot_false_positives(numbers, paths[3])
    plot_fpr_by_mutation(numbers, paths[4])
    return paths


# ---------------------------------------------------------------- command line


def main(argv: list[str] | None = None) -> None:
    """collect, plot, or both (the default).

    Args:
        argv (list[str] | None): the arguments (default: sys.argv[1:]).
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", nargs="?", choices=("collect", "plot", "all"), default="all")
    p.add_argument("--data", default=str(DATA), help="the data folder (default data/)")
    p.add_argument("--figures", default=str(FIGURES), help="where the numbers and the SVG files go")
    p.add_argument("--models", nargs="*", default=None, help="model slugs (default: every pilot summary)")
    args = p.parse_args(argv)
    folder = Path(args.figures)
    numbers_path = folder / NUMBERS
    if args.step in ("collect", "all"):
        numbers = collect(Path(args.data), args.models)
        folder.mkdir(parents=True, exist_ok=True)
        numbers_path.write_text(json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
        print(f"numbers -> {numbers_path.as_posix()} ({', '.join(numbers['models']) or 'no model'})")
    if args.step in ("plot", "all"):
        if not numbers_path.exists():
            sys.exit(f"error: {numbers_path.as_posix()} not found (run collect first)")
        for path in plot(json.loads(numbers_path.read_text(encoding="utf-8")), folder):
            print(f"figure -> {path.as_posix()}")


if __name__ == "__main__":
    main()
