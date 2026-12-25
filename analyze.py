"""Turn finished runs into the tables and figures for the paper.

The tables need only the standard library. The figures also need matplotlib.
"""

import argparse
import csv
import re
from pathlib import Path
from statistics import mean, stdev

from experiment import MAIN_STRATEGIES, PARTIAL_SIZE, grid_cells, load_json

NAMES = {
    "scratch": "From scratch",
    "frozen": "Pretrained, frozen",
    "last1": "Pretrained, last stage trained",
    "last2": "Pretrained, last two stages trained",
    "finetune": "Pretrained, fully fine-tuned",
}
# Experiment 2, ordered by how much of the pretrained network is trained.
UNFREEZING = {
    "frozen": "Final layer",
    "last1": "Last stage",
    "last2": "Last two stages",
    "finetune": "All layers",
}

# Each strategy keeps its color and marker in every figure. The colors are safe
# for color-blind readers, and the markers still work in black and white.
LINES = {
    "scratch": {"color": "#257de0", "marker": "o"},
    "frozen": {"color": "#f47230", "marker": "s"},
    "finetune": {"color": "#00b894", "marker": "^"},
}
BLUES = [
    "#ffffff", "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced",
    "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e",
]
INK, MUTED = "#191919", "#666666"
FIGURE_STYLE = {
    "font.size": 10,
    "axes.titlesize": 10,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.edgecolor": "#b3b3b3",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": "#e6e6e6",
    "legend.frameon": False,
    "savefig.dpi": 200,
}


def load_cells(out_dir):
    """Group the final runs as {(strategy, images per class): {seed: run}}."""
    cells = {}
    for path in sorted((Path(out_dir) / "runs").glob("main_*.json")):
        run = load_json(path)
        config = run["config"]
        cells.setdefault((config["strategy"], config["n_per_class"]), {})[config["seed"]] = run
    if not cells:
        raise SystemExit(f"No final runs found in {Path(out_dir) / 'runs'}")
    return cells


def find_problems(cells):
    """Describe missing and diverged runs, so they are not averaged unnoticed."""
    all_seeds = {seed for runs in cells.values() for seed in runs}
    problems = []
    for strategy, n in grid_cells(sorted({n for _, n in cells})):
        runs = cells.get((strategy, n), {})
        missing = sorted(all_seeds - set(runs))
        diverged = sorted(seed for seed, run in runs.items() if run["diverged"])
        if missing:
            problems.append(f"{strategy}, {n} per class: missing seeds {missing}")
        if diverged:
            problems.append(f"{strategy}, {n} per class: diverged for seeds {diverged}")
    return problems


def accuracies(cells, strategy, n):
    runs = cells.get((strategy, n), {})
    return [100 * runs[seed]["test_acc"] for seed in sorted(runs)]


def pretraining_benefit(cells, strategy, n):
    """Accuracy gain over training from scratch, in points, paired by seed."""
    runs = cells.get((strategy, n), {})
    scratch = cells.get(("scratch", n), {})
    shared_seeds = sorted(runs.keys() & scratch.keys())
    return [100 * (runs[s]["test_acc"] - scratch[s]["test_acc"]) for s in shared_seeds]


def mean_curve(runs):
    """Average validation accuracy at every step that all the runs reached."""
    by_step = {}
    for run in runs:
        for point in run["history"]:
            by_step.setdefault(point["step"], []).append(100 * point["val_acc"])
    return [(step, mean(v)) for step, v in sorted(by_step.items()) if len(v) == len(runs)]


def confusion_percentages(runs):
    """Confusion matrix summed over seeds, as a percentage of each true class."""
    matrices = [run["confusion"] for run in runs]
    total = [[sum(values) for values in zip(*rows)] for rows in zip(*matrices)]
    return [[100 * value / sum(row) for value in row] for row in total]


def spread(values):
    return stdev(values) if len(values) > 1 else 0.0


def plus_minus(values, sign=""):
    """Format as mean ± standard deviation, or only the mean for a single run."""
    if not values:
        return "-"
    text = f"{mean(values):{sign}.1f}"
    return f"{text} ± {stdev(values):.1f}" if len(values) > 1 else text


def markdown_table(title, header, rows):
    lines = [f"## {title}", "", "| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    lines += ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def write_tables(cells, out_dir):
    out_dir = Path(out_dir)
    sizes = sorted({n for _, n in cells})
    size_header = ["Strategy"] + [f"{n:,} per class" for n in sizes]

    def seconds(strategy, n):
        return [run["train_seconds"] for run in cells.get((strategy, n), {}).values()]

    tables = [
        markdown_table(
            "Test accuracy (%, mean ± standard deviation over seeds)",
            size_header,
            [
                [NAMES[s]] + [plus_minus(accuracies(cells, s, n)) for n in sizes]
                for s in MAIN_STRATEGIES
            ],
        ),
        markdown_table(
            "Benefit of pretraining (percentage points over training from scratch)",
            size_header,
            [
                [NAMES[s]] + [plus_minus(pretraining_benefit(cells, s, n), "+") for n in sizes]
                for s in ("frozen", "finetune")
            ],
        ),
        markdown_table(
            "Training time per run (seconds, evaluation excluded)",
            size_header,
            [[NAMES[s]] + [plus_minus(seconds(s, n)) for n in sizes] for s in MAIN_STRATEGIES],
        ),
        markdown_table(
            f"Partial unfreezing at {PARTIAL_SIZE} images per class",
            ["Trained part", "Trained parameters", "Test accuracy (%)", "Training time (s)"],
            [
                [
                    label,
                    f"{next(iter(cells[s, PARTIAL_SIZE].values()))['trainable_parameters']:,}",
                    plus_minus(accuracies(cells, s, PARTIAL_SIZE)),
                    plus_minus(seconds(s, PARTIAL_SIZE)),
                ]
                for s, label in UNFREEZING.items()
                if (s, PARTIAL_SIZE) in cells
            ],
        ),
    ]
    searches = [load_json(p) for p in sorted((out_dir / "learning_rates").glob("*.json"))]
    tables.append(
        markdown_table(
            "Learning-rate search (validation accuracy, %)",
            ["Strategy", "Images per class", "Chosen rate", "All rates tried"],
            [
                [
                    NAMES[search["strategy"]],
                    search["n_per_class"],
                    search["lr"],
                    ", ".join(f"{lr}: {100 * acc:.1f}" for lr, acc in search["val_acc"].items()),
                ]
                for search in searches
            ],
        )
    )
    (out_dir / "tables.md").write_text("\n".join(tables), encoding="utf-8")

    with open(out_dir / "runs.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["strategy", "n_per_class", "seed", "lr", "test_acc", "val_acc", "train_seconds", "diverged"]
        )
        for (strategy, n), runs in sorted(cells.items()):
            for seed, run in sorted(runs.items()):
                writer.writerow(
                    [strategy, n, seed, run["config"]["lr"], run["test_acc"], run["val_acc"],
                     round(run["train_seconds"], 1), run["diverged"]]
                )


def plot_figures(cells, out_dir):
    import matplotlib

    matplotlib.use("Agg")  # write files without opening a window
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update(FIGURE_STYLE)
    figure_dir = Path(out_dir) / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    sizes = sorted({n for _, n in cells})

    def save(fig, name):
        fig.savefig(figure_dir / name)
        plt.close(fig)

    def plot_by_size(name, ylabel, strategies, get_values, zero_line=False):
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        if zero_line:
            ax.axhline(0, color=MUTED, linewidth=1)
        for strategy in strategies:
            points = [(n, get_values(cells, strategy, n)) for n in sizes]
            points = [(n, mean(values), spread(values)) for n, values in points if values]
            if points:
                x, y, error = zip(*points)
                ax.errorbar(
                    x, y, yerr=error, label=NAMES[strategy],
                    linewidth=2, markersize=7, capsize=3, **LINES[strategy],
                )
        ax.set_xscale("log")
        ax.set_xticks(sizes, labels=[f"{n:,}" for n in sizes])
        ax.minorticks_off()
        ax.set_xlabel("Training images per class (log scale)")
        ax.set_ylabel(ylabel)
        ax.legend()
        save(fig, name)

    plot_by_size("accuracy_by_size.png", "Test accuracy (%)", MAIN_STRATEGIES, accuracies)
    plot_by_size(
        "pretraining_benefit.png",
        "Gain over training from scratch\n(percentage points)",
        ("frozen", "finetune"),
        pretraining_benefit,
        zero_line=True,
    )

    # Learning curves: one panel per training-set size.
    fig, axes = plt.subplots(
        1, len(sizes), figsize=(3 * len(sizes), 3.3), sharey=True, squeeze=False,
        layout="constrained",
    )
    for ax, n in zip(axes[0], sizes):
        for strategy in MAIN_STRATEGIES:
            curve = mean_curve(list(cells.get((strategy, n), {}).values()))
            if curve:
                steps, accuracy = zip(*curve)
                ax.plot(
                    steps, accuracy, label=NAMES[strategy],
                    linewidth=2, markersize=5, markevery=4, **LINES[strategy],
                )
        ax.set_title(f"{n:,} images per class")
        ax.set_xlabel("Training step")
    axes[0][0].set_ylabel("Validation accuracy (%)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3)
    save(fig, "learning_curves.png")

    # Experiment 2: how much of the pretrained network to train.
    shown = [s for s in UNFREEZING if (s, PARTIAL_SIZE) in cells]
    if shown:
        values = [accuracies(cells, s, PARTIAL_SIZE) for s in shown]
        means = [mean(v) for v in values]
        fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
        ax.errorbar(
            range(len(shown)), means, yerr=[spread(v) for v in values],
            color=INK, marker="o", markersize=8, linestyle="none", capsize=3,
        )
        for x, y in enumerate(means):
            ax.annotate(f"{y:.1f}", (x, y), xytext=(9, 0), textcoords="offset points", va="center")
        ax.set_xticks(range(len(shown)), labels=[UNFREEZING[s] for s in shown])
        ax.set_xlim(-0.4, len(shown) - 0.4)
        ax.set_xlabel(f"Trained part of the pretrained network ({PARTIAL_SIZE} images per class)")
        ax.set_ylabel("Test accuracy (%)")
        save(fig, "partial_unfreezing.png")

    # Confusion matrices: which classes pretraining helps to separate.
    shown = [s for s in ("scratch", "finetune") if (s, PARTIAL_SIZE) in cells]
    if shown:
        color_map = LinearSegmentedColormap.from_list("blues", BLUES)
        fig, axes = plt.subplots(
            1, len(shown), figsize=(6 * len(shown), 6), sharey=True, squeeze=False,
            layout="constrained",
        )
        for ax, strategy in zip(axes[0], shown):
            runs = list(cells[strategy, PARTIAL_SIZE].values())
            matrix = confusion_percentages(runs)
            image = ax.imshow(matrix, cmap=color_map, vmin=0, vmax=100)
            for row, row_values in enumerate(matrix):
                for column, value in enumerate(row_values):
                    if value >= 1:
                        ax.text(
                            column, row, f"{value:.0f}", ha="center", va="center",
                            fontsize=8, color="white" if value > 60 else INK,
                        )
            # "AnnualCrop" becomes "Annual crop".
            names = [re.sub(r"(?<!^)([A-Z])", r" \1", c).capitalize() for c in runs[0]["classes"]]
            ax.set_xticks(
                range(len(names)), labels=names, rotation=45, ha="right", rotation_mode="anchor"
            )
            ax.set_yticks(range(len(names)), labels=names)
            ax.grid(False)
            ax.set_title(f"{NAMES[strategy]} ({PARTIAL_SIZE} images per class)")
            ax.set_xlabel("Predicted class")
        axes[0][0].set_ylabel("True class")
        fig.colorbar(image, ax=axes, label="Share of true class (%)", shrink=0.7)
        save(fig, "confusion_matrices.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="results", help="the --out-dir given to run_all.py")
    parser.add_argument("--no-figures", action="store_true", help="tables only, no matplotlib")
    args = parser.parse_args()

    cells = load_cells(args.out_dir)
    print(f"Found {sum(len(runs) for runs in cells.values())} final runs in {args.out_dir}")
    for problem in find_problems(cells):
        print(f"WARNING: {problem}")
    write_tables(cells, args.out_dir)
    if not args.no_figures:
        plot_figures(cells, args.out_dir)
    print(f"Saved tables{'' if args.no_figures else ' and figures'} in {args.out_dir}")


if __name__ == "__main__":
    main()
