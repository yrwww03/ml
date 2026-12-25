"""Experiment grid, data splits, learning-rate search, and run bookkeeping.

This file uses only the standard library, so it can be tested without PyTorch.
"""

import json
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median

# "trainable" lists the top-level ResNet-18 blocks that are trained.
# None means every layer is trained.
STRATEGIES = {
    "scratch": {"pretrained": False, "trainable": None},
    "frozen": {"pretrained": True, "trainable": ("fc",)},
    "last1": {"pretrained": True, "trainable": ("layer4", "fc")},
    "last2": {"pretrained": True, "trainable": ("layer3", "layer4", "fc")},
    "finetune": {"pretrained": True, "trainable": None},
}
MAIN_STRATEGIES = ("scratch", "frozen", "finetune")  # Experiment 1
PARTIAL_STRATEGIES = ("last1", "last2")  # Experiment 2
PARTIAL_SIZE = 50

SIZES = (10, 50, 200, 1000)  # training images per class
SEEDS = (0, 1, 2)
STEPS = 3000

# The search uses its own seed, so no final run was also used to pick a rate.
TUNE_SEED = 100
LR_EXPONENTS = (-3, -2, -1)
LR_LIMITS = (-4, 0)

SPLIT_SEED = 2026
TEST_PER_CLASS = 500
VAL_PER_CLASS = 100


@dataclass(frozen=True)
class RunConfig:
    stage: str  # "tune" or "main"
    strategy: str
    n_per_class: int
    lr: float
    seed: int
    steps: int = STEPS
    eval_every: int = 150
    batch_size: int = 64
    image_size: int = 224
    weight_decay: float = 1e-4
    amp: bool = True

    @property
    def run_id(self):
        rate = f"_lr{self.lr:g}" if self.stage == "tune" else ""
        return f"{self.stage}_{self.strategy}_n{self.n_per_class:04d}{rate}_s{self.seed}"


def grid_cells(sizes):
    """Every (strategy, images per class) pair in the two experiments."""
    cells = [(strategy, n) for n in sizes for strategy in MAIN_STRATEGIES]
    if PARTIAL_SIZE in sizes:
        cells += [(strategy, PARTIAL_SIZE) for strategy in PARTIAL_STRATEGIES]
    return cells


def make_splits(labels, n_per_class, seed):
    """Return train, validation, and test indices, balanced across classes.

    Validation and test never change. The seed picks the training images, and
    for one seed each smaller training set is contained in the larger ones.
    """
    by_class = {}
    for index, label in enumerate(labels):
        by_class.setdefault(label, []).append(index)

    held_out = TEST_PER_CLASS + VAL_PER_CLASS
    train, val, test = [], [], []
    for label, indices in sorted(by_class.items()):
        if len(indices) < held_out + n_per_class:
            raise ValueError(f"Class {label} has only {len(indices)} images")
        random.Random(f"split-{SPLIT_SEED}-{label}").shuffle(indices)
        test += indices[:TEST_PER_CLASS]
        val += indices[TEST_PER_CLASS:held_out]
        pool = indices[held_out:]
        random.Random(f"train-{seed}-{label}").shuffle(pool)
        train += pool[:n_per_class]
    return train, val, test


def batch_stream(indices, batch_size, seed):
    """Yield batches forever, using every image once per pass over the data."""
    rng = random.Random(f"batches-{seed}")
    queue = []
    while True:
        while len(queue) < batch_size:
            epoch = list(indices)
            rng.shuffle(epoch)
            queue += epoch
        yield queue[:batch_size]
        queue = queue[batch_size:]


def lr_factor(step, total_steps):
    """Linear warmup over the first 5% of steps, then cosine decay to zero."""
    warmup = max(1, total_steps // 20)
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total_steps - warmup)
    return 0.5 * (1 + math.cos(math.pi * progress))


def search_lr(evaluate):
    """Return the best learning rate and the validation accuracy of each one tried.

    If the best rate is at the edge of the grid, the grid grows by one step
    until the best rate is inside it or LR_LIMITS is reached. Every strategy
    follows this same rule.
    """

    def rate(exponent):
        return float(f"1e{exponent}")

    scores = {k: evaluate(rate(k)) for k in LR_EXPONENTS}
    while True:
        best = max(scores, key=lambda k: (scores[k], -k))  # ties: smaller rate
        if best == min(scores) and best > LR_LIMITS[0]:
            extra = best - 1
        elif best == max(scores) and best < LR_LIMITS[1]:
            extra = best + 1
        else:
            return rate(best), {rate(k): scores[k] for k in sorted(scores)}
        scores[extra] = evaluate(rate(extra))


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, payload):
    """Write through a temporary file, so an interrupted run leaves no broken file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    os.replace(temporary, path)


def run_grid(train_fn, settings, sizes, seeds, out_dir):
    """Choose learning rates, then do the final runs. Finished runs are reused.

    train_fn takes a RunConfig and returns a result dictionary.
    """
    out_dir = Path(out_dir)
    cells = grid_cells(sizes)
    results = []

    def run(stage, strategy, n_per_class, lr, seed):
        cfg = RunConfig(stage, strategy, n_per_class, lr, seed, **settings)
        path = out_dir / "runs" / f"{cfg.run_id}.json"
        if path.exists():
            result = load_json(path)
            if result["config"] != asdict(cfg):
                raise SystemExit(
                    f"{path} was made with different settings. "
                    "Use a new --out-dir, or go back to the original settings."
                )
            note = "already done"
        else:
            result = train_fn(cfg)
            save_json(path, result)
            note = f"{result['train_seconds']:.0f} s of training"
        results.append(result)
        split = "test" if stage == "main" else "val"
        warning = "  WARNING: DIVERGED" if result["diverged"] else ""
        print(
            f"  {cfg.run_id}: {split} accuracy {result[split + '_acc']:.1%} ({note}){warning}",
            flush=True,
        )
        return result

    rates = {}
    for i, (strategy, n) in enumerate(cells, start=1):
        print(f"[Learning rate {i}/{len(cells)}] {strategy}, {n} images per class", flush=True)
        lr, scores = search_lr(
            lambda lr: run("tune", strategy, n, lr, TUNE_SEED)["val_acc"]
        )
        rates[strategy, n] = lr
        save_json(
            out_dir / "learning_rates" / f"{strategy}_n{n:04d}.json",
            {"strategy": strategy, "n_per_class": n, "lr": lr, "val_acc": scores},
        )

    # Finish one seed at a time, so a partial experiment still covers every cell.
    final_runs = [(strategy, n, seed) for seed in seeds for strategy, n in cells]
    for i, (strategy, n, seed) in enumerate(final_runs, start=1):
        print(f"[Final run {i}/{len(final_runs)}]", flush=True)
        run("main", strategy, n, rates[strategy, n], seed)
    return results


def estimate_hours(results):
    """Rough training time of the full experiment, from the speed of finished runs."""
    speeds = {}
    for result in results:
        config = result["config"]
        speeds.setdefault(config["strategy"], []).append(
            result["train_seconds"] / config["steps"]
        )
    runs_per_cell = len(LR_EXPONENTS) + len(SEEDS)
    seconds = sum(
        median(speeds[strategy]) * STEPS * runs_per_cell
        for strategy, _ in grid_cells(SIZES)
    )
    return seconds / 3600
