"""Fast checks of the experiment logic. No PyTorch, data, or GPU needed.

Run with: python -m unittest -v test_logic
"""

import contextlib
import io
import math
import tempfile
import unittest
from collections import Counter
from dataclasses import asdict
from itertools import islice
from pathlib import Path

import analyze
import experiment

# Class sizes of the real EuroSAT dataset, in folder order.
CLASS_SIZES = [3000, 3000, 3000, 2500, 2500, 2000, 2500, 3000, 2500, 3000]
LABELS = [label for label, size in enumerate(CLASS_SIZES) for _ in range(size)]

BASE_ACCURACY = {"scratch": 0.5, "frozen": 0.7, "last1": 0.72, "last2": 0.74, "finetune": 0.8}
BEST_RATE = {"scratch": 1.0, "frozen": 0.1, "last1": 0.01, "last2": 0.01, "finetune": 0.0001}


def fake_train(cfg):
    """Stand in for real training, with a known best learning rate and accuracy."""
    accuracy = BASE_ACCURACY[cfg.strategy] + cfg.n_per_class / 10_000 + cfg.seed / 1000
    accuracy -= abs(math.log10(cfg.lr / BEST_RATE[cfg.strategy])) / 100
    result = {
        "config": asdict(cfg),
        "val_acc": accuracy,
        "train_seconds": cfg.steps / 100,
        "diverged": False,
        "trainable_parameters": 5130,
        "history": [
            {"step": step, "train_loss": 1.0, "val_acc": accuracy}
            for step in range(cfg.eval_every, cfg.steps + 1, cfg.eval_every)
        ],
    }
    if cfg.stage == "main":
        result["test_acc"] = accuracy
        result["classes"] = [f"Class{c}" for c in "ABCDEFGHIJ"]
        result["confusion"] = [[90 if r == c else 1 for c in range(10)] for r in range(10)]
    return result


def run_quietly(train_fn, out_dir, **settings):
    with contextlib.redirect_stdout(io.StringIO()):
        return experiment.run_grid(
            train_fn, settings, experiment.SIZES, experiment.SEEDS, out_dir
        )


class SplitTest(unittest.TestCase):
    def test_splits_are_balanced_and_do_not_overlap(self):
        train, val, test = experiment.make_splits(LABELS, 1000, seed=0)
        self.assertEqual((len(train), len(val), len(test)), (10_000, 1000, 5000))
        self.assertEqual(len(set(train) | set(val) | set(test)), 16_000)
        for indices, per_class in ((train, 1000), (val, 100), (test, 500)):
            counts = Counter(LABELS[i] for i in indices)
            self.assertEqual(counts, {label: per_class for label in range(10)})

    def test_only_the_training_images_depend_on_the_seed(self):
        first = experiment.make_splits(LABELS, 50, seed=0)
        second = experiment.make_splits(LABELS, 50, seed=1)
        self.assertEqual(first[1:], second[1:])
        self.assertNotEqual(set(first[0]), set(second[0]))
        self.assertEqual(first, experiment.make_splits(LABELS, 50, seed=0))

    def test_small_training_sets_are_inside_larger_ones(self):
        small = experiment.make_splits(LABELS, 10, seed=2)[0]
        large = experiment.make_splits(LABELS, 200, seed=2)[0]
        self.assertLess(set(small), set(large))

    def test_asking_for_too_many_images_fails(self):
        with self.assertRaises(ValueError):
            experiment.make_splits(LABELS, 1401, seed=0)


class TrainingLogicTest(unittest.TestCase):
    def test_batches_use_every_image_once_per_pass(self):
        batches = list(islice(experiment.batch_stream(range(100), 64, seed=0), 25))
        self.assertEqual({len(batch) for batch in batches}, {64})
        used = [index for batch in batches for index in batch]
        self.assertEqual(Counter(used), {index: 16 for index in range(100)})

    def test_learning_rate_warms_up_then_decays(self):
        factors = [experiment.lr_factor(step, 3000) for step in range(3000)]
        self.assertEqual(max(factors), 1.0)
        self.assertEqual(factors[149], 1.0)
        self.assertEqual(factors[:150], sorted(factors[:150]))
        self.assertEqual(factors[150:], sorted(factors[150:], reverse=True))
        self.assertTrue(0 < factors[0] < 0.01 and 0 < factors[-1] < 0.01)

    def search(self, scores):
        tried = []

        def evaluate(lr):
            tried.append(lr)
            return scores[lr]

        best, reported = experiment.search_lr(evaluate)
        self.assertEqual(sorted(tried), list(reported))
        return best, tried

    def test_search_stops_when_the_best_rate_is_inside_the_grid(self):
        best, tried = self.search({0.001: 0.7, 0.01: 0.9, 0.1: 0.8})
        self.assertEqual((best, len(tried)), (0.01, 3))

    def test_search_extends_past_an_edge_and_respects_the_limits(self):
        best, tried = self.search({0.0001: 0.6, 0.001: 0.9, 0.01: 0.8, 0.1: 0.7})
        self.assertEqual((best, len(tried)), (0.001, 4))
        best, tried = self.search({0.001: 0.1, 0.01: 0.2, 0.1: 0.3, 1.0: 0.4})
        self.assertEqual((best, len(tried)), (1.0, 4))


class GridTest(unittest.TestCase):
    def test_full_grid_then_resume_then_changed_settings(self):
        with tempfile.TemporaryDirectory() as out_dir:
            results = run_quietly(fake_train, out_dir)
            final = [r for r in results if r["config"]["stage"] == "main"]
            search = [r for r in results if r["config"]["stage"] == "tune"]
            self.assertEqual(len(final), 42)
            self.assertGreaterEqual(len(search), 42)
            self.assertEqual(len(list(Path(out_dir, "runs").iterdir())), len(results))
            for run in final:
                self.assertEqual(run["config"]["lr"], BEST_RATE[run["config"]["strategy"]])
            for run in search:
                self.assertEqual(run["config"]["seed"], experiment.TUNE_SEED)
                self.assertNotIn("test_acc", run)

            def must_not_train(cfg):
                self.fail(f"{cfg.run_id} was trained again")

            self.assertEqual(run_quietly(must_not_train, out_dir), results)
            with self.assertRaises(SystemExit):
                run_quietly(must_not_train, out_dir, image_size=128)

    def test_time_estimate(self):
        with tempfile.TemporaryDirectory() as out_dir:
            results = run_quietly(fake_train, out_dir)
        # 14 cells x 6 runs x 3000 steps x 0.01 s
        self.assertAlmostEqual(experiment.estimate_hours(results), 0.7)


class AnalysisTest(unittest.TestCase):
    def test_tables(self):
        with tempfile.TemporaryDirectory() as out_dir:
            run_quietly(fake_train, out_dir)
            cells = analyze.load_cells(out_dir)
            analyze.write_tables(cells, out_dir)
            tables = Path(out_dir, "tables.md").read_text(encoding="utf-8")
            rows = Path(out_dir, "runs.csv").read_text(encoding="utf-8").splitlines()
        self.assertEqual(analyze.find_problems(cells), [])
        self.assertIn("| From scratch | 50.2 ± 0.1 | 50.6 ± 0.1 | 52.1 ± 0.1 | 60.1 ± 0.1 |", tables)
        self.assertIn("| Pretrained, frozen | +20.0 ± 0.0 |", tables)
        self.assertIn("| Last two stages | 5,130 | 74.6 ± 0.1 | 30.0 ± 0.0 |", tables)
        self.assertEqual(len(rows), 43)

    def test_missing_and_diverged_runs_are_reported(self):
        good, bad = {"diverged": False}, {"diverged": True}
        cells = {(s, 10): {0: good, 1: good} for s in experiment.MAIN_STRATEGIES}
        cells["scratch", 10] = {0: bad}
        self.assertEqual(
            analyze.find_problems(cells),
            [
                "scratch, 10 per class: missing seeds [1]",
                "scratch, 10 per class: diverged for seeds [0]",
            ],
        )

    def test_benefit_only_compares_matching_seeds(self):
        cells = {
            ("scratch", 10): {0: {"test_acc": 0.5}, 1: {"test_acc": 0.6}},
            ("finetune", 10): {1: {"test_acc": 0.9}, 2: {"test_acc": 0.1}},
        }
        gains = analyze.pretraining_benefit(cells, "finetune", 10)
        self.assertEqual([round(gain, 6) for gain in gains], [30.0])

    def test_confusion_is_summed_over_seeds(self):
        runs = [{"confusion": [[8, 2], [0, 10]]}, {"confusion": [[6, 4], [10, 0]]}]
        self.assertEqual(
            analyze.confusion_percentages(runs), [[70.0, 30.0], [50.0, 50.0]]
        )


if __name__ == "__main__":
    unittest.main()
