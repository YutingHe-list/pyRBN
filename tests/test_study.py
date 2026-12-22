"""End-to-end smoke runs, regional scores and checkpoint integrity."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from toystudy.__main__ import main
from toystudy.data import DIMENSIONS, octagon, octagon_grid, region_ids, training_sets
from toystudy.evaluation import score, summarize
from toystudy.models import MODELS
from toystudy.training import load_checkpoint, save_checkpoint


class DataTests(unittest.TestCase):
    def test_regions_and_boundaries(self):
        x = np.array([1, 1, 0, -1, -1, -1, -1, 0, 1])
        y = np.array([0, 1, 1, 1, 0, -0.0, -1, -1, -1])
        np.testing.assert_array_equal(region_ids(x, y), [1, 2, 3, 4, 4, 5, 6, 7, 8])
        self.assertAlmostEqual(float(octagon(1.0, -0.5)), -1.375)
        _, target, ids = octagon_grid(300)
        self.assertEqual(target.shape, (300, 300))
        self.assertEqual(set(np.unique(ids)), set(range(1, 9)))
        self.assertTrue(np.isfinite(target).all())

    def test_targets_and_seeds(self):
        for name, dim in DIMENSIONS.items():
            train, val = training_sets(name, 21, 17, seed=11)
            again, _ = training_sets(name, 21, 17, seed=11)
            self.assertEqual(train.tensors[0].shape, (21, dim))
            self.assertEqual(val.tensors[1].shape, (17, 1))
            torch.testing.assert_close(train.tensors[1], again.tensors[1])
            self.assertFalse(torch.equal(train.tensors[0][:17], val.tensors[0]))

    def test_overall_is_point_weighted(self):
        _, target, ids = octagon_grid(13)
        rows = score(target, target + ids, ids, None, 4)
        self.assertAlmostEqual(rows[0]["rmse"], np.sqrt(np.mean(ids**2)), places=5)
        for i, row in enumerate(rows[1:], 1):
            self.assertAlmostEqual(row["rmse"], i, places=5)


class StudyTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_small(self, name, *args):
        folder = self.root / name
        with contextlib.redirect_stdout(io.StringIO()):
            main(
                [
                    "train",
                    "--output",
                    str(folder),
                    "--device",
                    "cpu",
                    "--epochs",
                    "2",
                    "--train-size",
                    "19",
                    "--val-size",
                    "11",
                    "--batch-size",
                    "8",
                    "--width",
                    "6",
                    "--depth",
                    "2",
                    "--resolution",
                    "9",
                    "--eval-batch-size",
                    "7",
                    "--no-plots",
                    *args,
                ]
            )
        return folder

    def test_all_models(self):
        for name in MODELS:
            with self.subTest(model=name):
                path = self.run_small(name, "--model", name)
                report = json.loads((path / "eval/metrics.json").read_text())
                self.assertEqual(len(report["metrics"]), 9)
                self.assertEqual(sum(r["points"] for r in report["metrics"][1:]), 81)
                self.assertTrue(np.isfinite(report["metrics"][0]["rmse"]))
                self.assertEqual("mean_updates" in report["metrics"][0], name.endswith("-act"))
                history = load_checkpoint(path / "last.pt")["history"]
                self.assertEqual(report["val_rmse"], min(row["val_rmse"] for row in history))

    def test_sweep_and_aggregate(self):
        args = ["--train-depths", "2", "3", "--eval-depths", "2", "3", "6"]
        paths = [self.run_small(str(i), "--seed", str(i), *args) / "eval" for i in range(2)]
        result = summarize(paths, self.root / "summary.csv")
        self.assertEqual(len(result), 27)
        self.assertGreaterEqual(result[0]["rmse_high"], result[0]["rmse"])
        with self.assertRaises(ValueError):
            summarize([paths[0], paths[0]], self.root / "duplicate.csv")
        with np.load(paths[0] / "predictions.npz") as arrays:
            self.assertEqual(arrays["prediction_6"].shape, (9, 9))

    def test_eval_only_and_act_profile(self):
        folder = self.run_small("adaptive", "--model", "rbn-act", "--depth", "4")
        output = self.root / "from_checkpoint"
        try:
            from torch.utils.flop_counter import FlopCounterMode
        except ImportError:
            FlopCounterMode = None
        with contextlib.redirect_stdout(io.StringIO()):
            main(
                [
                    "evaluate",
                    str(folder / "best.pt"),
                    "--output",
                    str(output),
                    "--eval-depths",
                    "2",
                    "4",
                    "--resolution",
                    "9",
                    "--device",
                    "cpu",
                    "--no-plots",
                    *(["--count-flops"] if FlopCounterMode else []),
                ]
            )
        report = json.loads((output / "metrics.json").read_text())
        self.assertEqual(len(report["metrics"]), 18)
        if FlopCounterMode:
            costs = report["profile"]["flops_per_input_by_depth"]
            self.assertGreater(costs["2"], 0)
            self.assertGreaterEqual(costs["4"], costs["2"])
        with (
            np.load(output / "predictions.npz") as data,
            np.load(folder / "eval/predictions.npz") as original,
        ):
            np.testing.assert_allclose(
                data["prediction_4"], original["prediction_4"], atol=1e-6
            )
            self.assertTrue((data["updates_2"] <= 2).all())

    def test_additional_tasks_and_optimizers(self):
        for function, opt in [("bessel", "sgd"), ("exp-4d", "lbfgs"), ("exp-100d", "adamw")]:
            with self.subTest(function=function):
                folder = self.run_small(
                    function, "--function", function, "--optimizer", opt, "--scheduler", "none"
                )
                report = json.loads((folder / "eval/metrics.json").read_text())
                self.assertEqual(len(report["metrics"]), 1)
                self.assertEqual(report["metrics"][0]["points"], 11)
                self.assertTrue(np.isfinite(report["metrics"][0]["rmse"]))

    def test_validation_weights_last_partial_batch(self):
        from torch.utils.data import DataLoader, TensorDataset

        from toystudy.training import validate

        x = torch.tensor([[0.0], [0.0], [3.0]])
        loader = DataLoader(TensorDataset(x, torch.zeros_like(x)), batch_size=2)
        result = validate(torch.nn.Identity(), loader, torch.device("cpu"))
        self.assertAlmostEqual(result, np.sqrt(3))

    def test_resume_restores_model_and_random_streams(self):
        args = ["--train-depths", "2", "4", "--save-every", "1"]
        full = self.run_small("full", *args)

        def interrupt(path, state):
            save_checkpoint(path, state)
            if path.name == "last.pt" and state["epoch"] == 1:
                raise InterruptedError

        with (
            patch("toystudy.training.save_checkpoint", side_effect=interrupt),
            self.assertRaises(InterruptedError),
        ):
            self.run_small("part", *args)
        part = self.root / "part"
        with contextlib.redirect_stdout(io.StringIO()):
            main(["resume", str(part), "--device", "cpu", "--resolution", "9", "--no-plots"])
        original, resumed = [load_checkpoint(p / "last.pt") for p in [full, part]]
        self.assertEqual(original["history"], resumed["history"])
        for name, tensor in original["model"].items():
            torch.testing.assert_close(tensor, resumed["model"][name], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
