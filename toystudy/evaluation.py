"""Evaluate a single checkpoint at one or more depths, always in mini-batches."""

import csv
import json
from argparse import Namespace
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from scipy.stats import t

from .data import octagon_grid, sample
from .models import RECURRENT, build_model, linear_macs, predict
from .training import load_checkpoint, new_directory, write_json


@torch.no_grad()
def infer(model, points, batch_size, depth=None):
    """Return a prediction and, for ACT models, a stopping depth for every point."""
    model.eval()
    device = next(model.parameters()).device
    predictions, counts = [], []
    for x in points.split(batch_size):
        result = predict(model, x.to(device), depth)
        predictions.append(result.values[:, 0].cpu())
        if result.updates is not None:
            counts.append(result.updates.cpu())
    return torch.cat(predictions).numpy(), torch.cat(counts).numpy() if counts else None


def score(target, prediction, ids, updates, depth):
    squared = np.square(prediction.astype(np.float64) - target)
    if not np.isfinite(squared).all():
        raise FloatingPointError("non-finite prediction or target")
    regions = {"overall": np.ones_like(target, dtype=bool)}
    if ids is not None:
        regions.update({f"R{i}": ids == i for i in range(1, 9)})
    rows = []
    for name, mask in regions.items():
        row = {
            "depth": depth,
            "region": name,
            "points": int(mask.sum()),
            "rmse": float(np.sqrt(np.mean(squared[mask]))),
        }
        if updates is not None:
            values = updates[mask]
            row.update(
                mean_updates=float(values.mean()),
                min_updates=int(values.min()),
                max_updates=int(values.max()),
            )
        rows.append(row)
    return rows


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def flop_counter():
    """Use the native operator counter only when the user requests profiling."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError as exc:
        raise ValueError(
            "--count-flops needs torch.utils.flop_counter.FlopCounterMode"
        ) from exc
    return FlopCounterMode(display=False)


def evaluate(
    checkpoint,
    folder,
    device,
    *,
    resolution=300,
    batch_size=2048,
    depths=None,
    plots=True,
    count_flops=False,
):
    state = load_checkpoint(checkpoint)
    cfg = Namespace(**state["config"])
    model = build_model(cfg)
    model.load_state_dict(state["model"])
    model.to(device)
    if depths and cfg.model not in RECURRENT:
        raise ValueError("only recurrent models accept a depth sweep")
    depths = sorted(set(depths or [cfg.depth]))
    if depths[0] < 1:
        raise ValueError("all requested depths must be positive")
    bounded = cfg.model in {"ut-act", "rnn"} or cfg.embedding == "learned"
    if cfg.model in RECURRENT and bounded and depths[-1] > cfg.max_depth:
        raise ValueError(f"maximum depth exceeds the embedding table size {cfg.max_depth}")

    if cfg.function == "octagon":
        points, target, ids = octagon_grid(resolution)
    else:
        # An independent uniform draw for the five additional regression tasks.
        rng = np.random.RandomState((cfg.seed + 1) % 2**32)
        points, labels = sample(cfg.function, cfg.val_size, rng).tensors
        target, ids = labels.numpy().ravel(), None
    folder = new_directory(folder)
    rows = []
    arrays = {"target": target, "inputs": points.numpy()}
    if ids is not None:
        arrays["region"] = ids
    profile = {}
    for depth in depths:
        override = depth if cfg.model in RECURRENT else None
        with flop_counter() if count_flops else nullcontext() as counter:
            pred, counts = infer(model, points, batch_size, override)
        if count_flops:
            profile[str(depth)] = counter.get_total_flops() / len(points)
        pred = pred.reshape(target.shape)
        arrays[f"prediction_{depth}"] = pred
        if counts is not None:
            counts = counts.reshape(target.shape)
            arrays[f"updates_{depth}"] = counts
        metrics = score(target, pred, ids, counts, depth)
        for row in metrics:
            row["linear_macs_per_input"] = linear_macs(cfg, row.get("mean_updates", depth))
        rows.extend(metrics)
        print(f"Depth {depth:3d} | test RMSE {metrics[0]['rmse']:.6f}", flush=True)
    report = {
        "config": vars(cfg),
        "epoch": state["epoch"],
        "val_rmse": state["val_rmse"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "resolution": resolution if ids is not None else None,
        "metrics": rows,
    }
    if count_flops:
        report["profile"] = {
            "counter": "torch.utils.flop_counter.FlopCounterMode",
            "torch": str(torch.__version__),
            "device": str(device),
            "batch_size": batch_size,
            "flops_per_input_by_depth": profile,
        }
    write_json(folder / "metrics.json", report)
    write_rows(folder / "metrics.csv", rows)
    np.savez_compressed(folder / "predictions.npz", **arrays)
    if plots and ids is not None:
        from .plots import plot_results

        plot_results(folder, arrays, report, depths)
    return report


def summarize(folders, output):
    """Aggregate independent seeds only when the other experiment settings match."""
    runs = [
        json.loads((Path(folder) / "metrics.json").read_text(encoding="utf-8"))
        for folder in folders
    ]
    if len(runs) < 2:
        raise ValueError("supply two or more evaluation directories")

    def settings(run):
        return (
            {k: v for k, v in run["config"].items() if k not in ("seed", "save_every")},
            run["resolution"],
            [(row["depth"], row["region"]) for row in run["metrics"]],
        )

    if any(settings(run) != settings(runs[0]) for run in runs):
        raise ValueError("model, data, training settings and evaluated depths must match")
    seeds = [run["config"]["seed"] for run in runs]
    if len(set(seeds)) < len(seeds):
        raise ValueError("each run must have a different seed")
    summary = []
    for group in zip(*(run["metrics"] for run in runs), strict=True):
        first = group[0]
        row = {"depth": first["depth"], "region": first["region"], "runs": len(group)}
        for key in ("rmse", "mean_updates"):
            if key in first:
                values = np.array([r[key] for r in group])
                half = t.ppf(0.975, len(group) - 1) * values.std(ddof=1) / np.sqrt(len(group))
                row[key] = values.mean()
                row[key + "_low"] = values.mean() - half
                row[key + "_high"] = values.mean() + half
        summary.append(row)
    if Path(output).exists():
        raise FileExistsError(f"{output} already exists. Choose a new file.")
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    write_rows(Path(output), summary)
    return summary
