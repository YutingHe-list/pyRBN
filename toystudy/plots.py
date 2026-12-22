"""Headless figures for the Octagon evaluation."""

import numpy as np
from matplotlib.figure import Figure


def plot_results(folder, arrays, report, depths):
    cfg = report["config"]
    depth = cfg["depth"] if cfg["depth"] in depths else depths[0]
    target = arrays["target"]
    pred = arrays[f"prediction_{depth}"]
    counts = arrays.get(f"updates_{depth}")
    rows = [r for r in report["metrics"] if r["depth"] == depth]
    limit = np.abs(target).max()
    panels = [
        ("Octagon target", target, "RdBu_r", -limit, limit),
        ("Prediction", pred, "RdBu_r", -limit, limit),
        ("Absolute error", np.abs(pred - target), "magma", 0, None),
    ]
    if counts is not None:
        panels.append(("Stopping depth", counts, "viridis", 1, max(2, depth)))
    fig = Figure(figsize=(3.8 * len(panels), 3.9), layout="constrained")
    axes = fig.subplots(1, len(panels))
    for ax, (title, values, cmap, lo, hi) in zip(axes, panels, strict=True):
        image = ax.imshow(
            values,
            origin="lower",
            extent=(-1, 1, -1, 1),
            vmin=lo,
            vmax=hi,
            cmap=cmap,
            interpolation="nearest",
        )
        ax.set(
            title=title, xlabel="$x_1$", ylabel="$x_2$", xticks=[-1, 0, 1], yticks=[-1, 0, 1]
        )
        fig.colorbar(image, ax=ax, shrink=0.77, pad=0.03)
    fig.suptitle(
        f"{cfg['model'].upper()}    /    depth {depth}    /    RMSE {rows[0]['rmse']:.4f}",
        fontsize=13,
        weight="bold",
    )
    fig.savefig(folder / "octagon.png", dpi=150)

    if counts is not None:
        fig = Figure(figsize=(6.5, 4), layout="constrained")
        ax = fig.subplots()
        for row in rows[1:]:
            x, y = row["mean_updates"], row["rmse"]
            ax.scatter(x, y)
            ax.annotate(row["region"], (x, y), xytext=(5, 4), textcoords="offset points")
        ax.set(
            xlabel="Mean stopping depth",
            ylabel="Regional RMSE",
            title=f"Adaptive computation at depth cap {depth}",
        )
        ax.margins(0.14)
        fig.savefig(folder / "halting.png", dpi=150)

    if len(depths) > 1:
        fig = Figure(figsize=(8.5, 4.5), layout="constrained")
        ax = fig.subplots()
        for row in rows:
            name = row["region"]
            values = [r["rmse"] for r in report["metrics"] if r["region"] == name]
            style = (
                {"color": "black", "linewidth": 2.5, "zorder": 5}
                if name == "overall"
                else {"linewidth": 1.2}
            )
            ax.plot(depths, values, marker=".", label=name, **style)
        if cfg["train_depths"]:
            ax.axvspan(*cfg["train_depths"], alpha=0.1, color="gray", label="Train range")
        ax.set(
            xlabel="Depth cap" if counts is not None else "Inference depth",
            ylabel="Grid RMSE",
            title="Depth sweep with a single checkpoint",
        )
        ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
        fig.savefig(folder / "depths.png", dpi=150)
