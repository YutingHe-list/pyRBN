"""Synthetic regressions. Octagon follows Appendix D.1 and the original toy scripts."""

import numpy as np
import torch
from scipy.special import jv
from torch.utils.data import TensorDataset

DIMENSIONS = {
    "octagon": 2,
    "bessel": 1,
    "exp-sin": 2,
    "product": 2,
    "exp-4d": 4,
    "exp-100d": 100,
}


def region_ids(x1, x2):
    """Assign R1 through R8 using the same angular boundaries for labels and metrics."""
    theta = np.arctan2(np.asarray(x2, np.float64), np.asarray(x1, np.float64))
    edges = np.arange(-3, 4) * (np.pi / 4)
    return np.array([5, 6, 7, 8, 1, 2, 3, 4], dtype=np.int8)[
        np.searchsorted(edges, theta, side="right")
    ]


def octagon(x1, x2):
    """Evaluate the eight-sector function on a vector or mesh of coordinates."""
    x1, x2 = np.broadcast_arrays(np.asarray(x1, np.float64), np.asarray(x2, np.float64))
    ids = region_ids(x1, x2)
    radius = np.sqrt(x1**2 + x2**2)
    # Keep the training scripts' rounded rotation constant in R3 for reproducibility.
    u = 0.707 * x1 + 0.707 * x2
    v = 0.707 * x1 - 0.707 * x2
    pi = np.pi
    return np.choose(
        ids - 1,
        [
            np.sin(20 * pi * x1) * np.cos(20 * pi * x2),
            np.sin(12 * pi * x1 * x2),
            np.sin(16 * pi * u) * np.sign(np.cos(10 * pi * v)),
            2 * np.exp(-4 * radius) * np.cos(6 * pi * radius),
            np.sign(x1 * x2 - 0.15) * np.abs(x1 * x2) ** 0.4,
            np.where((np.floor(7 * x1) + np.floor(7 * x2)) % 2 == 0, 1.0, -1.0),
            np.exp(-3 * (x1**2 + x2**2)) * np.sin(10 * pi * x1) * np.cos(10 * pi * x2),
            3 * x1**2 * x2 - x2**3,
        ],
    ).astype(np.float32)


def target(name, inputs):
    x = inputs.astype(np.float64, copy=False)
    if name == "octagon":
        return octagon(*x.T)
    if name == "bessel":
        y = jv(0, 20 * x[:, 0])
    elif name == "exp-sin":
        y = np.exp(np.sin(np.pi * x[:, 0]) + x[:, 1] ** 2)
    elif name == "product":
        y = x[:, 0] * x[:, 1]
    elif name == "exp-4d":
        a, b, c, d = x.T
        y = np.exp(np.sin(a**2 + b**2) + np.sin(c**2 + d**2))
    elif name == "exp-100d":
        y = np.exp(np.mean(np.sin(np.pi * x / 2) ** 2, axis=1))
    else:
        raise ValueError(f"Unknown function {name}")
    return y.astype(np.float32)


def sample(name, n, rng):
    inputs = rng.uniform(-1, 1, (n, DIMENSIONS[name])).astype(np.float32)
    labels = target(name, inputs)
    return TensorDataset(torch.from_numpy(inputs), torch.from_numpy(labels[:, None]))


def training_sets(name, train_size, val_size, seed):
    # Preserve the sequence of training and validation draws in the study.
    rng = np.random.RandomState(seed)
    return sample(name, train_size, rng), sample(name, val_size, rng)


def octagon_grid(resolution=300):
    if resolution < 4:
        raise ValueError("resolution must be at least 4 to cover all eight regions")
    axis = np.linspace(-1, 1, resolution)
    x1, x2 = np.meshgrid(axis, axis)
    points = np.column_stack((x1.ravel(), x2.ravel())).astype(np.float32)
    return torch.from_numpy(points), octagon(x1, x2), region_ids(x1, x2)
