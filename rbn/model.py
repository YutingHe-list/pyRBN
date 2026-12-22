"""Recursive Basis Networks for vector-valued inputs."""

import random
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .layers import RBNCell


class RBNOutput(NamedTuple):
    prediction: Tensor
    routing_loss: Tensor
    ponder_cost: Tensor
    updates: Tensor
    halting_mass: Tensor


class RBN(nn.Module):
    """A B-spline dictionary and input-dependent composer shared across depth.

    width is [input dimension, recurrent width, output dimension]. The number
    of bases is grid + k. Each basis has dictionary_size coefficient profiles.
    For stochastic-depth training, set train_depths=(low, high). At evaluation
    the model uses depth unless a new depth is passed to forward. With act=True,
    depth instead caps the number of steps available to each sample.
    """

    def __init__(
        self,
        width=(2, 64, 1),
        depth: int = 4,
        grid: int = 9,
        k: int = 3,
        dictionary_size: int = 8,
        *,
        embedding: str = "learned",
        max_depth: int = 256,
        residual: bool = True,
        topk: int | None = None,
        capacity_factor: float = 1.5,
        train_depths: tuple[int, int] | None = None,
        act: bool = False,
        halting_threshold: float = 0.99,
    ):
        super().__init__()
        if len(width) != 3 or any(not isinstance(n, int) or n < 1 for n in width):
            raise ValueError(
                "width must contain three positive integers [input, hidden, output]"
            )
        if min(grid, k, dictionary_size, max_depth) < 1:
            raise ValueError("grid, k, dictionary_size and max_depth must be positive")
        if topk is not None and not 1 <= topk <= dictionary_size:
            raise ValueError("topk must be between 1 and dictionary_size")
        if not 0 < halting_threshold < 1:
            raise ValueError("halting_threshold must be strictly between 0 and 1")
        if capacity_factor < 0:
            raise ValueError("capacity_factor cannot be negative")
        self.depth = depth
        self.max_depth = max_depth if embedding == "learned" else None
        self._check_depth(depth)
        self.train_depths = train_depths
        if train_depths is not None:
            low, high = train_depths
            self._check_depth(low)
            self._check_depth(high)
            if high < low or act:
                raise ValueError("train_depths requires low <= high and act=False")
        self.act = act
        self.halting_threshold = halting_threshold
        inputs, hidden, outputs = width
        self.input_proj = nn.Linear(inputs, hidden)
        self.output_proj = nn.Linear(hidden, outputs)
        self.cell = RBNCell(
            hidden,
            grid,
            k,
            dictionary_size,
            topk,
            capacity_factor,
            residual,
            embedding,
            max_depth,
        )
        self.halting_layer = nn.Sequential(nn.Linear(hidden, 1), nn.Sigmoid()) if act else None

    def _check_depth(self, depth):
        if not isinstance(depth, int) or depth < 1:
            raise ValueError("depth must be a positive integer")
        if self.max_depth is not None and depth > self.max_depth:
            raise ValueError(
                f"depth={depth} exceeds the learned embedding size {self.max_depth}"
            )

    def forward(self, x: Tensor, depth: int | None = None, *, return_info=False):
        """Map [batch, input] to [batch, output]. Request RBNOutput with return_info=True."""
        if x.ndim != 2 or x.size(0) == 0 or x.size(1) != self.input_proj.in_features:
            raise ValueError(
                f"expected a nonempty batch of shape [N, {self.input_proj.in_features}]"
            )
        if depth is None:
            depth = (
                random.randint(*self.train_depths)
                if self.training and self.train_depths
                else self.depth
            )
        self._check_depth(depth)
        state = self.input_proj(x)
        if self.act:
            result = self._adaptive(state, depth)
        else:
            aux = state.new_zeros(())
            for step in range(depth):
                state, penalty = self.cell(state, step)
                aux = aux + penalty
            result = RBNOutput(
                self.output_proj(state),
                aux / depth,
                state.new_zeros(()),
                state.new_full((x.size(0),), depth),
                state.new_ones(x.size(0)),
            )
        return result if return_info else result.prediction

    def _adaptive(self, state, depth):
        """Run the shared cell only for active samples and conserve halting mass."""
        n = state.size(0)
        weighted = torch.zeros_like(state)
        mass = state.new_zeros(n)
        remainders = state.new_zeros(n)
        updates = state.new_zeros(n)
        aux_sum = state.new_zeros(())
        active_steps = 0

        for step in range(depth):
            active = (mass < self.halting_threshold).nonzero(as_tuple=True)[0]
            if active.numel() == 0:
                break
            candidate, penalty = self.cell(state.index_select(0, active), step)
            state = state.index_copy(0, active, candidate)
            aux_sum = aux_sum + penalty * active.numel()
            active_steps += active.numel()
            p = self.halting_layer(candidate).squeeze(1)
            previous = mass.index_select(0, active)
            halt = (previous + p >= self.halting_threshold) | (step == depth - 1)
            remainder = torch.where(halt, 1 - previous, 0.0)
            weight = torch.where(halt, remainder, p)
            weighted = weighted.index_add(0, active, weight[:, None] * candidate)
            mass = mass.index_add(0, active, weight)
            remainders = remainders.index_add(0, active, remainder)
            updates[active] += 1
        return RBNOutput(
            self.output_proj(weighted),
            aux_sum / active_steps,
            (updates + remainders).mean(),
            updates,
            mass,
        )

    def fit(
        self,
        dataset,
        *,
        steps=100,
        lr=1e-3,
        batch=None,
        opt="AdamW",
        ponder_weight=1e-3,
        routing_weight=0.0,
    ):
        """Fit a dataset from create_dataset and return training and test RMSE histories.

        One step is one optimizer update. Select models on a separate validation
        split when benchmarking. The toy study CLI handles this automatically.
        """
        from .utils import fit

        return fit(self, dataset, steps, lr, batch, opt, ponder_weight, routing_weight)

    @torch.no_grad()
    def plot(self, x: Tensor, depth: int | None = None):
        """Plot mean pre-selection probabilities over active samples at each step."""
        import matplotlib.pyplot as plt

        routes = []

        def collect(module, inputs, output):
            routes.append(output.detach().mean((0, 1)).cpu())

        training = self.training
        self.eval()
        hook = self.cell.cell.router.register_forward_hook(collect)
        try:
            result = self(x, depth=depth, return_info=True)
        finally:
            hook.remove()
            self.train(training)
        # K=1 bypasses the router entirely.
        matrix = torch.stack(routes) if routes else torch.ones(int(result.updates.max()), 1)
        fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
        im = ax.imshow(matrix.T.numpy(), origin="lower", aspect="auto", cmap="viridis", vmin=0)
        ax.set(xlabel="Recursive step", ylabel="Profile", title="Average routing probability")
        for set_ticks, count in [(ax.set_xticks, len(matrix)), (ax.set_yticks, matrix.size(1))]:
            ticks = range(0, count, max(1, (count + 11) // 12))
            set_ticks(ticks, [str(i + 1) for i in ticks])
        fig.colorbar(im, ax=ax)
        return fig
