"""Shared B-spline transformations and depth context for Recursive Basis Networks."""

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class PlainRouter(nn.Module):
    """Predict a distribution over K coefficient profiles for each of T bases."""

    def __init__(self, features: int, bases: int, profiles: int):
        super().__init__()
        self.bases = bases
        self.profiles = profiles
        self.net = nn.Sequential(nn.Linear(features, bases * profiles, bias=False))

    def forward(self, x):
        logits = self.net(x).reshape(x.size(0), self.bases, self.profiles)
        return (logits / math.sqrt(self.profiles)).softmax(dim=-1)


class SinusoidalDepthEncoding(nn.Module):
    """Fixed step encoding, defined even beyond the largest training depth."""

    def __init__(self, width):
        super().__init__()
        if width % 2:
            raise ValueError("sinusoidal encoding needs an even hidden width")
        freq = torch.exp(-math.log(10000.0) * torch.arange(0, width, 2) / width)
        self.register_buffer("inv_freq", freq, persistent=False)

    def forward(self, step):
        angle = step * self.inv_freq
        return torch.cat((angle.sin(), angle.cos()), dim=-1)


def _apply_profiles(tokens, weights, mask):
    """Group variable-length requests for one batched matrix multiplication."""
    padded = tokens.new_zeros(*mask.shape, tokens.size(-1))
    padded[mask] = tokens
    return torch.bmm(padded, weights.transpose(1, 2))[mask]


class RBNLinear(nn.Module):
    """Compose a shared dictionary of shape [output, input, T, K] at each step."""

    def __init__(self, width, grid, k, dictionary_size, topk, capacity_factor):
        super().__init__()
        self.order = k
        self.topk = topk
        self.capacity_factor = capacity_factor
        knots = torch.arange(-k, grid + k + 1) * (2.0 / grid) - 1
        self.register_buffer("grid", knots.expand(width, -1).contiguous())
        self.spline_dictionary = nn.Parameter(
            torch.empty(width, width, grid + k, dictionary_size)
        )
        self.router = PlainRouter(width, grid + k, dictionary_size)
        self.reset_parameters()

    def b_splines(self, x):
        """Cox-de Boor recursion. The resulting shape is [batch, width, grid + k]."""
        grid = self.grid
        x = x.unsqueeze(-1)
        bases = ((x >= grid[:, :-1]) & (x < grid[:, 1:])).to(x.dtype)
        for j in range(1, self.order + 1):
            left = grid[:, : -j - 1]
            right = grid[:, j + 1 :]
            bases = (x - left) / (grid[:, j:-1] - left) * bases[:, :, :-1] + (right - x) / (
                right - grid[:, 1:-j]
            ) * bases[:, :, 1:]
        return bases.contiguous()

    @torch.no_grad()
    def reset_parameters(self):
        width, _, bases, profiles = self.spline_dictionary.shape
        intervals = bases - self.order
        knots = self.grid.T[self.order : -self.order]
        design = self.b_splines(knots).transpose(0, 1)
        # Fit small random values at the interior knots, independently for each profile.
        for profile in range(profiles):
            noise = self.grid.new_empty(intervals + 1, width, width).uniform_(-0.5, 0.5)
            noise = noise * 0.1 / intervals
            coeff = torch.linalg.lstsq(design, noise.transpose(0, 1), driver="gels").solution
            self.spline_dictionary[..., profile].copy_(coeff.permute(2, 0, 1))

    def _sparse(self, bases, probs):
        batch, count, profiles = probs.shape
        width = bases.size(1)
        k = self.topk
        weights, indices = probs.topk(k, dim=-1)
        # Top-1 retains its original softmax probability to carry router gradients.
        if k > 1:
            weights = weights / (weights.sum(-1, keepdim=True) + 1e-9)

        # Each (basis, profile) selects a distinct matrix. Group requests by that pair.
        offsets = torch.arange(count, device=bases.device).view(1, -1, 1) * profiles
        ids = (indices + offsets).flatten()
        order = ids.argsort()
        active, sizes = torch.unique_consecutive(ids[order], return_counts=True)
        rows = order // k
        gates = weights.flatten()[order]
        if self.training and self.capacity_factor > 0:
            limit = max(4, int(batch * k * self.capacity_factor / profiles))
            starts = sizes.cumsum(0) - sizes
            ranks = torch.arange(order.numel(), device=order.device) - starts.repeat_interleave(
                sizes
            )
            keep = ranks < limit
            rows, gates = rows[keep], gates[keep]
            sizes = sizes.clamp_max(limit)

        tokens = bases.transpose(1, 2).reshape(-1, width)[rows] * gates[:, None]
        matrices = self.spline_dictionary.permute(2, 3, 0, 1).reshape(-1, width, width)[active]
        mask = torch.arange(sizes.max().item(), device=rows.device)[None, :] < sizes[:, None]
        if self.training and tokens.requires_grad:
            values = checkpoint(_apply_profiles, tokens, matrices, mask, use_reentrant=False)
        else:
            values = _apply_profiles(tokens, matrices, mask)
        output = values.new_zeros(batch * count, width)
        output.index_add_(0, rows, values)
        return output.view(batch, count, width).sum(1)

    def forward(self, x):
        bases = self.b_splines(x)
        dictionary = self.spline_dictionary
        if dictionary.size(-1) == 1:
            return bases.flatten(1) @ dictionary.flatten(1).T, x.new_zeros(())

        probs = self.router(x)
        if self.topk is not None and self.topk < dictionary.size(-1):
            out = self._sparse(bases, probs)
        else:
            weighted = bases.unsqueeze(-1) * probs.unsqueeze(1)
            out = weighted.flatten(1) @ dictionary.flatten(1).T

        # Optional regularizer from the toy study. Its training weight defaults to zero.
        marginal = probs.mean(0)
        entropy = -(marginal * (marginal + 1e-9).log()).sum(-1).mean()
        conditional = -(probs * (probs + 1e-9).log()).sum(-1).mean()
        return out, 0.01 * conditional - entropy


class RBNCell(nn.Module):
    """Inject step context before composition and keep the residual stream separate."""

    def __init__(
        self,
        width,
        grid,
        k,
        dictionary_size,
        topk,
        capacity_factor,
        residual,
        embedding,
        max_depth,
    ):
        super().__init__()
        self.residual = residual
        if embedding == "learned":
            self.depth_embed = nn.Embedding(max_depth, width)
            nn.init.normal_(self.depth_embed.weight, std=0.02)
        elif embedding == "sinusoidal":
            self.depth_embed = SinusoidalDepthEncoding(width)
        elif embedding == "none":
            self.depth_embed = None
        else:
            raise ValueError("embedding must be learned, sinusoidal or none")
        self.cell = RBNLinear(width, grid, k, dictionary_size, topk, capacity_factor)

    def forward(self, x, step):
        z = x
        if self.depth_embed is not None:
            z = x + self.depth_embed(torch.tensor(step, device=x.device))
        y, aux = self.cell(z)
        return (y + x if self.residual else y), aux
