"""RNN baseline for Octagon."""

import math

import torch
from torch import nn


class RNNCell(nn.Module):
    def __init__(
        self,
        features: int,
        max_depth: int = 256,
        base_activation=nn.Tanh,
        residual: bool = True,
    ):
        super().__init__()
        self.features = features
        self.residual = residual

        self.W_x = nn.Linear(features, features, bias=True)
        self.W_h = nn.Linear(features, features, bias=False)

        self.activation = base_activation()

        self.depth_embed = nn.Embedding(max_depth, features)
        nn.init.normal_(self.depth_embed.weight, std=0.02)

        self.reset_parameters()

    @torch.no_grad()
    def reset_parameters(self):
        std = 1.0 / math.sqrt(self.features)
        for name, param in self.named_parameters():
            if "depth_embed" not in name:
                param.uniform_(-std, std)

    def step(self, x: torch.Tensor, h_prev: torch.Tensor, depth_idx: int):
        d = torch.tensor(depth_idx, device=x.device)
        ctx = self.depth_embed(d)

        x_in = x + ctx

        h_new = self.activation(self.W_x(x_in) + self.W_h(h_prev))

        if self.residual:
            h_new = h_new + h_prev

        return h_new


class RNN(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        features: int = 64,
        depth: int = 8,
        max_depth: int = 256,
        base_activation=nn.Tanh,
        residual: bool = True,
    ):
        super().__init__()
        self.default_depth = depth

        self.input_proj = nn.Linear(in_features, features, bias=True)

        self.output_proj = nn.Linear(features, out_features, bias=True)

        self.cell = RNNCell(
            features=features,
            max_depth=max_depth,
            base_activation=base_activation,
            residual=residual,
        )

    def forward(
        self,
        x: torch.Tensor,
        depth: int | None = None,
    ):
        depth = depth if depth is not None else self.default_depth

        x = x.reshape(x.size(0), -1)
        x = self.input_proj(x)

        h = torch.zeros_like(x)

        for d in range(depth):
            h = self.cell.step(x, h, depth_idx=d)

        out = self.output_proj(h)
        return out
