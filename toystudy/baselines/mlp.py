"""MLP baseline for Octagon."""

import itertools

import torch


class MLP(torch.nn.Module):
    def __init__(self, layers_hidden, base_activation=torch.nn.SiLU):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        for idx, (in_features, out_features) in enumerate(itertools.pairwise(layers_hidden)):
            self.layers.append(
                torch.nn.Sequential(
                    torch.nn.Linear(in_features, out_features, bias=True),
                    base_activation() if idx < len(layers_hidden) - 2 else torch.nn.Identity(),
                )
            )

    def forward(self, x: torch.Tensor):
        for layer in self.layers:
            x = layer(x)
        return x
