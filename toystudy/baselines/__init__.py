"""Comparison models for the Octagon benchmark."""

from .kan import KAN
from .mlp import MLP
from .moe import MoE
from .rnn import RNN
from .ut import UniversalTransformer

__all__ = ["KAN", "MLP", "RNN", "MoE", "UniversalTransformer"]
