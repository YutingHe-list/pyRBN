"""Build all seven models and separate prediction, routing and ACT costs."""

from typing import NamedTuple

from torch import Tensor

from rbn import RBN

from .baselines import KAN, MLP, RNN, MoE, UniversalTransformer
from .data import DIMENSIONS

MODELS = ("rbn", "mlp", "kan", "moe", "rnn", "rbn-act", "ut-act")
RECURRENT = {"rbn", "rnn", "rbn-act", "ut-act"}


def build_model(cfg):
    inputs = DIMENSIONS[cfg.function]
    width = cfg.width
    if cfg.model in {"rbn", "rbn-act"}:
        return RBN(
            width=[inputs, width, 1],
            depth=cfg.depth,
            grid=cfg.grid,
            k=cfg.order,
            dictionary_size=cfg.dictionary_size,
            embedding=cfg.embedding,
            max_depth=cfg.max_depth,
            residual=cfg.residual,
            topk=cfg.topk,
            capacity_factor=cfg.capacity_factor,
            train_depths=cfg.train_depths,
            act=cfg.model == "rbn-act",
            halting_threshold=cfg.halting_threshold,
        )
    if cfg.model == "rnn":
        return RNN(
            inputs,
            1,
            features=width,
            depth=cfg.depth,
            max_depth=cfg.max_depth,
            residual=cfg.residual,
        )
    if cfg.model == "ut-act":
        return UniversalTransformer(
            inputs,
            1,
            features=width,
            depth=cfg.depth,
            max_depth=cfg.max_depth,
            use_layer_embedding=cfg.embedding == "learned",
            halting_threshold=cfg.halting_threshold,
        )
    layers = [inputs] + [width] * cfg.depth + [1]
    if cfg.model == "mlp":
        return MLP(layers)
    if cfg.model == "kan":
        return KAN(layers, grid_size=cfg.grid, spline_order=cfg.order)
    if cfg.model == "moe":
        return MoE(layers, num_experts=cfg.dictionary_size, top_k=2)
    raise ValueError(f"Unknown model {cfg.model}")


class Prediction(NamedTuple):
    values: Tensor
    routing: Tensor
    ponder: Tensor
    updates: Tensor | None = None


def predict(model, x, depth=None):
    zero = x.new_zeros(())
    if isinstance(model, RBN):
        result = model(x, depth=depth, return_info=True)
        return Prediction(
            result.prediction,
            result.routing_loss,
            result.ponder_cost,
            result.updates if model.act else None,
        )
    if isinstance(model, UniversalTransformer):
        values, ponder = model(x, depth=depth)
        return Prediction(values, zero, ponder, model.last_update_counts)
    if isinstance(model, RNN):
        return Prediction(model(x, depth=depth), zero, zero)
    if depth is not None:
        raise ValueError("only recurrent models accept a depth override")
    if isinstance(model, MoE):
        values, routing = model(x)
        return Prediction(values, routing, zero)
    return Prediction(model(x), zero, zero)


def linear_macs(cfg, depth):
    """Analytic matrix multiply-accumulates per input, counting active routes only.

    Excludes basis evaluation, additions, activations, normalization and padding.
    This is a model-level estimate, not a measurement of kernel execution.
    """
    n, d = cfg.width, DIMENSIONS[cfg.function]
    t, profiles = cfg.grid + cfg.order, cfg.dictionary_size
    if cfg.model in {"rbn", "rbn-act"}:
        active = cfg.topk or profiles
        router = n * t * profiles if profiles > 1 else 0
        step = n * n * t * active + router + (n if cfg.model == "rbn-act" else 0)
        return n * (d + 1) + depth * step
    if cfg.model == "rnn":
        return n * (d + 1) + depth * (2 * n**2)
    if cfg.model == "ut-act":
        return n * (d + 1) + depth * (8 * n**2 + n)
    dense = d * n + (cfg.depth - 1) * n**2 + n
    if cfg.model == "kan":
        return dense * (1 + t)
    if cfg.model == "moe":
        return dense * 2 + (d + cfg.depth * n) * profiles
    return dense
