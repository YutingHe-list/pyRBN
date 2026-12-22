"""Small regression datasets and a notebook-friendly training loop."""

import random

import torch
from torch.nn.functional import mse_loss


def create_dataset(
    f, n_var=2, *, train_num=1000, test_num=1000, ranges=(-1.0, 1.0), seed=0, device="cpu"
):
    """Evaluate a tensor function f on uniform samples. Output keys follow pykan.

    f accepts [N, n_var] and returns [N] or [N, outputs]. Use one common
    (low, high) pair or one pair per input coordinate.
    """
    if min(n_var, train_num, test_num) < 1:
        raise ValueError("input dimension and split sizes must be positive")
    limits = torch.as_tensor(ranges, dtype=torch.get_default_dtype())
    if limits.shape == (2,):
        limits = limits.expand(n_var, 2)
    if limits.shape != (n_var, 2) or (limits[:, 0] >= limits[:, 1]).any():
        raise ValueError("provide an increasing range or one increasing range per input")
    rng = torch.Generator().manual_seed(seed)
    dataset = {}
    for split, size in [("train", train_num), ("test", test_num)]:
        inputs = torch.rand((size, n_var), generator=rng)
        inputs = (limits[:, 0] + inputs * (limits[:, 1] - limits[:, 0])).to(device)
        with torch.no_grad():
            labels = f(inputs)
        if labels.ndim == 1:
            labels = labels[:, None]
        if labels.ndim != 2 or labels.shape[0] != size:
            raise ValueError("f must return one row per example")
        dataset[split + "_input"] = inputs
        dataset[split + "_label"] = labels
    return dataset


def make_optimizer(model, name, lr, weight_decay=0.0):
    name = name.lower()
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9
        )
    if name == "lbfgs":
        from .lbfgs import LBFGS

        return LBFGS(
            model.parameters(),
            lr=lr,
            max_iter=1,
            history_size=10,
            line_search_fn="strong_wolfe",
            tolerance_ys=1e-32,
            tolerance_grad=1e-32,
            tolerance_change=1e-32,
        )
    raise ValueError("opt must be AdamW, SGD or LBFGS")


def fit(model, dataset, steps, lr, batch, opt, ponder_weight, routing_weight):
    param = next(model.parameters())
    x, y, tx, ty = (
        dataset[key].to(param)
        for key in ("train_input", "train_label", "test_input", "test_label")
    )
    for inputs, labels in [(x, y), (tx, ty)]:
        if labels.shape != (len(inputs), model.output_proj.out_features):
            raise ValueError("labels must have shape [batch, output dimension]")
    if steps < 1 or (batch is not None and not 1 <= batch <= len(x)):
        raise ValueError("steps must be positive and batch must lie within the training set")
    optimizer = make_optimizer(model, opt, lr)
    history = {"train_rmse": [], "test_rmse": []}
    for _ in range(steps):
        model.train()
        indices = (
            slice(None) if batch is None else torch.randperm(len(x), device=x.device)[:batch]
        )
        xb, yb = x[indices], y[indices]
        # Every line-search evaluation must use the same depth and samples.
        depth = random.randint(*model.train_depths) if model.train_depths else model.depth

        def closure(xb=xb, yb=yb, depth=depth):
            optimizer.zero_grad(set_to_none=True)
            result = model(xb, depth=depth, return_info=True)
            loss = (
                mse_loss(result.prediction, yb)
                + routing_weight * result.routing_loss
                + ponder_weight * result.ponder_cost
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("non-finite loss")
            loss.backward()
            return loss

        optimizer.step(closure)
        model.eval()
        with torch.no_grad():
            history["train_rmse"].append(mse_loss(model(xb, depth=depth), yb).sqrt().item())
            history["test_rmse"].append(mse_loss(model(tx), ty).sqrt().item())
    return history
