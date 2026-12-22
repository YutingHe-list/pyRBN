"""Seeded training, selection by validation RMSE, and restartable checkpoints."""

import csv
import json
import math
import random
from argparse import Namespace
from pathlib import Path

import torch
from torch.nn.functional import mse_loss
from torch.utils.data import DataLoader

from rbn.utils import make_optimizer

from .data import training_sets
from .models import build_model, predict


def save_checkpoint(path, data):
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)


def load_checkpoint(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def new_directory(folder):
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"{folder} contains files. Choose a new output directory.")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def make_scheduler(optimizer, cfg):
    if cfg.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs, eta_min=cfg.lr * 1e-3
        )
    if cfg.scheduler == "exponential":
        return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
    return None


def train_batch(model, optimizer, x, y, cfg):
    # Draw once per batch, even if the line search calls the closure several times.
    depth = random.randint(*cfg.train_depths) if cfg.train_depths else None
    stats = []

    def closure():
        optimizer.zero_grad(set_to_none=True)
        result = predict(model, x, depth)
        task = mse_loss(result.values, y)
        loss = task + cfg.routing_weight * result.routing + cfg.ponder_weight * result.ponder
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        loss.backward()
        if cfg.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        if not stats:
            stats.extend((task.detach(), loss.detach()))
        return loss

    optimizer.step(closure)
    return stats


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    squared_error = 0.0
    for x, y in loader:
        values = predict(model, x.to(device)).values
        squared_error += mse_loss(values, y.to(device), reduction="sum").item()
    rmse = math.sqrt(squared_error / len(loader.dataset))
    if not math.isfinite(rmse):
        raise FloatingPointError("non-finite validation RMSE")
    return rmse


def train(folder, cfg, device, resume=False):
    """Run the prescribed schedule. Resume from the latest completed save interval."""
    folder = Path(folder)
    checkpoint = None
    if resume:
        checkpoint = load_checkpoint(folder / "last.pt")
        cfg = Namespace(**checkpoint["config"])
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    training, validation = training_sets(cfg.function, cfg.train_size, cfg.val_size, cfg.seed)
    batches = DataLoader(training, batch_size=cfg.batch_size, shuffle=True)
    val_batches = DataLoader(validation, batch_size=cfg.batch_size)
    model = build_model(cfg).to(device)
    optimizer = make_optimizer(model, cfg.optimizer, cfg.lr, cfg.weight_decay)
    scheduler = make_scheduler(optimizer, cfg)
    start, best, history = 0, math.inf, []
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler"])
        start, best = checkpoint["epoch"], checkpoint["best_rmse"]
        history = checkpoint["history"]
        random.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        if device.type == "cuda" and checkpoint["cuda_rng"] is not None:
            torch.cuda.set_rng_state(checkpoint["cuda_rng"], device)
        del checkpoint
    else:
        new_directory(folder)
        write_json(folder / "config.json", vars(cfg))

    count = sum(p.numel() for p in model.parameters())
    print(f"{cfg.model} | {count:,} parameters | {device} | {folder}", flush=True)
    with (folder / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["epoch", "lr", "train_rmse", "objective", "val_rmse"]
        )
        writer.writeheader()
        writer.writerows(history)
        for epoch in range(start + 1, cfg.epochs + 1):
            model.train()
            task_sum, objective_sum = 0.0, 0.0
            for x, y in batches:
                task, objective = train_batch(model, optimizer, x.to(device), y.to(device), cfg)
                task_sum += float(task) * len(x)
                objective_sum += float(objective) * len(x)
            score = validate(model, val_batches, device)
            row = {
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                "train_rmse": math.sqrt(task_sum / len(training)),
                "objective": objective_sum / len(training),
                "val_rmse": score,
            }
            history.append(row)
            writer.writerow(row)
            stream.flush()
            if scheduler is not None:
                scheduler.step()

            state = {
                "epoch": epoch,
                "config": vars(cfg),
                "model": model.state_dict(),
                "val_rmse": score,
            }
            if score < best:
                best = score
                save_checkpoint(folder / "best.pt", state)
            if epoch in (1, cfg.epochs) or epoch % cfg.save_every == 0:
                save_checkpoint(
                    folder / "last.pt",
                    dict(
                        **state,
                        best_rmse=best,
                        history=history,
                        optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict() if scheduler else None,
                        python_rng=random.getstate(),
                        torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device)
                        if device.type == "cuda"
                        else None,
                    ),
                )
                print(f"Epoch {epoch:4d} | val RMSE {score:.6f} | best {best:.6f}", flush=True)
    return folder / "best.pt"
