"""Run with python -m toystudy --help."""

import argparse
from pathlib import Path

import torch

from .data import DIMENSIONS
from .evaluation import evaluate, flop_counter, summarize
from .models import MODELS, RECURRENT
from .training import train


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def parser():
    cli = argparse.ArgumentParser(
        prog="python -m toystudy", description="Recursive Basis Networks | Octagon toy study"
    )
    commands = cli.add_subparsers(dest="command", required=True)
    train_cmd = commands.add_parser(
        "train", help="train, select on validation RMSE, then evaluate"
    )
    train_cmd.add_argument(
        "--output", type=Path, required=True, help="new or empty run directory"
    )
    train_cmd.add_argument("--model", choices=MODELS, default="rbn")
    train_cmd.add_argument("--function", choices=DIMENSIONS, default="octagon")
    train_cmd.add_argument("--seed", type=int, default=42)
    train_cmd.add_argument("--train-size", type=positive, default=10000)
    train_cmd.add_argument("--val-size", type=positive, default=2000)
    train_cmd.add_argument("--batch-size", type=positive, default=2048)

    model = train_cmd.add_argument_group("architecture")
    model.add_argument("--width", type=positive, default=64)
    model.add_argument(
        "--depth", type=positive, default=4, help="hidden layers, recursive steps or ACT cap"
    )
    model.add_argument(
        "--grid", type=positive, default=9, help="spline intervals, T = grid + order"
    )
    model.add_argument("--order", type=positive, default=3, help="B-spline order k")
    model.add_argument(
        "--dictionary-size", type=positive, default=8, help="profiles K or MoE experts"
    )
    model.add_argument("--topk", type=positive, help="RBN profiles per basis, default dense")
    model.add_argument(
        "--capacity-factor",
        type=float,
        default=1.5,
        help="sparse training capacity, 0 disables dropping",
    )
    model.add_argument(
        "--embedding",
        choices=("learned", "none", "sinusoidal"),
        help="default learned, or none with --train-depths",
    )
    model.add_argument(
        "--max-depth", type=positive, default=256, help="learned step embedding table size"
    )
    model.add_argument("--no-residual", dest="residual", action="store_false")
    model.add_argument(
        "--train-depths",
        nargs=2,
        type=positive,
        metavar=("LOW", "HIGH"),
        help="sample one integer depth per minibatch, inclusive (RBN only)",
    )
    model.add_argument("--halting-threshold", type=float, default=0.99)

    opt = train_cmd.add_argument_group("optimization")
    opt.add_argument("--epochs", type=positive, default=1800)
    opt.add_argument("--lr", type=float, default=1e-3)
    opt.add_argument("--weight-decay", type=float, default=1e-5)
    opt.add_argument("--optimizer", choices=("adamw", "sgd", "lbfgs"), default="adamw")
    opt.add_argument("--scheduler", choices=("cosine", "exponential", "none"), default="cosine")
    opt.add_argument("--grad-clip", type=float, default=0.0)
    opt.add_argument("--routing-weight", type=float, help="default 0.01 for MoE, 0 otherwise")
    opt.add_argument("--ponder-weight", type=float, default=1e-3)
    opt.add_argument(
        "--save-every", type=positive, default=50, help="save last.pt every N epochs"
    )

    resume = commands.add_parser("resume", help="continue an interrupted run using last.pt")
    resume.add_argument("run", type=Path)
    evaluate_cmd = commands.add_parser(
        "evaluate", help="evaluate saved weights without training"
    )
    evaluate_cmd.add_argument("checkpoint", type=Path)
    evaluate_cmd.add_argument(
        "--output", type=Path, required=True, help="new or empty evaluation directory"
    )

    for cmd in (train_cmd, resume, evaluate_cmd):
        group = cmd.add_argument_group("evaluation and runtime")
        group.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:INDEX")
        group.add_argument(
            "--resolution", type=positive, default=300, help="Octagon grid side length"
        )
        group.add_argument("--eval-batch-size", type=positive, default=2048)
        group.add_argument(
            "--eval-depths", type=positive, nargs="+", help="test depths or ACT caps"
        )
        group.add_argument(
            "--count-flops",
            action="store_true",
            help="profile supported PyTorch operators over the full test set",
        )
        group.add_argument("--no-plots", action="store_true", help="skip PNG files")

    summary = commands.add_parser("summarize", help="aggregate matching evaluations over seeds")
    summary.add_argument(
        "folders", nargs="+", type=Path, help="directories containing metrics.json"
    )
    summary.add_argument("--output", type=Path, required=True, help="new summary CSV file")
    return cli


def configure(args):
    if not 0 <= args.seed < 2**32:
        raise ValueError("seed must be between 0 and 2**32-1")
    if args.train_depths and args.model != "rbn":
        raise ValueError("--train-depths is only available for rbn")
    if args.topk and args.model not in {"rbn", "rbn-act"}:
        raise ValueError("--topk applies to RBN models. MoE uses Top-2 routing.")
    if args.model == "moe" and args.dictionary_size < 2:
        raise ValueError("MoE requires at least two experts")
    if args.model in {"ut-act", "rnn"} and args.depth > args.max_depth:
        raise ValueError("depth exceeds the embedding table")
    if args.embedding is not None:
        if args.model not in {"rbn", "rbn-act", "ut-act"}:
            raise ValueError("--embedding applies to RBN and UT-ACT")
        if args.model == "ut-act" and args.embedding == "sinusoidal":
            raise ValueError("UT-ACT supports learned embeddings or none")
    if not args.residual and args.model not in {"rbn", "rbn-act", "rnn"}:
        raise ValueError("--no-residual applies to RBN or RNN")
    if args.lr <= 0 or min(args.weight_decay, args.grad_clip) < 0:
        raise ValueError("lr must be positive, weight decay and gradient clipping non-negative")
    if args.optimizer == "lbfgs":
        if args.model == "moe":
            raise ValueError(
                "the noisy MoE router is incompatible with deterministic line search"
            )
        args.weight_decay = 0.0
    if args.routing_weight is None:
        args.routing_weight = 0.01 if args.model == "moe" else 0.0
    if args.embedding is None:
        args.embedding = "none" if args.train_depths else "learned"
    return args


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        command = vars(args).pop("command")
        if command == "summarize":
            summarize(args.folders, args.output)
            print(f"Saved {args.output}")
            return
        device = vars(args).pop("device")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            device = torch.device(device)
        except RuntimeError as exc:
            raise ValueError("choose auto, cpu, cuda or cuda:INDEX") from exc
        if device.type == "cuda" and not torch.cuda.is_available():
            raise ValueError(
                "CUDA is unavailable. Use --device cpu or install a CUDA build of torch."
            )
        if (
            device.type == "cuda"
            and device.index is not None
            and device.index >= torch.cuda.device_count()
        ):
            raise ValueError("CUDA device index is out of range")
        options = {
            "resolution": vars(args).pop("resolution"),
            "batch_size": vars(args).pop("eval_batch_size"),
            "plots": not vars(args).pop("no_plots"),
            "count_flops": vars(args).pop("count_flops"),
            "depths": vars(args).pop("eval_depths"),
        }
        if options["count_flops"]:
            flop_counter()  # Check availability before a potentially long training run.
        if options["resolution"] < 4:
            raise ValueError("--resolution must be at least 4")
        if command == "evaluate":
            checkpoint, output = args.checkpoint, args.output
        elif command == "resume":
            checkpoint = train(args.run, None, device, resume=True)
            output = args.run / "eval"
        else:
            folder = vars(args).pop("output")
            cfg = configure(args)
            if options["depths"]:
                if cfg.model not in RECURRENT:
                    raise ValueError("only recurrent models accept a depth sweep")
                if cfg.embedding == "learned" and max(options["depths"]) > cfg.max_depth:
                    raise ValueError("requested depth exceeds the learned embedding table")
            checkpoint = train(folder, cfg, device)
            output = folder / "eval"
        evaluate(checkpoint, output, device, **options)
        print(f"Saved {output / 'metrics.csv'}")
    except (ValueError, FileExistsError, FileNotFoundError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    main()
