# Octagon experiments

[Back to pyRBN](../README.md) · [Interactive walkthrough](../tutorials/01_octagon.ipynb) · [Paper](https://openreview.net/forum?id=fWKGpAYUxZ)

Run these commands from the repository root after `python -m pip install -e .`. Each training run selects the checkpoint with the lowest validation RMSE, then evaluates it on a separate test grid. Run `python -m toystudy train --help` for every option.

## What the benchmark measures

Octagon partitions $[-1,1]^2$ by angle into eight sectors. [data.py](data.py) defines the target and uses the same angular boundaries for scoring. The test grid includes both endpoints. Overall RMSE uses every point with equal weight. If $n_i$ is the number of grid points in region $i$, then

$$
\mathrm{RMSE}_{\mathrm{all}}
= \sqrt{\frac{\sum_{i=1}^8 n_i\,\mathrm{RMSE}_i^2}{\sum_{i=1}^8 n_i}}.
$$

| Region | Target behavior |
| --- | --- |
| R1 | Axis-aligned high-frequency oscillations |
| R2 | Sine of a product |
| R3 | Rotated oscillations with sign discontinuities |
| R4 | Radially decaying cosine |
| R5 | Fractional power with a jump at $x_1 x_2=0.15$ |
| R6 | Checkerboard |
| R7 | Gaussian-windowed oscillations |
| R8 | Cubic polynomial |

R3 uses the training code's rounded rotation coefficient `0.707`. Equation 28 writes the ideal coefficient $\sqrt{2}/2$. Near sign changes that difference can affect individual labels.

## Settings from Section 3.1 and Table 4

| Setting | Default for Octagon |
| --- | --- |
| Training / validation | 10,000 / 2,000 uniform points |
| Test | 300 × 300 regular grid, evaluated in batches of 2,048 |
| Optimization | AdamW, 1,800 epochs, batch size 2,048 |
| Learning rate | Cosine decay from `1e-3` to `1e-6` |
| Weight decay / gradient clipping | `1e-5` / disabled |
| Loss | MSE plus any selected routing or halting term |
| RBN / KAN bases | `--grid 9 --order 3` gives $T=12$ |
| Dictionary | $K=8$ profiles per basis, dense by default |
| Depth and width | `--depth 4 --width 64` is a starting configuration |

The commands illustrate individual settings. A figure reporting a sweep or five-run mean requires the corresponding runs. The scripts fix the Python, NumPy data and PyTorch seeds. Floating-point results can vary with device, PyTorch build and hardware. The paper's Octagon experiments used a single 40 GB A100.

## Fixed depth and baselines

Train a small RBN at one of the depths in Figures 3–4.

```bash
python -m toystudy train --model rbn --width 16 --depth 4 --seed 42 \
    --output runs/rbn-w16-d4
```

The [example scores](examples/octagon-w16-d4.json) and [error map](../figs/octagon-w16-d4.png) come from the configuration above on CPU with two PyTorch threads, Python 3.12, PyTorch 2.16.0+cpu and NumPy 2.3.5. The selected checkpoint at epoch 1,597 had validation RMSE 0.28810 and test RMSE 0.28951. This is a single seed at width 16. The best configuration in Figure 3 comes from the wider capacity sweep.

Compare the four fixed-depth baselines at an example width.

```bash
for model in mlp kan moe rnn; do
    python -m toystudy train --model "$model" --width 64 --depth 4 \
        --output "runs/$model-w64-d4"
done
```

The RBN sweep uses depths `2 4 12` and widths `16 32 64 128 256 512 1024`. Increase width gradually and check memory before launching large configurations. The baseline widths vary independently in the paper. Equal widths can have very different parameter counts. Use `parameters` in `metrics.json` to compare model sizes.

| Model | How `--depth` is used | Details |
| --- | --- | --- |
| `rbn` | Shared cell steps | Residual stream, learned step embeddings by default |
| `mlp` | Hidden layers | SiLU activations |
| `kan` | Hidden layers | SiLU base branch and B-splines |
| `moe` | Hidden layers | Eight experts per layer, noisy Top-2 routing, auxiliary weight 0.01 |
| `rnn` | Shared cell steps | Tanh transition, residuals and learned step embeddings |
| `rbn-act` | Maximum steps | Runs the shared cell only for active samples |
| `ut-act` | Maximum steps | Shared residual feed-forward block with ACT for vector inputs |

## Test-time depth scaling · Figure 6a

The training depth is sampled uniformly from the integers 2 through 24 once per mini-batch. Validation uses the fixed `--depth` value. The following command evaluates one selected checkpoint at depths both inside and outside the training range.

```bash
python -m toystudy train --model rbn --width 64 --depth 4 \
    --train-depths 2 24 --embedding none \
    --eval-depths 2 4 8 12 14 16 20 24 32 48 64 --output runs/depth
```

To change only inference depth, reload the saved weights. The checkpoint includes the model configuration.

```bash
python -m toystudy evaluate runs/depth/best.pt \
    --eval-depths 2 6 10 16 24 32 64 --output runs/depth-extra
```

The CLI defaults to `--embedding none` when `--train-depths` is present. `sinusoidal` supports an even hidden width and arbitrary positive depths. `learned` uses a table sized by `--max-depth` (default 256). Entries beyond the training range receive no direct training signal. Choose inference settings with validation data before reporting test results.

## Adaptive Computation Time · Figure 6b and Table 9

```bash
python -m toystudy train --model rbn-act --width 64 --depth 24 \
    --ponder-weight 0.001 --halting-threshold 0.99 --output runs/act
```

The objective is $\mathrm{MSE} + \lambda_{\rm route} L_{\rm route} + \lambda_{\rm ponder}\,\mathrm{mean}(N+R)$. RBN defaults to zero routing weight. ACT uses the update count $N$ and halting remainder $R$. The last allowed step receives all remaining probability mass. Read `mean_updates` in the CSV for the actual mean stopping step. Use `updates_24` in `predictions.npz` for the spatial map.

Table 9 compares `rnn`, `rbn`, `ut-act` and `rbn-act` at depth caps 2, 4 and 12. Train separate models for those configurations. Sweeping caps on a single checkpoint answers a different question.

## Ablations

Change one setting at a time. For Figure 5, $T$ is the sum of `--grid` and `--order`. For example, `--grid 5 --order 3` gives $T=8$. Use `--dictionary-size` for $K$ and `--width` for $N$.

```bash
python -m toystudy train --model rbn --topk 2 --output runs/top2
python -m toystudy train --model rbn --no-residual --output runs/no-residual
python -m toystudy train --model rbn --embedding none --output runs/no-embedding
```

With sparse RBN routing, top-1 keeps the original softmax probability. Larger subsets renormalize the selected probabilities. Selecting all profiles recovers dense composition. The original training capacity limit is `max(4, floor(batch_size * topk * capacity_factor / K))` requests per basis and profile. `--capacity-factor 0` disables dropping. Inference always keeps every selected request. The optional RBN routing penalty uses marginal and conditional entropy. The MoE baseline uses its own load-balancing penalty.

## Five independent seeds

The seed values below are an example. To aggregate runs, keep the model, training settings, resolution and evaluated depths identical. The summary contains the mean and a two-sided 95% Student's t interval over seeds for each depth and region.

```bash
for seed in 0 1 2 3 4; do
    python -m toystudy train --model rbn-act --depth 24 --seed "$seed" \
        --output "runs/act-seed-$seed"
done
python -m toystudy summarize runs/act-seed-{0,1,2,3,4}/eval \
    --output runs/act-summary.csv
```

## Files and recovery

| Path relative to a run | Contents |
| --- | --- |
| `config.json` | Resolved architecture, seed and training options |
| `history.csv` | Learning rate, training RMSE, optimization objective and validation RMSE per epoch |
| `best.pt` | Model state, epoch, configuration and validation score of the selected checkpoint |
| `last.pt` | Model, optimizer, schedule, history and random states for resuming |
| `eval/metrics.json` | Configuration, evaluation resolution, parameter count, scores and selected epoch |
| `eval/metrics.csv` | Overall and regional RMSE per depth, plus stopping statistics for ACT |
| `eval/predictions.npz` | Inputs, targets, region IDs, predictions by depth and optional ACT update maps |
| `eval/octagon.png` | Target, prediction, absolute error and optional stopping-depth map |
| `eval/depths.png` | Global and regional RMSE curves for multiple test depths |
| `eval/halting.png` | Regional RMSE versus mean stopping depth for ACT |

`linear_macs_per_input` estimates multiply-accumulates in linear transforms, including routed matrix products and the halting projection. It counts active routes and uses the mean update count for ACT. It excludes spline evaluation, normalization, activation, sorting, padding and elementwise work. UT-ACT masks halted inputs while its feed-forward block still runs on the batch. Treat this estimate separately from measured runtime and the paper's FLOP counts.

For an operator-level profile, add `--count-flops` to `train` or `evaluate` on a PyTorch build with `torch.utils.flop_counter.FlopCounterMode`. The `profile` object in `metrics.json` records the PyTorch version, device, batch size and counted FLOPs per input across the full test set, keyed by depth. PyTorch counts a multiply-add as two operations for matrix products. It counts the registered operators that actually run, including padded or masked work, and can omit other operations. These values use a different convention from fvcore.

The runner saves `last.pt` after epoch 1, every 50 epochs and at the end. Set `--save-every 1` for finer recovery. To continue an interrupted run, use its directory and repeat any custom grid or depth evaluation options.

```bash
python -m toystudy resume runs/depth --eval-depths 2 4 8 12 24 32 48 64
```

Use a fresh output directory to evaluate a finished run. Reduce `--eval-batch-size` to save evaluation memory. `--no-plots` skips PNG creation. `--device auto` selects CUDA when available and otherwise uses CPU.

## Use the selected model in Python

After the fixed-depth run above, load the saved architecture and weights on the CPU. The model accepts a batch of point coordinates. For RBN-ACT, the same call also gives the per-input stopping depths in `result.updates`.

```python
from argparse import Namespace
import torch
from toystudy.models import build_model

state = torch.load("runs/rbn-w16-d4/best.pt", map_location="cpu", weights_only=True)
model = build_model(Namespace(**state["config"]))
model.load_state_dict(state["model"])
model.eval()

points = torch.tensor([[0.25, 0.10], [-0.50, 0.25]])
with torch.no_grad():
    result = model(points, return_info=True)
print(result.prediction)
```

## Additional functions and optimizers

Choose `--function bessel` (1D), `product` or `exp-sin` (2D), `exp-4d` (4D), or `exp-100d` (100D). The input dimension follows the function. These tasks use an independent uniform test sample of `--val-size` points and report overall RMSE. Regional metrics and plots apply only to Octagon.

Optional optimizers include SGD with momentum and the study's [L-BFGS implementation](../rbn/lbfgs.py). L-BFGS uses a strong Wolfe line search with the same inputs and depth on each closure call. Weight decay is disabled for L-BFGS. The noisy MoE router uses AdamW or SGD.
