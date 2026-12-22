# Recursive Basis Networks (RBNs)

PyTorch implementation of [**Infinite From Finite: Recursive Basis Networks**](https://openreview.net/forum?id=fWKGpAYUxZ) by Yuting He and Shuo Li, ICLR 2027.

[Hello, RBN!](hellorbn.ipynb) · [Tutorials](tutorials/) · [Octagon experiments](toystudy/README.md) · [Project page](https://yutinghe-list.github.io/publications/recursive-basis-networks/) · [中文](README.zh-CN.md)

<p align="center">
  <img src="figs/rbn-preview.gif" width="768" alt="Infinite From Finite shows how an RBN combines a shared set of basis functions at each step, then compares results on Octagon and CIFAR-100."><br>
  <strong>Infinite From Finite</strong> · 1:30 · Silent with English captions · <a href="https://github.com/YutingHe-list/pyRBN/raw/refs/heads/main/videos/infinite-from-finite.mp4">Download with narration (MP4)</a>
</p>

**How much can a network do with one shared cell?** An RBN projects each input into a hidden state. At every step, a small network called the *composer* uses that state to mix learned coefficient profiles for each B-spline basis. The resulting transformation can change with the input and the step. Calling the same cell more times increases computation while keeping its parameters fixed.

<img src="figs/main.png" width="940" alt="From a target function and stacked transformations to a shared basis dictionary with input-dependent composition">

This repository covers the function approximation toy study, including the Octagon benchmark, test-time depth scaling and adaptive halting. The visual representation learning experiments use a separate training setup.

## Installation

Use Python 3.10 or later. From an activated environment, install the package from source.

```bash
git clone https://github.com/YutingHe-list/pyRBN.git
cd pyRBN
python -m pip install -e .
```

For the interactive tutorials, run the following commands in the same directory.

```bash
python -m pip install -e ".[notebooks]"
jupyter lab hellorbn.ipynb
```

The examples run on CPU. For GPU training, use a CUDA-enabled build of PyTorch and pass `--device cuda:0` to the experiment runner.

## Fit a function

The [introductory notebook](hellorbn.ipynb) fits $f(x_1,x_2)=\exp(\sin(\pi x_1)+x_2^2)$ and plots the predictions and routing probabilities. Here is the complete training example.

```python
import torch
from rbn import RBN, create_dataset

torch.manual_seed(42)
torch.set_num_threads(min(2, torch.get_num_threads()))


def target(x):
    return torch.exp(torch.sin(torch.pi * x[:, 0]) + x[:, 1].square())


data = create_dataset(target, n_var=2, train_num=1024, test_num=256, seed=42)
model = RBN(width=[2, 12, 1], depth=3, grid=5, k=3, dictionary_size=4)
history = model.fit(data, opt="AdamW", steps=200, lr=0.01, batch=128)
print(f"Test RMSE {history['test_rmse'][-1]:.4f}")

model.eval()
with torch.no_grad():
    y = model(data["test_input"], depth=3)
    print(y.shape)  # torch.Size([256, 1])
```

`width=[2, 12, 1]` gives the input dimension, shared hidden width and output dimension. `depth=3` applies that cell three times. The five grid intervals and spline order three give eight bases. Each basis has four coefficient profiles.

Use `model.plot(data["test_input"])` to inspect the average routing probabilities at each step. For a custom PyTorch loop, `model(x)` returns the prediction tensor and `model(x, return_info=True)` also returns the auxiliary losses and update counts.

## Tutorials

| Notebook | What you can try |
| --- | --- |
| [Hello, RBN!](hellorbn.ipynb) | Fit a two-variable function and inspect a slice of the learned surface. |
| [Octagon](tutorials/01_octagon.ipynb) | Compare errors across eight regions and recover global RMSE from the regional scores. |
| [Depth and ACT](tutorials/02_depth_and_act.ipynb) | Sweep inference depth with the same weights, then let each input choose when to stop. |

## Octagon experiments

A short CPU run checks training, checkpoint selection, evaluation and plotting. All data are generated locally.

```bash
python -m toystudy train --model rbn --width 16 --depth 4 \
    --epochs 3 --train-size 256 --val-size 64 --batch-size 64 \
    --resolution 64 --device cpu --output runs/quick
```

Open `runs/quick/eval/octagon.png` to compare the target, prediction and absolute error. The corresponding `metrics.csv` gives the overall and eight regional RMSEs. Choose a fresh output directory for each run.

The [experiment guide](toystudy/README.md) includes the paper settings, baseline commands, depth sweeps, ACT statistics, resuming training and confidence intervals across seeds. The three-epoch command above only checks the pipeline.

### One trained example

![Octagon target, prediction and absolute error for a width-16 RBN](figs/octagon-w16-d4.png)

For this example we trained a width-16, depth-4 RBN with 30,273 parameters for 1,800 epochs on CPU. With seed 42, the lowest validation RMSE occurred at epoch 1,597. That checkpoint reached **0.2895 RMSE** on the 300 × 300 test grid. This is one run of the [small configuration](toystudy/README.md#fixed-depth-and-baselines). [View scores for all eight regions](toystudy/examples/octagon-w16-d4.json).

## Choosing hyperparameters

- Start with a small width and dense routing. Increasing width $N$ increases the number of dictionary parameters quadratically. Increasing the number of recursive steps $L$ reuses the same dictionary.
- Set `grid` and `k` to choose $T=\mathrm{grid}+k$ spline bases. `dictionary_size` sets the number of profiles $K$ per basis. `topk=2` selects two profiles within each basis.
- To vary depth at inference, try `train_depths=(2, 24)` with `embedding="none"` or `"sinusoidal"`. Test several depths on validation data. Extra steps can increase error, especially beyond the training range.
- Use `act=True` for Adaptive Computation Time (ACT). In this mode, `depth` is a cap. Inspect `model(x, return_info=True).updates` for the actual steps per input.

## Development

The reusable implementation lives in [rbn/](rbn/). The [toy study](toystudy/) contains datasets, comparison models, training and evaluation. Run the CPU tests from the repository root.

```bash
python -m unittest discover -s tests -v
```

## Citation

```bibtex
@inproceedings{he2027infinite,
  title     = {Infinite From Finite: Recursive Basis Networks},
  author    = {He, Yuting and Li, Shuo},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=fWKGpAYUxZ}
}
```

## License and acknowledgments

[MIT License](LICENSE). The package and notebook interface are inspired by [pykan](https://github.com/KindXiaoming/pykan). The KAN baseline is adapted from [efficient-kan](https://github.com/Blealtan/efficient-kan) by Huanqi Cao. Its [MIT notice](toystudy/baselines/LICENSE-efficient-kan) is included. The optional L-BFGS implementation adapts [PyTorch](https://github.com/pytorch/pytorch) with a configurable curvature threshold. See the [PyTorch license](rbn/LICENSE-pytorch).
