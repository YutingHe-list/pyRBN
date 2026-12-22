# 递归基网络（RBN）

这是 Yuting He 和 Shuo Li 的 ICLR 2027 论文 [**Infinite From Finite: Recursive Basis Networks**](https://openreview.net/forum?id=fWKGpAYUxZ) 的 PyTorch 实现。

[English](README.md) · [快速入门](hellorbn.ipynb) · [交互教程](tutorials/) · [实验指南](toystudy/README.md) · [论文主页](https://yutinghe-list.github.io/publications/recursive-basis-networks/)

<p align="center">
  <a href="videos/infinite-from-finite.mp4"><img src="figs/rbn-preview.gif" width="680" alt="观看《Infinite From Finite》。同一个递归单元随状态变化合成不同的函数。"></a><br>
  <a href="videos/infinite-from-finite.mp4"><strong>▶ 观看完整视频（1 分 30 秒）</strong></a> · <a href="https://github.com/YutingHe-list/pyRBN/raw/refs/heads/main/videos/infinite-from-finite.mp4">下载 MP4</a>
</p>

**同一个计算单元反复运行，能学会哪些变换？** RBN 先把输入映射为隐藏状态。每一次递归，组合器都会根据当前状态，为各个 B 样条基函数选择系数并加权组合。不同输入和不同步骤可以产生不同的变换，但它们始终共用一套字典和组合器参数。

<img src="figs/main.png" width="940" alt="从目标函数、叠层网络和基函数逼近，到使用共享字典动态合成变换的递归基网络">

本仓库提供函数逼近实验，涵盖 Octagon 八区域基准、推理深度缩放和自适应停机。论文中的视觉表征学习实验使用另一套训练流程。

## 安装

建议在独立的 Python 3.10 及以上版本环境中，从源码安装。

```bash
git clone https://github.com/YutingHe-list/pyRBN.git
cd pyRBN
python -m pip install -e .
```

如需运行交互式教程，在仓库根目录执行以下命令。

```bash
python -m pip install -e ".[notebooks]"
jupyter lab hellorbn.ipynb
```

示例可以在 CPU 上运行。使用 GPU 训练时，请安装支持 CUDA 的 PyTorch，并在实验命令中指定 `--device cuda:0`。

## 拟合一个函数

[入门 Notebook](hellorbn.ipynb) 演示如何拟合 $f(x_1,x_2)=\exp(\sin(\pi x_1)+x_2^2)$，并绘制拟合曲线和路由概率。下面的代码可以独立运行。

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

`width=[2, 12, 1]` 分别表示输入维度、共享隐藏层宽度和输出维度。`depth=3` 表示连续执行三次同一个单元。这里 `grid=5`、`k=3`，合计 8 个样条基函数，每个基函数对应 4 组可学习的系数。

调用 `model.plot(data["test_input"])` 可以画出每一步的平均路由概率。自己编写 PyTorch 训练循环时，`model(x)` 直接返回预测张量，`model(x, return_info=True)` 还会返回辅助损失和每个样本的计算步数。

## 教程

| Notebook | 内容 |
| --- | --- |
| [Hello, RBN!](hellorbn.ipynb) | 拟合二维函数，查看训练曲线、函数切片和路由概率。 |
| [Octagon](tutorials/01_octagon.ipynb) | 生成八个区域的目标函数，计算各区误差，验证全局 RMSE。 |
| [深度缩放与 ACT](tutorials/02_depth_and_act.ipynb) | 用同一份参数比较多个推理深度，再训练按样本停机的模型。 |

## 运行 Octagon 实验

先用小规模 CPU 训练检查安装、保存、评估和绘图。数据由代码生成，无需下载。

```bash
python -m toystudy train --model rbn --width 16 --depth 4 \
    --epochs 3 --train-size 256 --val-size 64 --batch-size 64 \
    --resolution 64 --device cpu --output runs/quick
```

运行后打开 `runs/quick/eval/octagon.png`，可以查看目标函数、预测和绝对误差。`metrics.csv` 记录整体及 R1 至 R8 各区域的 RMSE。每次实验请使用独立的输出目录。

这条命令只跑 3 轮，用于验证流程。论文设置采用 10,000 个训练点、2,000 个验证点、300 × 300 测试网格和 1,800 轮训练。完整命令、基线对比、深度扫描、断点续训和跨随机种子统计见[实验指南](toystudy/README.md)。

### 一次完整训练的结果

![宽度为 16 的 RBN 在 Octagon 上的目标函数、预测和绝对误差](figs/octagon-w16-d4.png)

本例使用宽度 16、深度 4 的 RBN，共 30,273 个参数。固定随机种子 42，在 CPU 上训练 1,800 轮后，验证误差最低的是第 1,597 轮。该轮权重在 300 × 300 测试网格上的 **RMSE 为 0.2895**。这是[小模型配置](toystudy/README.md#fixed-depth-and-baselines)的单次结果。[查看八个区域的误差](toystudy/examples/octagon-w16-d4.json)。

## 参数选择

- 先用较小的隐藏宽度和密集路由跑通实验。字典参数量随宽度 $N$ 的平方增长。增加递归步数 $L$ 会复用已有字典。
- 基函数数目 $T=\mathrm{grid}+k$，其中 `k` 表示样条阶数。`dictionary_size` 设置每个基函数的候选系数组数 $K$，`topk=2` 表示只激活其中两组。
- 研究推理深度时，可以使用 `train_depths=(2, 24)` 和 `embedding="none"` 或 `"sinusoidal"`。用验证集比较不同深度，超出训练范围后误差有可能上升。
- 设置 `act=True` 启用自适应计算时间（ACT）。此时 `depth` 表示允许的最大步数，`model(x, return_info=True).updates` 给出各样本的实际步数。

## 测试与引用

在仓库根目录运行测试。

```bash
python -m unittest discover -s tests -v
```

```bibtex
@inproceedings{he2027infinite,
  title     = {Infinite From Finite: Recursive Basis Networks},
  author    = {He, Yuting and Li, Shuo},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=fWKGpAYUxZ}
}
```

## 许可与致谢

项目采用 [MIT 许可证](LICENSE)。包接口与教程组织参考了 [pykan](https://github.com/KindXiaoming/pykan)。KAN 基线改编自 Huanqi Cao 的 [efficient-kan](https://github.com/Blealtan/efficient-kan)，保留其 [MIT 许可](toystudy/baselines/LICENSE-efficient-kan)。可选的 L-BFGS 优化器基于 [PyTorch](https://github.com/pytorch/pytorch) 实现，保留 [PyTorch 许可](rbn/LICENSE-pytorch)。
