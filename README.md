<div align="center">

# 🚀 RBN: Recursive Basis Networks
**Compute-on-Demand via Dynamic Functional Synthesis**

[![PyPI version](https://img.shields.io/pypi/v/rbn.svg)](https://pypi.org/project/rbn/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![arXiv](https://img.shields.io/badge/arXiv-24xx.xxxxx-b31b1b.svg)](https://arxiv.org/abs/24xx.xxxxx)
[![Downloads](https://static.pepy.tech/badge/rbn)](https://pepy.tech/project/rbn)

[**Paper**](https://arxiv.org/abs/24xx.xxxxx) | [**Documentation**](https://your-docs-link.com) | [**Tutorials**](https://github.com/yourusername/RBN/tree/main/tutorials)

</div>

## 💡 What is RBN?

Standard deep learning architectures (like MLPs and Transformers) scale capacity by stacking static layers, leading to massive parameter inflation (e.g., $L$ layers = $L \times$ parameters). 

**RBN (Recursive Basis Network)** proposes a fundamental paradigm shift: **Decoupling parameters from compute.** Instead of stacking discrete layers, RBN utilizes a single, shared *Dynamic Composer* that is recursively unrolled. It replaces static neural weights with a learnable dictionary of mathematical basis functions (e.g., B-splines), achieving elastic representation power through dynamic functional morphing.

### 🔥 RBN vs. Standard MLPs/Transformers

| Feature | Standard MLPs / ViT | RBN / ViR (Ours) |
| :--- | :--- | :--- |
| **Scaling Mechanism** | Stack more layers | Unroll more steps ($L$) |
| **Compute / Parameters** | Highly Coupled | **Decoupled** (Fixed parameter reservoir) |
| **Inference Depth** | Fixed at training | **Elastic / Compute-on-Demand** ($L \in [1, 8]$) |
| **Computation** | Dense Matrix Multiplication | **MoE-style Top-k Sparse Routing** |

*(Insert an eye-catching conceptual figure here: e.g., `![RBN Architecture](docs/rbn_concept.png)` showing a standard deep network vs. a single recursive RBN cell)*

---

## 🌟 Key Highlights

- **⚡ Compute-on-Demand**: Train a **single** foundation model. At inference, dynamically adjust the computational budget (FLOPs) by simply changing the unrolling depth $L$. Stop early for speed, unroll deeper for accuracy.
- **🧠 Zero Parameter Bloat**: ViR (Visual RBN) maintains a fixed 130M parameter budget but outperforms 303M ViT-Large models by translating flexible compute cycles into representation quality.
- **🚀 Hardware-Aware Sparse Routing**: Includes an optimized Top-1 Token Sorting and Scatter-Gather mechanism, reducing dense FLOPs by ~70% without sacrificing representation power.
- **🎓 Curriculum Stochastic Depth**: Prevents optimization collapse using a curriculum-based stochastic depth sampling ($L_{train} \sim \mathcal{U}(L_{min}, L_{max})$) during pre-training.

---

## 🛠️ Installation

```bash
# Install via pip
pip install rbn

# Or install from source
git clone [https://github.com/yourusername/RBN.git](https://github.com/yourusername/RBN.git)
cd RBN
pip install -e .