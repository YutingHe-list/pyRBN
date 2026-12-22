"""MoE baseline for Octagon."""

import itertools

import torch
import torch.nn.functional as F


class NoisyTopKRouter(torch.nn.Module):
    def __init__(self, in_features, num_experts, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.linear = torch.nn.Linear(in_features, num_experts, bias=False)

    def forward(self, x, noise_std=1.0):
        logits = self.linear(x)
        if self.training and noise_std > 0:
            logits = logits + torch.randn_like(logits) * noise_std
        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        gates = topk_vals / (topk_vals.sum(dim=-1, keepdim=True) + 1e-9)
        aux_loss = self._aux_loss(probs, topk_idx) if self.training else x.new_zeros(())
        return gates, topk_idx, aux_loss

    def _aux_loss(self, probs, topk_idx):
        me = probs.mean(0)
        ce = F.one_hot(topk_idx, self.num_experts).float().sum(1).mean(0)
        load_balance_loss = (me * ce).sum() * self.num_experts
        return load_balance_loss


class MoELinear(torch.nn.Module):
    def __init__(self, in_features, out_features, num_experts=64, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k

        self.experts = torch.nn.ModuleList(
            [torch.nn.Linear(in_features, out_features) for _ in range(num_experts)]
        )
        self.router = NoisyTopKRouter(in_features, num_experts, top_k)

    def forward(self, x, noise_std=0.5):
        x = x.reshape(-1, x.shape[-1])
        T = x.size(0)
        out_features = self.experts[0].out_features

        gates, topk_idx, aux_loss = self.router(x, noise_std)

        output = torch.zeros(T, out_features, device=x.device, dtype=x.dtype)
        for k in range(self.top_k):
            for e in range(self.num_experts):
                mask = topk_idx[:, k] == e
                if not mask.any():
                    continue
                idx = mask.nonzero(as_tuple=False).squeeze(1)
                out_e = self.experts[e](x[idx])
                weighted = gates[idx, k].unsqueeze(-1) * out_e
                output = output.index_add(0, idx, weighted)

        return output, aux_loss


class MoEAct(torch.nn.Module):
    def __init__(self, MoE, activation):
        super().__init__()
        self.MoE = MoE
        self.activation = activation

    def forward(self, x):
        out, aux = self.MoE(x)
        return self.activation(out), aux


class MoE(torch.nn.Module):
    def __init__(self, layers_hidden, num_experts=64, top_k=2, activation=torch.nn.SiLU):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        for idx, (in_features, out_features) in enumerate(itertools.pairwise(layers_hidden)):
            self.layers.append(
                MoEAct(
                    MoELinear(in_features, out_features, num_experts=num_experts, top_k=top_k),
                    activation(),
                )
                if idx < len(layers_hidden) - 2
                else MoELinear(in_features, out_features, num_experts=num_experts, top_k=top_k)
            )

    def forward(self, x):
        total_aux = 0.0
        for layer in self.layers:
            x, aux = layer(x)
            total_aux = total_aux + aux
        return x, total_aux
