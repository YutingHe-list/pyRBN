from __future__ import annotations

import torch
from torch import Tensor, nn


class UniversalTransformerCell(nn.Module):
    """
    Universal Transformer transition used by the Toy Study.

    Self-attention is omitted because each Toy Study sample is a single
    feature vector rather than a token sequence. The remaining transition
    follows the UT residual-FFN structure:

        z_t = h_{t-1} + timestep_embedding_t
        h_t = LayerNorm(z_t + FFN(z_t))

    The same cell parameters are reused at every recurrent step.
    """

    def __init__(
        self,
        features: int,
        ff_multiplier: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        if features <= 0:
            raise ValueError("features must be positive")
        if ff_multiplier <= 0:
            raise ValueError("ff_multiplier must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")

        hidden_features = features * ff_multiplier

        self.ffn = nn.Sequential(
            nn.Linear(features, hidden_features),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_features, features),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(features)

    def forward(
        self,
        h: Tensor,
        depth_context: Tensor,
    ) -> Tensor:
        if h.ndim != 2:
            raise ValueError(f"h must have shape [batch_size, features], got {tuple(h.shape)}")
        if depth_context.ndim != 2:
            raise ValueError(
                "depth_context must have shape [1, features] or [batch_size, features]"
            )
        if depth_context.size(-1) != h.size(-1):
            raise ValueError("depth_context and h must have the same feature dimension")
        if depth_context.size(0) not in (1, h.size(0)):
            raise ValueError("depth_context batch dimension must be 1 or match h")

        z = h + depth_context
        update = self.ffn(z)
        return self.norm(z + update)


class UniversalTransformer(nn.Module):
    """
    Universal Transformer with Adaptive Computation Time for vector regression.

    Toy Study adaptation:
    - one shared residual FFN transition across recurrent depth;
    - learnable timestep embeddings;
    - Adaptive Computation Time (ACT);
    - no self-attention, because one sample is a single feature vector.

    Forward returns:
        prediction: [batch_size, out_features]
        ponder_cost: scalar ACT regularization term
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        features: int = 64,
        depth: int = 8,
        max_depth: int = 256,
        ff_multiplier: int = 4,
        halting_threshold: float = 0.99,
        dropout: float = 0.0,
        use_layer_embedding: bool = True,
    ) -> None:
        super().__init__()

        if in_features <= 0:
            raise ValueError("in_features must be positive")
        if out_features <= 0:
            raise ValueError("out_features must be positive")
        if features <= 0:
            raise ValueError("features must be positive")
        if depth < 1:
            raise ValueError("depth must be at least 1")
        if max_depth < depth:
            raise ValueError("max_depth must be greater than or equal to depth")
        if not 0.0 < halting_threshold < 1.0:
            raise ValueError("halting_threshold must lie strictly between 0 and 1")

        self.last_update_counts = None
        self.in_features = in_features
        self.out_features = out_features
        self.features = features
        self.default_depth = depth
        self.max_depth = max_depth
        self.halting_threshold = halting_threshold
        self.use_layer_embedding = use_layer_embedding

        self.input_proj = nn.Linear(in_features, features)
        self.output_proj = nn.Linear(features, out_features)

        self.cell = UniversalTransformerCell(
            features=features,
            ff_multiplier=ff_multiplier,
            dropout=dropout,
        )

        if use_layer_embedding:
            self.depth_embed: nn.Embedding | None = nn.Embedding(
                max_depth,
                features,
            )
            nn.init.normal_(self.depth_embed.weight, std=0.02)
        else:
            self.depth_embed = None

        self.halting_layer = nn.Sequential(
            nn.Linear(features, 1),
            nn.Sigmoid(),
        )

        self.register_buffer(
            "last_average_updates",
            torch.tensor(float(depth)),
            persistent=False,
        )
        self.register_buffer(
            "last_ponder_cost",
            torch.tensor(0.0),
            persistent=False,
        )
        self.register_buffer(
            "last_halting_mass",
            torch.tensor(0.0),
            persistent=False,
        )

    def _depth_context(
        self,
        depth_idx: int,
        reference: Tensor,
    ) -> Tensor:
        if not 0 <= depth_idx < self.max_depth:
            raise ValueError(f"depth_idx={depth_idx} is outside [0, {self.max_depth})")

        if self.depth_embed is None:
            return reference.new_zeros(1, self.features)

        index = torch.tensor(
            depth_idx,
            device=reference.device,
            dtype=torch.long,
        )
        return self.depth_embed(index).to(dtype=reference.dtype).unsqueeze(0)

    def forward(
        self,
        x: Tensor,
        depth: int | None = None,
    ) -> tuple[Tensor, Tensor]:
        max_steps = self.default_depth if depth is None else depth

        if max_steps < 1:
            raise ValueError("depth must be at least 1")
        if max_steps > self.max_depth:
            raise ValueError(f"depth={max_steps} exceeds max_depth={self.max_depth}")

        x = x.reshape(x.size(0), -1)
        if x.size(1) != self.in_features:
            raise ValueError(
                f"Expected flattened input dimension {self.in_features}, got {x.size(1)}"
            )

        # Normal recurrent trajectory.
        state = self.input_proj(x)

        # ACT-weighted output trajectory.
        weighted_state = torch.zeros_like(state)

        batch_size = state.size(0)
        halting_probability = state.new_zeros(batch_size, 1)
        remainders = state.new_zeros(batch_size, 1)
        n_updates = state.new_zeros(batch_size, 1)

        for depth_idx in range(max_steps):
            still_running = halting_probability < self.halting_threshold

            if not bool(still_running.any()):
                break

            depth_context = self._depth_context(depth_idx, state)

            # Execute the current shared residual transition.
            candidate = self.cell(state, depth_context)

            # Predict halting from the state produced by this step.
            p = self.halting_layer(candidate)
            p = p * still_running.to(dtype=state.dtype)

            if depth_idx == max_steps - 1:
                new_halted = still_running
                continuing = torch.zeros_like(still_running)
            else:
                new_halted = still_running & (halting_probability + p >= self.halting_threshold)
                continuing = still_running & (~new_halted)

            continuing_f = continuing.to(dtype=state.dtype)
            new_halted_f = new_halted.to(dtype=state.dtype)

            continuing_weight = p * continuing_f
            halting_probability = halting_probability + continuing_weight

            remainder = (1.0 - halting_probability) * new_halted_f
            remainders = remainders + remainder
            halting_probability = halting_probability + remainder

            update_weight = continuing_weight + remainder

            n_updates = n_updates + still_running.to(dtype=state.dtype)

            weighted_state = weighted_state + update_weight * candidate

            state = torch.where(
                still_running.expand_as(state),
                candidate,
                state,
            )

        prediction = self.output_proj(weighted_state)
        ponder_cost = (n_updates + remainders).mean()

        self.last_average_updates.copy_(n_updates.mean().detach())
        self.last_ponder_cost.copy_(ponder_cost.detach())
        self.last_halting_mass.copy_(halting_probability.mean().detach())

        self.last_update_counts = n_updates.detach().squeeze(-1)
        return prediction, ponder_cost
