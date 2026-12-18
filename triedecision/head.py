"""Permutation-equivariant set-conditioned residual scoring head."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class CandidateSetHead(nn.Module):
    """Symmetric intra-question set interaction + shared open-vocabulary scalar scoring head.

    Maps K terminal candidate representations u_{i,1..K} in R^d to scalar logits:
        z_i = Linear(LayerNorm(u_i))                         in R^{K x d_s}
        z_tilde_i = SetEncoder(z_i)                          (position-free Pre-LN Transformer)
        s_{i,j} = w_0^T u_{i,j} + b_0 + w_1^T z_tilde_{i,j} + b_1

    Because SetEncoder has no positional embeddings and the linear readout shares weights
    across all candidates, the head supports arbitrary open-vocabulary candidate cardinality K
    and is strictly permutation-equivariant.
    """

    def __init__(
        self,
        hidden_size: int,
        width: int = 128,
        heads: int = 4,
        layers: int = 2,
    ) -> None:
        super().__init__()
        if any(not isinstance(v, int) or v < 1 for v in (hidden_size, width, heads, layers)):
            raise ValueError("hidden_size, width, heads, and layers must be positive integers")
        if width % heads != 0:
            raise ValueError("width must be divisible by heads")
        self.hidden_size = hidden_size
        self.width = width
        self.heads = heads
        self.layers = layers

        self.pointwise = nn.Linear(hidden_size, 1, bias=True)
        self.project = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, width))
        self.blocks = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(
                    d_model=width,
                    nhead=heads,
                    dim_feedforward=width * 2,
                    dropout=0.0,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(layers)
            ]
        )
        self.output = nn.Linear(width, 1, bias=True)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features: torch.Tensor, candidate_counts: Sequence[int]) -> torch.Tensor:
        counts = list(candidate_counts)
        if (
            features.ndim != 2
            or features.shape[1] != self.hidden_size
            or not counts
            or any(not isinstance(k, int) or k < 1 for k in counts)
            or sum(counts) != features.shape[0]
        ):
            raise ValueError("candidate_counts must be positive integers summing to features.shape[0]")

        parts = self.project(features).split(counts)
        padded = nn.utils.rnn.pad_sequence(parts, batch_first=True)
        lengths = torch.tensor(counts, device=features.device)
        pad_mask = torch.arange(padded.shape[1], device=features.device)[None] >= lengths[:, None]
        for block in self.blocks:
            padded = block(padded, src_key_padding_mask=pad_mask)
        correction = torch.cat([padded[i, :k] for i, k in enumerate(counts)], dim=0)
        return self.pointwise(features) + self.output(correction)
