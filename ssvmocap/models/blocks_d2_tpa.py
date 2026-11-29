from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn

# Import the project's existing D2 blocks.
from .blocks import DilatedResidualBlock, _group_count


class DilatedTCNSequenceEncoder(nn.Module):
    """
    D2-compatible encoder that exposes the full causal hidden sequence.

    forward_sequence(x): [B,T,F] -> [B,T,D]
    forward(x): preserves original D2 endpoint behavior -> [B,D]
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int | None = None,
        dilations: Sequence[int] = (1, 2, 4, 8),
        kernel_size: int = 3,
        dropout: float = 0.1,
        causal: bool = True,
    ):
        super().__init__()
        dilation_values = tuple(int(v) for v in dilations)
        output_dim = hidden_dim if output_dim is None else int(output_dim)

        self.causal = bool(causal)
        self.dilations = dilation_values
        self.kernel_size = int(kernel_size)

        self.input_projection = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=1),
            nn.GroupNorm(_group_count(hidden_dim), hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList(
            [
                DilatedResidualBlock(
                    channels=hidden_dim,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                    causal=causal,
                )
                for dilation in dilation_values
            ]
        )
        self.output_projection = (
            nn.Identity()
            if output_dim == hidden_dim
            else nn.Linear(hidden_dim, output_dim)
        )

    @property
    def receptive_field(self) -> int:
        return 1 + 2 * (self.kernel_size - 1) * sum(self.dilations)

    def forward_sequence(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                "DilatedTCNSequenceEncoder expects [batch,time,features], "
                f"received {tuple(x.shape)}."
            )
        x = self.input_projection(x.transpose(1, 2))
        for block in self.blocks:
            x = block(x)
        x = x.transpose(1, 2)  # [B,T,H]
        return self.output_projection(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq = self.forward_sequence(x)
        if self.causal:
            return seq[:, -1, :]
        return seq.mean(dim=1)


class CausalEndpointAttention(nn.Module):
    """
    Lightweight causal endpoint attention.

    Query = the current (last) hidden state.
    Key/value = all samples in the already-observed input window.
    Therefore no future samples are accessed.

    Complexity is O(T) for the single endpoint query rather than O(T^2)
    full-sequence self-attention.
    """

    def __init__(
        self,
        hidden: int,
        heads: int = 4,
        dropout: float = 0.1,
        ff_multiplier: float = 2.0,
    ):
        super().__init__()
        if hidden % heads != 0:
            raise ValueError(
                f"hidden={hidden} must be divisible by attention heads={heads}."
            )

        ff_hidden = int(round(hidden * ff_multiplier))
        self.query_norm = nn.LayerNorm(hidden)
        self.memory_norm = nn.LayerNorm(hidden)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.post_attn_norm = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, ff_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_hidden, hidden),
            nn.Dropout(dropout),
        )
        self.output_norm = nn.LayerNorm(hidden)

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        if sequence.ndim != 3:
            raise ValueError(
                "CausalEndpointAttention expects [B,T,D], "
                f"received {tuple(sequence.shape)}."
            )

        query = sequence[:, -1:, :]
        q = self.query_norm(query)
        memory = self.memory_norm(sequence)

        attended, _ = self.attn(
            q, memory, memory,
            need_weights=False,
        )
        x = self.post_attn_norm(query + attended)
        x = self.output_norm(x + self.ffn(x))
        return x[:, 0, :]
