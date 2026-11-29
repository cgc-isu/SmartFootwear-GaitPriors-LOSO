from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn
from torch.nn import functional as F


def _group_count(channels: int, preferred: int = 8) -> int:
    """Return the largest valid GroupNorm group count up to ``preferred``."""
    for groups in range(min(preferred, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


class CausalConv1d(nn.Conv1d):
    """One-dimensional convolution using left-only temporal padding."""

    def __init__(self, *args, **kwargs):
        kwargs["padding"] = 0
        super().__init__(*args, **kwargs)
        self.left_padding = (
            (self.kernel_size[0] - 1) * self.dilation[0]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(
            F.pad(x, (self.left_padding, 0))
        )


class SameConv1d(nn.Conv1d):
    """Length-preserving non-causal convolution for odd kernels."""

    def __init__(self, *args, **kwargs):
        kernel_size = kwargs.get(
            "kernel_size",
            args[2] if len(args) > 2 else None,
        )
        dilation = kwargs.get("dilation", 1)
        if isinstance(kernel_size, tuple):
            kernel_size = kernel_size[0]
        if isinstance(dilation, tuple):
            dilation = dilation[0]
        if kernel_size is None or int(kernel_size) % 2 == 0:
            raise ValueError(
                "SameConv1d requires a positive odd kernel_size."
            )
        kwargs["padding"] = int(dilation) * (int(kernel_size) - 1) // 2
        super().__init__(*args, **kwargs)


class TCNEncoder(nn.Module):
    """Original stacked causal TCN retained as an ablation baseline."""

    def __init__(
        self,
        in_dim: int,
        hidden: int,
        layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if in_dim <= 0 or hidden <= 0 or layers <= 0:
            raise ValueError(
                "in_dim, hidden, and layers must be positive."
            )

        modules: list[nn.Module] = []
        for index in range(layers):
            input_channels = in_dim if index == 0 else hidden
            modules.extend(
                [
                    CausalConv1d(
                        input_channels,
                        hidden,
                        kernel_size=3,
                        dilation=2**index,
                    ),
                    nn.GroupNorm(
                        _group_count(hidden),
                        hidden,
                    ),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                "TCNEncoder expects [batch, time, features], "
                f"received {tuple(x.shape)}."
            )
        return self.net(x.transpose(1, 2))[:, :, -1]


class DilatedResidualBlock(nn.Module):
    """Two-layer residual temporal block at one dilation scale."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.1,
        causal: bool = True,
    ):
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive.")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(
                "kernel_size must be a positive odd integer."
            )
        if dilation <= 0:
            raise ValueError("dilation must be positive.")

        convolution = CausalConv1d if causal else SameConv1d
        groups = _group_count(channels)

        self.conv1 = convolution(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = convolution(
            channels,
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
        )
        self.norm2 = nn.GroupNorm(groups, channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        x = self.conv1(x)
        x = self.norm1(x)
        x = self.activation(x)
        x = self.dropout(x)

        x = self.conv2(x)
        x = self.norm2(x)
        x = self.dropout(x)

        return self.activation(x + residual)


class DilatedTCNEncoder(nn.Module):
    """Residual multi-dilation TCN returning one feature vector per window."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int | None = None,
        dilations: Sequence[int] = (1, 2, 4, 8, 16),
        kernel_size: int = 3,
        dropout: float = 0.1,
        causal: bool = True,
    ):
        super().__init__()

        dilation_values = tuple(int(value) for value in dilations)
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError(
                "input_dim and hidden_dim must be positive."
            )
        if not dilation_values:
            raise ValueError("dilations must not be empty.")
        if any(value <= 0 for value in dilation_values):
            raise ValueError(
                "Every temporal dilation must be positive."
            )
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(
                "kernel_size must be a positive odd integer."
            )

        output_dim = (
            hidden_dim if output_dim is None else int(output_dim)
        )
        if output_dim <= 0:
            raise ValueError("output_dim must be positive.")

        self.causal = bool(causal)
        self.dilations = dilation_values
        self.kernel_size = int(kernel_size)

        self.input_projection = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=1),
            nn.GroupNorm(
                _group_count(hidden_dim),
                hidden_dim,
            ),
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
        # Each residual block contains two convolutions.
        return 1 + 2 * (self.kernel_size - 1) * sum(
            self.dilations
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                "DilatedTCNEncoder expects [batch, time, features], "
                f"received {tuple(x.shape)}."
            )

        x = self.input_projection(x.transpose(1, 2))
        for block in self.blocks:
            x = block(x)

        # For causal inference, the final step summarizes all available past.
        # For non-causal ablations, mean pooling avoids favoring one boundary.
        if self.causal:
            x = x[:, :, -1]
        else:
            x = x.mean(dim=-1)

        return self.output_projection(x)

class TemporalPyramidDilatedTCNEncoder(
    nn.Module
):
    def __init__(
        self,
        input_dim,
        hidden_dim,
        output_dim,
        scales=(1, 2, 4),
        dilations=(1, 2, 4, 8),
        kernel_size=3,
        dropout=0.15,
        causal=True,
        branch_hidden_dim=None,
    ):
        super().__init__()

        if branch_hidden_dim is None:
            branch_hidden_dim = max(
                hidden_dim // 2,
                32,
            )

        self.scales = tuple(scales)

        self.branches = nn.ModuleList([
            DilatedTCNEncoder(
                input_dim=input_dim,
                hidden_dim=branch_hidden_dim,
                output_dim=branch_hidden_dim,
                dilations=dilations,
                kernel_size=kernel_size,
                dropout=dropout,
                causal=causal,
            )
            for _ in self.scales
        ])

        concat_dim = (
            branch_hidden_dim
            * len(self.scales)
        )

        self.fusion = nn.Sequential(
            nn.Linear(
                concat_dim,
                output_dim,
            ),
            nn.LayerNorm(output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        features = []

        for scale, branch in zip(
            self.scales,
            self.branches,
        ):
            if scale == 1:
                x_scaled = x
            else:
                # [B,T,C] -> [B,C,T]
                x_scaled = x.transpose(1, 2)

                x_scaled = nn.functional.avg_pool1d(
                    x_scaled,
                    kernel_size=scale,
                    stride=scale,
                )

                # back to [B,T,C]
                x_scaled = x_scaled.transpose(1, 2)

            features.append(
                branch(x_scaled)
            )

        fused = torch.cat(
            features,
            dim=-1,
        )

        return self.fusion(fused)


class QuartzNetResidualBlock(nn.Module):
    """QuartzNet-style residual block using depthwise-separable Conv1d."""

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        repeats: int = 2,
        dropout: float = 0.1,
        causal: bool = True,
    ):
        super().__init__()
        if channels <= 0:
            raise ValueError("channels must be positive.")
        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError(
                "QuartzNet kernel_size must be a positive odd integer."
            )
        if repeats <= 0:
            raise ValueError("QuartzNet repeats must be positive.")

        convolution = CausalConv1d if causal else SameConv1d
        groups = _group_count(channels)

        layers: list[nn.Module] = []
        for _ in range(int(repeats)):
            layers.extend(
                [
                    convolution(
                        channels,
                        channels,
                        kernel_size=kernel_size,
                        groups=channels,
                    ),
                    nn.Conv1d(
                        channels,
                        channels,
                        kernel_size=1,
                    ),
                    nn.GroupNorm(groups, channels),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )

        self.net = nn.Sequential(*layers)
        self.activation = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.net(x))


class QuartzNetEncoder(nn.Module):
    """Lightweight QuartzNet-style temporal encoder for sensor windows.

    Input:  [batch, time, features]
    Output: [batch, output_dim]

    The encoder preserves temporal resolution (stride=1) and uses
    depthwise-separable convolutions with residual connections.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int | None = None,
        kernels: Sequence[int] = (5, 7, 9, 11),
        repeats: int = 2,
        dropout: float = 0.1,
        causal: bool = True,
    ):
        super().__init__()

        kernel_values = tuple(int(value) for value in kernels)
        if input_dim <= 0 or hidden_dim <= 0:
            raise ValueError(
                "input_dim and hidden_dim must be positive."
            )
        if not kernel_values:
            raise ValueError("QuartzNet kernels must not be empty.")
        if any(
            value <= 0 or value % 2 == 0
            for value in kernel_values
        ):
            raise ValueError(
                "Every QuartzNet kernel must be a positive odd integer."
            )
        if repeats <= 0:
            raise ValueError("QuartzNet repeats must be positive.")

        output_dim = (
            hidden_dim if output_dim is None else int(output_dim)
        )
        if output_dim <= 0:
            raise ValueError("output_dim must be positive.")

        self.causal = bool(causal)
        self.kernels = kernel_values
        self.repeats = int(repeats)

        self.input_projection = nn.Sequential(
            nn.Conv1d(
                input_dim,
                hidden_dim,
                kernel_size=1,
            ),
            nn.GroupNorm(
                _group_count(hidden_dim),
                hidden_dim,
            ),
            nn.GELU(),
        )

        self.blocks = nn.ModuleList(
            [
                QuartzNetResidualBlock(
                    channels=hidden_dim,
                    kernel_size=kernel_size,
                    repeats=self.repeats,
                    dropout=dropout,
                    causal=self.causal,
                )
                for kernel_size in self.kernels
            ]
        )

        self.output_projection = (
            nn.Identity()
            if output_dim == hidden_dim
            else nn.Linear(hidden_dim, output_dim)
        )

    @property
    def receptive_field(self) -> int:
        # Each repeated depthwise convolution contributes (kernel_size - 1).
        return 1 + self.repeats * sum(
            kernel_size - 1
            for kernel_size in self.kernels
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(
                "QuartzNetEncoder expects [batch, time, features], "
                f"received {tuple(x.shape)}."
            )

        x = self.input_projection(x.transpose(1, 2))
        for block in self.blocks:
            x = block(x)

        if self.causal:
            x = x[:, :, -1]
        else:
            x = x.mean(dim=-1)

        return self.output_projection(x)


class GraphConv(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.self_fc = nn.Linear(dim, dim)
        self.neigh_fc = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor,
    ) -> torch.Tensor:
        degree = adj.sum(-1, keepdim=True).clamp_min(1)
        neighbors = (
            torch.einsum("ij,bjd->bid", adj, x) / degree
        )
        update = torch.relu(
            self.self_fc(x)
            + self.neigh_fc(neighbors)
        )
        return self.norm(x + update)
