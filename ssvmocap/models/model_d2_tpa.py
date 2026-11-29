from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import GraphConv
from .blocks_d2_tpa import (
    CausalEndpointAttention,
    DilatedTCNSequenceEncoder,
)
from .visual import DualPathVisual


class SparseSensorVirtualMoCapTPA(nn.Module):
    """
    D2 extension with optional:
      T: transition-aware loss (implemented in losses_d2_tpa.py)
      P: bilateral circular gait-phase auxiliary head
      A: one lightweight causal endpoint-attention refiner

    The underlying D2 temporal encoder remains kernel=3,
    dilations=(1,2,4,8) unless overridden by config.
    """

    def __init__(
        self,
        sensor_dim: int,
        horizons: int,
        left_sensor_dim: int,
        right_sensor_dim: int,
        hidden: int = 128,
        graph_layers: int = 3,
        dropout: float = 0.15,
        visual_backbone: str = "mobilenet_v3_small",
        pretrained_visual: bool = False,
        freeze_visual: bool = True,
        num_walk_modes: int = 7,
        num_walk_orientations: int = 5,
        use_video: bool = False,
        temporal_encoder: str = "dilated_tcn",
        temporal_kernel_size: int = 3,
        temporal_dilations=(1, 2, 4, 8),
        temporal_causal: bool = True,
        enable_phase_head: bool = False,
        use_endpoint_attention: bool = False,
        attention_heads: int = 4,
        attention_dropout: float = 0.1,
        attention_ff_multiplier: float = 2.0,
        **unused,
    ):
        super().__init__()

        if str(temporal_encoder).lower() != "dilated_tcn":
            raise ValueError(
                "SparseSensorVirtualMoCapTPA is intentionally D2-only; "
                "set model.temporal_encoder=dilated_tcn."
            )
        if not temporal_causal:
            raise ValueError(
                "TPA development is intended for causal deployment; "
                "set temporal_causal=true."
            )

        self.horizons = int(horizons)
        self.hidden = int(hidden)
        self.use_video = bool(use_video)
        self.enable_phase_head = bool(enable_phase_head)
        self.use_endpoint_attention = bool(use_endpoint_attention)
        self.num_walk_modes = int(num_walk_modes)
        self.num_walk_orientations = int(num_walk_orientations)

        def make_encoder(input_dim: int):
            return DilatedTCNSequenceEncoder(
                input_dim=input_dim,
                hidden_dim=hidden,
                output_dim=hidden,
                dilations=temporal_dilations,
                kernel_size=temporal_kernel_size,
                dropout=dropout,
                causal=True,
            )

        self.sensor_tcn = make_encoder(sensor_dim)
        self.left_foot_tcn = make_encoder(left_sensor_dim)
        self.right_foot_tcn = make_encoder(right_sensor_dim)

        # One shared refiner keeps parameter growth small and enforces the
        # same temporal-attention rule for global / left / right streams.
        self.endpoint_attention = (
            CausalEndpointAttention(
                hidden=hidden,
                heads=attention_heads,
                dropout=attention_dropout,
                ff_multiplier=attention_ff_multiplier,
            )
            if self.use_endpoint_attention
            else None
        )

        if self.use_video:
            self.visual_encoder = DualPathVisual(
                hidden=hidden,
                backbone=visual_backbone,
                pretrained=pretrained_visual,
                freeze=freeze_visual,
            )
        else:
            self.visual_encoder = None

        # Keep existing fusion / graph design unchanged so T/P/A are isolated.
        self.fusion_gate = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.Sigmoid(),
        )
        self.fusion_projection = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fusion_norm = nn.LayerNorm(hidden)

        self.node_embed = nn.Parameter(
            torch.randn(7, hidden) * 0.02
        )
        self.global_inject = nn.Linear(hidden, hidden)
        self.left_foot_inject = nn.Linear(hidden, hidden)
        self.right_foot_inject = nn.Linear(hidden, hidden)

        self.graph = nn.ModuleList(
            [GraphConv(hidden) for _ in range(graph_layers)]
        )
        self.graph_norms = nn.ModuleList(
            [nn.LayerNorm(hidden) for _ in range(graph_layers)]
        )
        self.graph_dropout = nn.Dropout(dropout)

        adjacency = torch.zeros(7, 7)
        for i, j in [
            (0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6)
        ]:
            adjacency[i, j] = 1
            adjacency[j, i] = 1
        self.register_buffer("adj", adjacency)

        self.segment_head = nn.Linear(hidden, 3)
        self.current_head = nn.Linear(hidden, 18)
        self.future_head = nn.Linear(hidden, horizons * 18)
        self.contact_head = nn.Linear(hidden, 2)
        self.mode_head = nn.Linear(hidden, num_walk_modes)
        self.orientation_head = nn.Linear(hidden, num_walk_orientations)

        self.phase_head = (
            nn.Linear(hidden, 4)
            if self.enable_phase_head
            else None
        )

    def _temporal_feature(self, encoder, x):
        seq = encoder.forward_sequence(x)
        if self.endpoint_attention is not None:
            return self.endpoint_attention(seq)
        return seq[:, -1, :]

    def forward(self, batch):
        for key in ("sensor", "left_sensor", "right_sensor"):
            if key not in batch:
                raise KeyError(f"Batch is missing required sensor key: {key}")

        sensor_feature = self._temporal_feature(
            self.sensor_tcn, batch["sensor"]
        )
        left_feature = self._temporal_feature(
            self.left_foot_tcn, batch["left_sensor"]
        )
        right_feature = self._temporal_feature(
            self.right_foot_tcn, batch["right_sensor"]
        )

        if self.use_video:
            visual_feature, gaze_gate = self.visual_encoder(
                batch["global_video"],
                batch["local_video"],
                batch["gaze"],
            )
        else:
            visual_feature = torch.zeros_like(sensor_feature)
            gaze_gate = torch.zeros(
                sensor_feature.size(0), 1,
                device=sensor_feature.device,
                dtype=sensor_feature.dtype,
            )

        combined = torch.cat([sensor_feature, visual_feature], dim=-1)
        fusion_gate = self.fusion_gate(combined)
        gated = (
            fusion_gate * sensor_feature
            + (1.0 - fusion_gate) * visual_feature
        )
        fused = self.fusion_norm(
            gated + self.fusion_projection(combined)
        )

        nodes = (
            self.node_embed.unsqueeze(0).expand(
                fused.size(0), -1, -1
            )
            + self.global_inject(fused).unsqueeze(1)
        )
        foot_padding = torch.zeros_like(nodes)
        foot_padding[:, 5] = self.left_foot_inject(left_feature)
        foot_padding[:, 6] = self.right_foot_inject(right_feature)
        nodes = nodes + foot_padding

        for layer, norm in zip(self.graph, self.graph_norms):
            update = layer(nodes, self.adj)
            nodes = norm(
                nodes + self.graph_dropout(update)
            )

        pooled = nodes.mean(dim=1)

        output = {
            "current_angles": self.current_head(pooled).reshape(-1, 6, 3),
            "future_angles": self.future_head(pooled).reshape(
                -1, self.horizons, 6, 3
            ),
            "segment_positions": self.segment_head(nodes),
            "contact_logits": self.contact_head(pooled),
            "mode_logits": self.mode_head(pooled),
            "orientation_logits": self.orientation_head(pooled),
            "gaze_gate": gaze_gate,
            "fusion_gate": fusion_gate,
        }

        if self.phase_head is not None:
            raw = self.phase_head(pooled).reshape(-1, 2, 2)
            output["phase_sincos"] = F.normalize(
                raw, p=2, dim=-1, eps=1e-6
            )

        return output
