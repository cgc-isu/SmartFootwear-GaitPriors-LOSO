from __future__ import annotations

import torch
from torch import nn

from .blocks import GraphConv, TCNEncoder
from .visual import DualPathVisual


class SparseSensorVirtualMoCap(nn.Module):
    """Current-pose reconstruction and multi-horizon motion forecasting."""

    def __init__(
        self,
        sensor_dim: int,
        horizons: int,
        left_sensor_dim: int,
        right_sensor_dim: int,
        hidden: int = 128,
        temporal_layers: int = 4,
        graph_layers: int = 3,
        dropout: float = 0.15,
        visual_backbone: str = "mobilenet_v3_small",
        pretrained_visual: bool = True,
        freeze_visual: bool = False,
        num_walk_modes: int = 7,
        num_walk_orientations: int = 5,
        use_video: bool = True,
    ):
        super().__init__()

        if sensor_dim <= 0:
            raise ValueError("sensor_dim must be positive.")
        if left_sensor_dim <= 0 or right_sensor_dim <= 0:
            raise ValueError(
                "left_sensor_dim and right_sensor_dim must be positive."
            )
        if horizons <= 0:
            raise ValueError("horizons must be positive.")

        self.horizons = int(horizons)
        self.hidden = int(hidden)
        self.num_walk_modes = int(num_walk_modes)
        self.num_walk_orientations = int(num_walk_orientations)
        self.use_video = bool(use_video)

        self.sensor_tcn = TCNEncoder(
            sensor_dim,
            hidden,
            temporal_layers,
            dropout,
        )
        self.left_foot_tcn = TCNEncoder(
            left_sensor_dim,
            hidden,
            temporal_layers,
            dropout,
        )
        self.right_foot_tcn = TCNEncoder(
            right_sensor_dim,
            hidden,
            temporal_layers,
            dropout,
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

        # Dynamic sensor-visual fusion.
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
        for node_i, node_j in [
            (0, 1),
            (0, 2),
            (1, 3),
            (2, 4),
            (3, 5),
            (4, 6),
        ]:
            adjacency[node_i, node_j] = 1
            adjacency[node_j, node_i] = 1
        self.register_buffer("adj", adjacency)

        self.segment_head = nn.Linear(hidden, 3)
        self.current_head = nn.Linear(hidden, 18)
        self.future_head = nn.Linear(hidden, horizons * 18)
        self.contact_head = nn.Linear(hidden, 2)
        self.mode_head = nn.Linear(hidden, num_walk_modes)
        self.orientation_head = nn.Linear(
            hidden,
            num_walk_orientations,
        )

    def forward(self, batch):
        required_sensor_keys = (
            "sensor",
            "left_sensor",
            "right_sensor",
        )
        missing_sensor_keys = [
            key
            for key in required_sensor_keys
            if key not in batch
        ]
        if missing_sensor_keys:
            raise KeyError(
                "Batch is missing sensor keys: "
                f"{missing_sensor_keys}"
            )

        sensor_feature = self.sensor_tcn(batch["sensor"])
        left_foot_feature = self.left_foot_tcn(
            batch["left_sensor"]
        )
        right_foot_feature = self.right_foot_tcn(
            batch["right_sensor"]
        )

        if self.use_video:
            missing_video_keys = [
                key
                for key in (
                    "global_video",
                    "local_video",
                    "gaze",
                )
                if key not in batch
            ]
            if missing_video_keys:
                raise KeyError(
                    "use_video=True but batch is missing keys: "
                    f"{missing_video_keys}"
                )

            visual_feature, gaze_gate = self.visual_encoder(
                batch["global_video"],
                batch["local_video"],
                batch["gaze"],
            )
        else:
            visual_feature = torch.zeros_like(sensor_feature)
            gaze_gate = torch.zeros(
                sensor_feature.size(0),
                1,
                device=sensor_feature.device,
                dtype=sensor_feature.dtype,
            )

        combined_feature = torch.cat(
            [sensor_feature, visual_feature],
            dim=-1,
        )
        fusion_gate = self.fusion_gate(combined_feature)
        gated_feature = (
            fusion_gate * sensor_feature
            + (1.0 - fusion_gate) * visual_feature
        )
        fused_feature = self.fusion_norm(
            gated_feature
            + self.fusion_projection(combined_feature)
        )

        nodes = (
            self.node_embed.unsqueeze(0).expand(
                fused_feature.size(0),
                -1,
                -1,
            )
            + self.global_inject(fused_feature).unsqueeze(1)
        )

        foot_padding = torch.zeros_like(nodes)
        foot_padding[:, 5] = self.left_foot_inject(
            left_foot_feature
        )
        foot_padding[:, 6] = self.right_foot_inject(
            right_foot_feature
        )
        nodes = nodes + foot_padding

        for layer, norm in zip(
            self.graph,
            self.graph_norms,
        ):
            graph_update = layer(nodes, self.adj)
            nodes = norm(
                nodes
                + self.graph_dropout(graph_update)
            )

        pooled = nodes.mean(dim=1)

        return {
            "current_angles": (
                self.current_head(pooled)
                .reshape(-1, 6, 3)
            ),
            "future_angles": (
                self.future_head(pooled)
                .reshape(
                    -1,
                    self.horizons,
                    6,
                    3,
                )
            ),
            "segment_positions":
                self.segment_head(nodes),
            "contact_logits":
                self.contact_head(pooled),
            "mode_logits":
                self.mode_head(pooled),
            "orientation_logits":
                self.orientation_head(pooled),
            "gaze_gate":
                gaze_gate,
            "fusion_gate":
                fusion_gate,
        }
