from __future__ import annotations

import torch
from torch import nn

from .blocks import (
    DilatedTCNEncoder,
    GraphConv,
    QuartzNetEncoder,
    TCNEncoder,
    TemporalPyramidDilatedTCNEncoder,
)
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
        temporal_encoder: str = "standard_tcn",
        temporal_kernel_size: int = 3,
        temporal_dilations: tuple[int, ...] = (1, 2, 4, 8, 16),
        temporal_causal: bool = True,
        temporal_pyramid_scales: tuple[int, ...] = (1, 2, 4),
        temporal_pyramid_branch_hidden: int = 64,
        quartz_channels: int | None = None,
        quartz_kernels: tuple[int, ...] = (5, 7, 9, 11),
        quartz_repeats: int = 2,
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
        if temporal_pyramid_branch_hidden <= 0:
            raise ValueError(
                "temporal_pyramid_branch_hidden must be positive."
            )
        if quartz_channels is not None and int(quartz_channels) <= 0:
            raise ValueError(
                "quartz_channels must be positive when provided."
            )
        if int(quartz_repeats) <= 0:
            raise ValueError("QuartzNet repeats must be positive.")

        quartz_kernel_values = tuple(
            int(value) for value in quartz_kernels
        )
        if (
            not quartz_kernel_values
            or any(
                value <= 0 or value % 2 == 0
                for value in quartz_kernel_values
            )
        ):
            raise ValueError(
                "quartz_kernels must contain positive odd integers."
            )

        self.horizons = int(horizons)
        self.hidden = int(hidden)
        self.num_walk_modes = int(num_walk_modes)
        self.num_walk_orientations = int(num_walk_orientations)
        self.use_video = bool(use_video)

        self.temporal_encoder_name = str(
            temporal_encoder
        ).strip().lower()
        self.temporal_dilations = tuple(
            int(value) for value in temporal_dilations
        )
        self.temporal_causal = bool(temporal_causal)

        def make_temporal_encoder(
            input_dim: int,
        ) -> nn.Module:
            if self.temporal_encoder_name == "standard_tcn":
                return TCNEncoder(
                    input_dim,
                    hidden,
                    temporal_layers,
                    dropout,
                )

            if self.temporal_encoder_name == "dilated_tcn":
                return DilatedTCNEncoder(
                    input_dim=input_dim,
                    hidden_dim=hidden,
                    output_dim=hidden,
                    dilations=self.temporal_dilations,
                    kernel_size=temporal_kernel_size,
                    dropout=dropout,
                    causal=self.temporal_causal,
                )

            if self.temporal_encoder_name == "temporal_pyramid":
                return TemporalPyramidDilatedTCNEncoder(
                    input_dim=input_dim,
                    hidden_dim=hidden,
                    output_dim=hidden,
                    scales=temporal_pyramid_scales,
                    dilations=self.temporal_dilations,
                    kernel_size=temporal_kernel_size,
                    dropout=dropout,
                    causal=self.temporal_causal,
                    branch_hidden_dim=temporal_pyramid_branch_hidden,
                )

            if self.temporal_encoder_name == "quartznet":
                quartz_hidden = (
                    hidden
                    if quartz_channels is None
                    else int(quartz_channels)
                )
                return QuartzNetEncoder(
                    input_dim=input_dim,
                    hidden_dim=quartz_hidden,
                    output_dim=hidden,
                    kernels=quartz_kernel_values,
                    repeats=int(quartz_repeats),
                    dropout=dropout,
                    causal=self.temporal_causal,
                )

            raise ValueError(
                "temporal_encoder must be one of "
                "'standard_tcn', 'dilated_tcn', "
                "'temporal_pyramid', or 'quartznet', got "
                f"{self.temporal_encoder_name!r}."
            )

        self.sensor_tcn = make_temporal_encoder(
            sensor_dim
        )
        self.left_foot_tcn = make_temporal_encoder(
            left_sensor_dim
        )
        self.right_foot_tcn = make_temporal_encoder(
            right_sensor_dim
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
