from __future__ import annotations

import torch
from torch import nn
from torchvision.models import (
    MobileNet_V3_Small_Weights,
    mobilenet_v3_small,
)


class DualPathVisual(nn.Module):
    def __init__(
        self,
        hidden: int = 128,
        backbone: str = "mobilenet_v3_small",
        pretrained: bool = True,
        freeze: bool = True,
    ):
        super().__init__()

        if backbone != "mobilenet_v3_small":
            raise ValueError(
                f"Unsupported visual backbone: {backbone}"
            )

        weights = (
            MobileNet_V3_Small_Weights.DEFAULT
            if pretrained
            else None
        )

        network = mobilenet_v3_small(weights=weights)

        # MobileNetV3-small classifier input dimension is 576.
        feature_dim = network.classifier[0].in_features

        # Keep convolutional feature extractor and pooling only.
        self.backbone = nn.Sequential(
            network.features,
            network.avgpool,
            nn.Flatten(1),
        )

        self.projection = nn.Sequential(
            nn.Linear(feature_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )

        if freeze:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

        # Gaze confidence and normalized x/y.
        self.gaze_gate = nn.Sequential(
            nn.Linear(3, hidden // 2),
            nn.GELU(),
            nn.Linear(hidden // 2, 1),
            nn.Sigmoid(),
        )

        self.temporal = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=1,
            batch_first=True,
        )

    def encode_video(
        self,
        video: torch.Tensor,
    ) -> torch.Tensor:
        """
        video: [B, T, 3, H, W]

        returns:
            features: [B, T, hidden]
        """
        if video.ndim != 5:
            raise ValueError(
                "Expected video shape [B,T,3,H,W], "
                f"got {tuple(video.shape)}"
            )

        batch_size, time_steps, channels, height, width = (
            video.shape
        )

        if channels != 3:
            raise ValueError(
                f"Expected RGB video with 3 channels, got {channels}"
            )

        frames = video.reshape(
            batch_size * time_steps,
            channels,
            height,
            width,
        )

        features = self.backbone(frames)
        features = self.projection(features)

        features = features.reshape(
            batch_size,
            time_steps,
            -1,
        )

        return features

    def forward(
        self,
        global_video: torch.Tensor,
        local_video: torch.Tensor,
        gaze: torch.Tensor,
    ):
        """
        global_video: [B, T, 3, H, W]
        local_video:  [B, T, 3, H, W]
        gaze:         [B, Tg, 3]

        returns:
            visual_feature: [B, hidden]
            gaze_gate:      [B, 1]
        """

        global_features = self.encode_video(global_video)
        local_features = self.encode_video(local_video)

        if global_features.shape != local_features.shape:
            raise ValueError(
                "Global and local visual features must have "
                "the same shape, got "
                f"{tuple(global_features.shape)} and "
                f"{tuple(local_features.shape)}"
            )

        # gaze has a longer 60-Hz window than video.
        # Reduce it to one sample-level descriptor.
        if gaze.ndim != 3 or gaze.shape[-1] != 3:
            raise ValueError(
                "Expected gaze shape [B,T,3], "
                f"got {tuple(gaze.shape)}"
            )

        gaze_summary = gaze.mean(dim=1)  # [B,3]
        alpha = self.gaze_gate(gaze_summary)  # [B,1]

        # Expand to [B,1,1] for [B,T,H] broadcasting.
        alpha_broadcast = alpha.unsqueeze(-1)

        fused = (
            alpha_broadcast * local_features
            + (1.0 - alpha_broadcast) * global_features
        )

        _, hidden_state = self.temporal(fused)

        visual_feature = hidden_state[-1]  # [B,hidden]

        return visual_feature, alpha