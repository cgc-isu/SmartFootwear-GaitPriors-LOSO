from __future__ import annotations

import torch
import torch.nn.functional as F


EDGES = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
]


def angular_loss(pred, target):
    # NEWMMGD joint angles are commonly in degrees;
    # periodic loss is computed after radian conversion.
    difference = torch.deg2rad(pred - target)
    return (1 - torch.cos(difference)).mean()


def derivative_consistency(
    current,
    future,
    horizon_s,
):
    velocity = (
        future - current[:, None]
    ) / horizon_s[None, :, None, None]

    return (
        velocity[:, 1:]
        - velocity[:, :-1]
    ).abs().mean()


def bone_length_loss(
    pred_pos,
    true_pos,
):
    loss = 0.0

    for i, j in EDGES:
        predicted_length = torch.linalg.norm(
            pred_pos[:, i] - pred_pos[:, j],
            dim=-1,
        )

        true_length = torch.linalg.norm(
            true_pos[:, i] - true_pos[:, j],
            dim=-1,
        )

        loss += (
            predicted_length - true_length
        ).abs().mean()

    return loss / len(EDGES)


def contact_stability_loss(
    pred_pos,
    true_pos,
    contact,
):
    # Current-pose proxy: penalize foot-position
    # errors only during stance.
    left_error = (
        pred_pos[:, 5]
        - true_pos[:, 5]
    ).abs().mean(-1) * contact[:, 0]

    right_error = (
        pred_pos[:, 6]
        - true_pos[:, 6]
    ).abs().mean(-1) * contact[:, 1]

    return (
        left_error.mean()
        + right_error.mean()
    ) / 2


def compute_losses(
    out,
    b,
    weights,
    horizon_s,
    mode_class_weights=None,
    orientation_class_weights=None,
):
    """
    out:
        current_angles       [B, 6, 3]
        future_angles        [B, H, 6, 3]
        segment_positions    [B, 7, 3]
        contact_logits       [B, 2]
        mode_logits          [B, 7]
        orientation_logits   [B, 5]

    b:
        current_angles       [B, 6, 3]
        future_angles        [B, H, 6, 3]
        segment_positions    [B, 7, 3]
        contact              [B, 2]
        walk_mode            [B]
        walk_orientation     [B]
    """

    # 1. Current + future joint-angle prediction
    la = (
        angular_loss(
            out["current_angles"],
            b["current_angles"],
        )
        + angular_loss(
            out["future_angles"],
            b["future_angles"],
        )
    )
    # 2. Cross-horizon average angular-velocity prediction
    horizon_s = horizon_s.to(
        device=out["future_angles"].device,
        dtype=out["future_angles"].dtype,
    )
    
    pred_velocity = (
        out["future_angles"]
        - out["current_angles"][:, None]
    ) / horizon_s[None, :, None, None]
    
    target_velocity = (
        b["future_angles"]
        - b["current_angles"][:, None]
    ) / horizon_s[None, :, None, None]
    
    # Fixed physical normalization in degrees per second.
    velocity_scale = torch.tensor(
        100.0,
        device=pred_velocity.device,
        dtype=pred_velocity.dtype,
    )
    
    pred_velocity_normalized = (
        pred_velocity / velocity_scale
    )
    
    target_velocity_normalized = (
        target_velocity / velocity_scale
    )
    
    lv = F.smooth_l1_loss(
        pred_velocity_normalized,
        target_velocity_normalized,
        beta=0.1,
    )

    # 3. Temporarily disabled
    ld = torch.zeros(
        (),
        device=out["future_angles"].device,
        dtype=out["future_angles"].dtype,
    )

    # 4. Bone/geometric consistency
    lb = bone_length_loss(
        out["segment_positions"],
        b["segment_positions"],
    )

    # 5. Temporarily disabled
    lc = torch.zeros(
        (),
        device=out["segment_positions"].device,
        dtype=out["segment_positions"].dtype,
    )

    # 6. Temporarily disabled
    ls = torch.zeros(
        (),
        device=out["future_angles"].device,
        dtype=out["future_angles"].dtype,
    )

    # 7. Auxiliary foot-contact classification
    lac = F.binary_cross_entropy_with_logits(
        out["contact_logits"],
        b["contact"],
    )

    # 8. Auxiliary walk-mode classification
    mode = b["walk_mode"].long()

    if (
        mode.min().item() < 0
        or mode.max().item()
        >= out["mode_logits"].shape[-1]
    ):
        raise ValueError(
            "walk_mode target range "
            f"[{mode.min().item()}, "
            f"{mode.max().item()}] "
            "does not match mode_logits "
            "class count "
            f"{out['mode_logits'].shape[-1]}."
        )

    if mode_class_weights is not None:
        mode_class_weights = mode_class_weights.to(
            device=out["mode_logits"].device,
            dtype=out["mode_logits"].dtype,
        )
        if (
            mode_class_weights.numel()
            != out["mode_logits"].shape[-1]
        ):
            raise ValueError(
                "mode_class_weights length does not match "
                "the number of mode classes."
            )

    lm = F.cross_entropy(
        out["mode_logits"],
        mode,
        weight=mode_class_weights,
    )

    # 9. Auxiliary walk-orientation classification
    if "orientation_logits" not in out:
        raise KeyError(
            "Model output is missing "
            "'orientation_logits'."
        )

    if "walk_orientation" not in b:
        raise KeyError(
            "Batch is missing "
            "'walk_orientation'."
        )

    orientation = b[
        "walk_orientation"
    ].long()

    if (
        orientation.min().item() < 0
        or orientation.max().item()
        >= out["orientation_logits"].shape[-1]
    ):
        raise ValueError(
            "walk_orientation target range "
            f"[{orientation.min().item()}, "
            f"{orientation.max().item()}] "
            "does not match orientation_logits "
            "class count "
            f"{out['orientation_logits'].shape[-1]}."
        )

    if orientation_class_weights is not None:
        orientation_class_weights = (
            orientation_class_weights.to(
                device=out["orientation_logits"].device,
                dtype=out["orientation_logits"].dtype,
            )
        )
        if (
            orientation_class_weights.numel()
            != out["orientation_logits"].shape[-1]
        ):
            raise ValueError(
                "orientation_class_weights length does not "
                "match the number of orientation classes."
            )

    lo = F.cross_entropy(
        out["orientation_logits"],
        orientation,
        weight=orientation_class_weights,
    )

    parts = {
        "angle": la,
        "velocity": lv,
        "derivative": ld,
        "bone": lb,
        "contact": lc,
        "smooth": ls,
        "auxiliary_contact": lac,
        "auxiliary_mode": lm,
        "auxiliary_orientation": lo,
    }

    total = sum(
        float(weights.get(name, 0.0))
        * value
        for name, value in parts.items()
    )

    parts["total"] = total
    return parts