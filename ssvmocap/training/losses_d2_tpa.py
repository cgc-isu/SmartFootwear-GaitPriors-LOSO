from __future__ import annotations

import torch
import torch.nn.functional as F


EDGES = [
    (0, 1), (0, 2), (1, 3),
    (2, 4), (3, 5), (4, 6),
]


def angular_elementwise(pred, target):
    difference = torch.deg2rad(pred - target)
    return 1.0 - torch.cos(difference)


def angular_loss(pred, target):
    return angular_elementwise(pred, target).mean()


def bone_length_loss(pred_pos, true_pos):
    loss = 0.0
    for i, j in EDGES:
        pred_len = torch.linalg.norm(
            pred_pos[:, i] - pred_pos[:, j], dim=-1
        )
        true_len = torch.linalg.norm(
            true_pos[:, i] - true_pos[:, j], dim=-1
        )
        loss = loss + (pred_len - true_len).abs().mean()
    return loss / len(EDGES)


def transition_aware_loss(
    pred,
    target,
    target_velocity_deg_s,
    alpha: float = 2.0,
    velocity_scale_deg_s: float = 150.0,
    max_extra_weight: float = 3.0,
):
    """
    EXTRA loss concentrated on rapid target-angle transitions.

    Baseline angular loss is kept separately. This term is:
        base_angle_error * extra_weight(speed)

    extra_weight -> 0 for near-static samples, so it does not duplicate the
    full baseline angle objective.
    """
    base = angular_elementwise(pred, target)

    speed = (
        target_velocity_deg_s.abs()
        / max(float(velocity_scale_deg_s), 1e-6)
    )
    extra = torch.clamp(
        float(alpha) * speed,
        min=0.0,
        max=float(max_extra_weight),
    )
    return (base * extra).mean()


def circular_phase_loss(pred_sincos, target_sincos, valid_mask):
    """
    pred/target: [B,2,2] for left/right [sin(phi), cos(phi)]
    valid_mask:  [B,2]
    """
    pred = F.normalize(pred_sincos, p=2, dim=-1, eps=1e-6)
    target = F.normalize(target_sincos, p=2, dim=-1, eps=1e-6)
    dot = (pred * target).sum(dim=-1).clamp(-1.0, 1.0)
    per_foot = 1.0 - dot

    mask = valid_mask.to(per_foot.dtype)
    denom = mask.sum().clamp_min(1.0)
    return (per_foot * mask).sum() / denom


def compute_losses(
    out,
    b,
    weights,
    horizon_s,
    mode_class_weights=None,
    orientation_class_weights=None,
    transition_config=None,
):
    transition_config = transition_config or {}

    # Baseline angle objective, unchanged.
    la = (
        angular_loss(out["current_angles"], b["current_angles"])
        + angular_loss(out["future_angles"], b["future_angles"])
    )

    # Existing cross-horizon average angular-velocity objective.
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

    velocity_scale = torch.tensor(
        100.0,
        device=pred_velocity.device,
        dtype=pred_velocity.dtype,
    )
    lv = F.smooth_l1_loss(
        pred_velocity / velocity_scale,
        target_velocity / velocity_scale,
        beta=0.1,
    )

    # New transition-aware term.
    transition_weight = float(weights.get("transition", 0.0))
    if transition_weight > 0.0:
        for key in (
            "current_angle_velocity_deg_s",
            "future_angle_velocity_deg_s",
        ):
            if key not in b:
                raise KeyError(
                    f"Transition loss enabled but batch is missing {key!r}."
                )

        lt = (
            transition_aware_loss(
                out["current_angles"],
                b["current_angles"],
                b["current_angle_velocity_deg_s"],
                alpha=float(
                    transition_config.get("alpha", 2.0)
                ),
                velocity_scale_deg_s=float(
                    transition_config.get(
                        "velocity_scale_deg_s", 150.0
                    )
                ),
                max_extra_weight=float(
                    transition_config.get(
                        "max_extra_weight", 3.0
                    )
                ),
            )
            + transition_aware_loss(
                out["future_angles"],
                b["future_angles"],
                b["future_angle_velocity_deg_s"],
                alpha=float(
                    transition_config.get("alpha", 2.0)
                ),
                velocity_scale_deg_s=float(
                    transition_config.get(
                        "velocity_scale_deg_s", 150.0
                    )
                ),
                max_extra_weight=float(
                    transition_config.get(
                        "max_extra_weight", 3.0
                    )
                ),
            )
        )
    else:
        lt = torch.zeros(
            (), device=out["current_angles"].device,
            dtype=out["current_angles"].dtype
        )

    # Circular bilateral gait-phase auxiliary supervision.
    phase_weight = float(weights.get("phase", 0.0))
    if phase_weight > 0.0:
        if "phase_sincos" not in out:
            raise KeyError(
                "loss.phase > 0 but model output has no 'phase_sincos'. "
                "Set model.enable_phase_head=true."
            )
        if "gait_phase_sincos" not in b or "gait_phase_valid" not in b:
            raise KeyError(
                "Phase loss enabled but TPA dataset targets are missing."
            )
        lp = circular_phase_loss(
            out["phase_sincos"],
            b["gait_phase_sincos"],
            b["gait_phase_valid"],
        )
    else:
        lp = torch.zeros(
            (), device=out["current_angles"].device,
            dtype=out["current_angles"].dtype
        )

    ld = torch.zeros_like(la)
    lb = bone_length_loss(
        out["segment_positions"],
        b["segment_positions"],
    )
    lc = torch.zeros_like(la)
    ls = torch.zeros_like(la)

    lac = F.binary_cross_entropy_with_logits(
        out["contact_logits"],
        b["contact"],
    )

    mode = b["walk_mode"].long()
    lm = F.cross_entropy(
        out["mode_logits"],
        mode,
        weight=mode_class_weights,
    )

    orientation = b["walk_orientation"].long()
    lo = F.cross_entropy(
        out["orientation_logits"],
        orientation,
        weight=orientation_class_weights,
    )

    parts = {
        "angle": la,
        "velocity": lv,
        "transition": lt,
        "phase": lp,
        "derivative": ld,
        "bone": lb,
        "contact": lc,
        "smooth": ls,
        "auxiliary_contact": lac,
        "auxiliary_mode": lm,
        "auxiliary_orientation": lo,
    }

    total = sum(
        float(weights.get(name, 0.0)) * value
        for name, value in parts.items()
    )
    parts["total"] = total
    return parts
