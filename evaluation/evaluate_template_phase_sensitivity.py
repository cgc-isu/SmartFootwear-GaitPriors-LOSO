#!/usr/bin/env python3
"""
Three population gait-template baselines for NEWMMGD LOSO evaluation: mode-unconditioned, predicted-mode, and oracle mode-conditioned.

Fair-comparison principle
-------------------------
For each held-out LOSO subject:
  1) Build mode-conditioned population templates from TRAINING subjects only.
     Validation and held-out test subjects are excluded.
  2) Run the held-out subject through the trained D2-TP checkpoint.
  3) For each detected gait cycle, infer its locomotion mode from the D2-TP
     mode head by majority vote across all causal windows inside the cycle.
     Ties are resolved by the mean softmax probability.
  4) Select the population template using that PREDICTED mode, never the
     ground-truth mode.
  5) Compare the selected template against the held-out subject's GT sagittal
     Z trajectory using the same gait-cycle metrics as the oracle-template
     evaluator.

Important:
- Ground-truth mode is retained ONLY for reporting mode-classification
  accuracy/confusion and condition-stratified error. It is never used to
  select the predicted-mode template.
- Ground-truth contact is used to define heel-strike-to-heel-strike cycles,
  matching the existing offline gait-cycle evaluator. This is an evaluation
  coordinate system, not a claim of fully online phase availability.
- Templates are equal-subject averages: cycles are first averaged within
  each training subject, then across subjects.
- Sagittal axis is fixed to Z to match the final analysis.

Expected fold layout
--------------------
D2-TP model root:
  <model-root>/test_XX/config_loso.yaml
  <model-root>/test_XX/best_mode_f1.pt

GT cycle source root (only GT columns are used):
  <cycles-root>/test_XX/gait_cycle_eval/all_gait_cycles_angles.csv

If your evaluator stores all_gait_cycles_angles.csv deeper, the loader also
searches recursively under each test_XX directory and requires exactly one
match.

Example
-------
python scripts/evaluate_template_phase_sensitivity.py \
  --subjects 1,2,3,4,5,7,8,10,12,13,14,15,16,17,18,19,22,23,24,25 \
  --model-root runs/LOSO_final/D2 \
  --mode-model d2 \
  --cycles-root runs/LOSO_final/D2 \
  --output-dir runs/LOSO_predicted_mode_template \
  --n-val 2 \
  --evaluation-stride-frames 2 \
  --batch-size 32
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from torch.utils.data import DataLoader

from ssvmocap.data.dataset import NEWMMGDWindowDataset
from ssvmocap.models.model import SparseSensorVirtualMoCap
from ssvmocap.models.model_d2_tpa import SparseSensorVirtualMoCapTPA
from ssvmocap.utils.config import load_config
from ssvmocap.utils.seed import set_seed


FAMILY_ORDER = ["Hip", "Knee", "Ankle"]
MODE_NAMES = [
    "walk",
    "stairs_down",
    "stairs_up",
    "slope_down",
    "slope_up",
    "pavement_down",
    "pavement_up",
]


def parse_subjects(text: str) -> list[int]:
    text = text.strip()
    if "-" in text and "," not in text:
        a, b = text.split("-", 1)
        a, b = int(a), int(b)
        step = 1 if b >= a else -1
        return list(range(a, b + step, step))
    values = [int(x.strip()) for x in text.split(",") if x.strip()]
    if len(values) != len(set(values)):
        raise ValueError("Duplicate subject IDs are not allowed.")
    if not values:
        raise ValueError("No subject IDs were provided.")
    return values


def make_fold(subjects: list[int], test_subject: int, n_val: int):
    """Same deterministic rotating validation split used by prior LOSO scripts."""
    i = subjects.index(test_subject)
    ordered_remaining = [
        subjects[(i + offset) % len(subjects)]
        for offset in range(1, len(subjects))
        if subjects[(i + offset) % len(subjects)] != test_subject
    ]
    val_subjects = ordered_remaining[:n_val]
    train_subjects = [
        s for s in subjects
        if s != test_subject and s not in val_subjects
    ]
    return train_subjects, val_subjects


def joint_family(joint: str) -> str:
    j = str(joint).lower()
    if "hip" in j:
        return "Hip"
    if "knee" in j:
        return "Knee"
    if "ankle" in j:
        return "Ankle"
    return "Other"


def safe_pearson_r(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def dominant_extremum(values):
    values = np.asarray(values, dtype=float)
    med = float(np.nanmedian(values))
    imax = int(np.nanargmax(values))
    imin = int(np.nanargmin(values))
    vmax = float(values[imax])
    vmin = float(values[imin])
    if abs(vmax - med) >= abs(vmin - med):
        return "max", imax, vmax
    return "min", imin, vmin


def find_cycle_csv(cycles_root: Path, subject: int) -> Path:
    """Locate the CURRENT-angle gait-cycle CSV for one LOSO subject.

    Future-horizon files under future_* directories are excluded.
    """
    fold = cycles_root / f"test_{subject:02d}"

    direct = fold / "gait_cycle_eval" / "all_gait_cycles_angles.csv"
    if direct.exists():
        return direct

    matches = sorted(fold.rglob("all_gait_cycles_angles.csv"))
    current_matches = [
        p for p in matches
        if not any(part.startswith("future_") for part in p.parts)
    ]

    if len(current_matches) == 1:
        return current_matches[0]

    subject_dir = f"subject_{subject:02d}"
    preferred = [p for p in current_matches if p.parent.name == subject_dir]
    if len(preferred) == 1:
        return preferred[0]

    preferred_video_false = [
        p for p in current_matches
        if "video_false" in p.parts and p.parent.name == subject_dir
    ]
    if len(preferred_video_false) == 1:
        return preferred_video_false[0]

    if not current_matches:
        raise FileNotFoundError(
            f"No CURRENT all_gait_cycles_angles.csv found under {fold}. "
            f"All discovered files={matches}"
        )

    raise RuntimeError(
        "Multiple CURRENT all_gait_cycles_angles.csv files remain under "
        f"{fold}. Please use an unambiguous --cycles-root. "
        f"Current candidates={current_matches}"
    )


def canonicalize(df: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "subject": ["subject", "subject_id"],
        "mode_name": ["mode_name", "walk_mode", "mode"],
        "joint": ["joint", "joint_name"],
        "axis": ["axis", "angle_axis"],
        "gait_percent": [
            "gait_percent", "gait_cycle_percent", "cycle_percent"
        ],
        "true_angle": ["true_angle", "gt_angle", "ground_truth"],
        "course": ["course", "task_name", "task"],
        "orientation_name": [
            "orientation_name", "walk_orientation", "orientation"
        ],
        "record": ["record", "record_id"],
        "segment": ["segment", "segment_id"],
        "step": ["step", "cycle", "gait_cycle"],
    }
    lower = {c.lower(): c for c in df.columns}
    ren = {}
    for target, options in aliases.items():
        for option in options:
            if option.lower() in lower:
                ren[lower[option.lower()]] = target
                break
    return df.rename(columns=ren)


def load_subject_gt_cycles(cycles_root: Path, subject: int) -> pd.DataFrame:
    p = find_cycle_csv(cycles_root, subject)
    df = canonicalize(pd.read_csv(p))
    required = {
        "mode_name", "joint", "axis", "gait_percent", "true_angle"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{p} is missing columns: {sorted(missing)}")

    df["subject"] = subject
    df["axis"] = df["axis"].astype(str).str.upper()
    df = df[df["axis"] == "Z"].copy()
    df["joint_family"] = df["joint"].map(joint_family)
    df = df[df["joint_family"].isin(FAMILY_ORDER)].copy()
    return df


def build_mode_templates(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Equal-subject mode-conditioned population template.
    """
    subject_mean = (
        train_df.groupby(
            ["subject", "mode_name", "joint", "axis", "gait_percent"],
            as_index=False,
        )["true_angle"]
        .mean()
        .rename(columns={"true_angle": "subject_gt_mean"})
    )

    template = (
        subject_mean.groupby(
            ["mode_name", "joint", "axis", "gait_percent"],
            as_index=False,
        )["subject_gt_mean"]
        .mean()
        .rename(columns={"subject_gt_mean": "template_angle"})
    )
    return template



def build_unconditioned_template(train_df: pd.DataFrame) -> pd.DataFrame:
    """
    Equal-subject MODE-UNCONDITIONED population template.

    The template uses no locomotion-mode information:
      1) average cycles within each training subject at
         joint × axis × gait percentage;
      2) average subject means across training subjects.
    """
    subject_mean = (
        train_df.groupby(
            ["subject", "joint", "axis", "gait_percent"],
            as_index=False,
        )["true_angle"]
        .mean()
        .rename(columns={"true_angle": "subject_gt_mean"})
    )

    template = (
        subject_mean.groupby(
            ["joint", "axis", "gait_percent"],
            as_index=False,
        )["subject_gt_mean"]
        .mean()
        .rename(columns={"subject_gt_mean": "template_angle"})
    )
    return template


def move_batch_to_device(batch, device):
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device) if torch.is_tensor(value) else value
    return out


def _batch_text(batch, key, i, default=""):
    if key not in batch:
        return default
    value = batch[key]
    if isinstance(value, (list, tuple)):
        return str(value[i])
    if torch.is_tensor(value):
        v = value[i]
        return str(v.item() if v.numel() == 1 else v)
    return str(value)


def split_contiguous_segments(record_results):
    """
    Match the existing gait-cycle evaluator:
    split when GT course/mode/orientation changes or temporal order breaks.

    GT semantics are used only to define evaluation segments; they are not used
    for template selection.
    """
    if not record_results:
        return []

    ordered = sorted(record_results, key=lambda item: item["anchor_index"])
    segments = []
    current = [ordered[0]]

    for item in ordered[1:]:
        previous = current[-1]
        same_semantics = (
            item["task_name"] == previous["task_name"]
            and item["true_mode_class"] == previous["true_mode_class"]
            and item["orientation_class"] == previous["orientation_class"]
        )
        monotonic = (
            item["anchor_index"] > previous["anchor_index"]
            and item["time_ms"] > previous["time_ms"]
        )
        if same_semantics and monotonic:
            current.append(item)
        else:
            segments.append(current)
            current = [item]

    segments.append(current)
    return segments


def detect_gait_cycles(
    contact,
    time_s,
    foot_index=0,
    min_duration=0.6,
    max_duration=2.0,
):
    if len(contact) < 3:
        return []
    foot_contact = contact[:, foot_index] >= 0.5
    heel_strikes = np.where(
        foot_contact[1:] & (~foot_contact[:-1])
    )[0] + 1

    cycles = []
    for start, end in zip(heel_strikes[:-1], heel_strikes[1:]):
        duration = float(time_s[end] - time_s[start])
        if min_duration <= duration <= max_duration:
            cycles.append((int(start), int(end)))
    return cycles


def choose_predicted_mode(classes, probabilities) -> tuple[int, float]:
    """
    Majority vote across windows in one gait cycle.
    Tie-breaker: largest mean softmax probability among tied classes.
    Returns (class, confidence).
    """
    classes = np.asarray(classes, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    counts = Counter(classes.tolist())
    max_count = max(counts.values())
    tied = sorted([c for c, n in counts.items() if n == max_count])

    mean_prob = probabilities.mean(axis=0)
    if len(tied) == 1:
        chosen = tied[0]
    else:
        chosen = max(tied, key=lambda c: mean_prob[c])

    return int(chosen), float(mean_prob[chosen])


def infer_cycle_modes(
    config_path: Path,
    checkpoint_path: Path,
    subject: int,
    evaluation_stride_frames: int,
    batch_size: int,
    min_cycle_duration: float,
    max_cycle_duration: float,
    foot: str,
    mode_model: str,
):
    """
    Run D2-TP on one held-out subject and return one row per detected cycle
    with predicted locomotion mode.
    """
    config = load_config(config_path)
    set_seed(int(config.get("seed", 42)))

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    data_config = dict(config["data"])
    model_config = dict(config["model"])

    # Force the same deployment setting used in the final sensor-only model.
    use_video = bool(data_config.get("use_video", False))
    if use_video:
        raise ValueError(
            "Three-template evaluation uses the "
            "sensor-only D2-TP model; config.data.use_video must be false."
        )

    dataset = NEWMMGDWindowDataset(
        root=data_config["root"],
        courses=data_config["courses"],
        subject_ids=[subject],
        sampling_hz=data_config["sampling_hz"],
        short_window_s=data_config["short_window_s"],
        long_window_s=data_config["long_window_s"],
        stride_frames=evaluation_stride_frames,
        horizons_ms=data_config["horizons_ms"],
        use_video=False,
        video_size=data_config["video_size"],
        roi_size=data_config["roi_size"],
        gaze_y_origin=data_config["gaze_y_origin"],
        use_insole_imu=data_config["use_insole_imu"],
        return_metadata=True,
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    # Keep inference architecture exactly compatible with the checkpoint.
    # D2 and D2-TP use different model classes and slightly different config keys.
    model_config["use_video"] = False
    model_config["num_walk_modes"] = dataset.num_walk_modes

    if mode_model == "d2":
        # Never pass the obsolete/wrong keyword to the D2 constructor.
        model_config.pop("num_orientations", None)
        # Original D2 checkpoints use SparseSensorVirtualMoCap.
        # Remove only keys introduced by the TPA extension, if present.
        for key in (
            "enable_phase_head",
            "use_endpoint_attention",
            "attention_heads",
            "attention_dropout",
            "attention_ff_multiplier",
        ):
            model_config.pop(key, None)

        # Match the constructor used by the trained D2 model.
        # The correct keyword is num_walk_orientations (not num_orientations).
        if hasattr(dataset, "num_walk_orientations"):
            model_config["num_walk_orientations"] = (
                dataset.num_walk_orientations
            )

        model = SparseSensorVirtualMoCap(
            sensor_dim=len(dataset.sensor_cols),
            left_sensor_dim=len(dataset.left_sensor_cols),
            right_sensor_dim=len(dataset.right_sensor_cols),
            horizons=len(data_config["horizons_ms"]),
            **model_config,
        ).to(device)

    elif mode_model == "d2tp":
        # D2-TP checkpoints use SparseSensorVirtualMoCapTPA.
        # Remove legacy keys not consumed by the TPA model constructor.
        for key in (
            "gated_fusion",
            "bilateral_foot_encoding",
            "residual_graph",
            "predict_full_future",
            "temporal_layers",
            "temporal_pyramid_scales",
            "temporal_pyramid_branch_hidden",
            "quartz_channels",
            "quartz_kernels",
            "quartz_repeats",
        ):
            model_config.pop(key, None)

        model_config["num_walk_orientations"] = (
            dataset.num_walk_orientations
        )

        model = SparseSensorVirtualMoCapTPA(
            sensor_dim=len(dataset.sensor_cols),
            left_sensor_dim=len(dataset.left_sensor_cols),
            right_sensor_dim=len(dataset.right_sensor_cols),
            horizons=len(data_config["horizons_ms"]),
            **model_config,
        ).to(device)

    else:
        raise ValueError(
            f"Unsupported --mode-model: {mode_model}. "
            "Choose 'd2' or 'd2tp'."
        )

    ckpt = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    state = ckpt["model_state_dict"]

    # Fail loudly on architecture mismatch. This is important because the
    # predicted-mode baseline must use the actual LOSO checkpoint without
    # silently dropping unmatched parameters.
    try:
        model.load_state_dict(state)  # strict=True by default
    except RuntimeError as exc:
        raise RuntimeError(
            f"Checkpoint/model mismatch for subject S{subject:02d}. "
            f"--mode-model={mode_model}, checkpoint={checkpoint_path}. "
            "Use --mode-model d2 for original D2 checkpoints and "
            "--mode-model d2tp for D2-TP checkpoints.\n"
            f"Original error:\n{exc}"
        ) from exc

    model.eval()

    class_to_mode = {
        int(v): str(k)
        for k, v in dataset.walk_mode_to_class.items()
    }

    results = []
    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            output = model(batch)
            probs = torch.softmax(
                output["mode_logits"], dim=-1
            )
            pred_cls = probs.argmax(dim=-1)

            bs = int(pred_cls.shape[0])
            for i in range(bs):
                orientation_class = int(
                    batch["walk_orientation"][i].item()
                )
                results.append({
                    "record_index": int(
                        batch["_record_index"][i].item()
                    ),
                    "anchor_index": int(
                        batch["_anchor_index"][i].item()
                    ),
                    "time_ms": float(
                        batch["_anchor_time_ms"][i].item()
                    ),
                    "task_name": _batch_text(
                        batch, "_task_text", i
                    ),
                    "true_mode_class": int(
                        batch["walk_mode"][i].item()
                    ),
                    "true_mode_name": _batch_text(
                        batch, "_walk_mode_name", i
                    ),
                    "orientation_class": orientation_class,
                    "orientation_name": _batch_text(
                        batch, "_walk_orientation_name", i
                    ),
                    "contact": (
                        batch["contact"][i]
                        .detach().cpu().numpy()
                    ),
                    "pred_mode_class": int(
                        pred_cls[i].item()
                    ),
                    "pred_mode_probs": (
                        probs[i].detach().cpu().numpy()
                    ),
                })

    foot_index = 0 if foot == "left" else 1
    cycle_rows = []
    record_ids = sorted({r["record_index"] for r in results})

    for record_id in record_ids:
        record_results = [
            r for r in results if r["record_index"] == record_id
        ]
        segments = split_contiguous_segments(record_results)

        for segment_id, segment_results in enumerate(segments, start=1):
            if len(segment_results) < 20:
                continue

            time_s = np.asarray(
                [r["time_ms"] for r in segment_results],
                dtype=np.float64,
            ) / 1000.0
            contacts = np.stack(
                [r["contact"] for r in segment_results]
            )
            pred_classes = np.asarray(
                [r["pred_mode_class"] for r in segment_results],
                dtype=np.int64,
            )
            pred_probs = np.stack(
                [r["pred_mode_probs"] for r in segment_results]
            )

            keep = np.concatenate(
                [[True], np.diff(time_s) > 0]
            )
            time_s = time_s[keep]
            contacts = contacts[keep]
            pred_classes = pred_classes[keep]
            pred_probs = pred_probs[keep]

            if len(time_s) < 20:
                continue

            cycles = detect_gait_cycles(
                contacts,
                time_s,
                foot_index=foot_index,
                min_duration=min_cycle_duration,
                max_duration=max_cycle_duration,
            )

            metadata = segment_results[0]
            for step_index, (start, end) in enumerate(cycles):
                chosen, confidence = choose_predicted_mode(
                    pred_classes[start:end + 1],
                    pred_probs[start:end + 1],
                )
                true_cls = int(metadata["true_mode_class"])
                cycle_rows.append({
                    "subject": subject,
                    "record": int(record_id),
                    "segment": int(segment_id),
                    "step": int(step_index),
                    "course": metadata["task_name"],
                    "orientation_name": metadata["orientation_name"],
                    "true_mode_class": true_cls,
                    "true_mode_name": class_to_mode[true_cls],
                    "pred_mode_class": chosen,
                    "pred_mode_name": class_to_mode[chosen],
                    "pred_mode_confidence": confidence,
                    "mode_correct": int(chosen == true_cls),
                    "cycle_start_time_s": float(time_s[start]),
                    "cycle_end_time_s": float(time_s[end]),
                    "n_windows_in_cycle": int(end - start + 1),
                })

    if not cycle_rows:
        raise RuntimeError(
            f"No valid gait cycles detected for subject {subject}."
        )
    return pd.DataFrame(cycle_rows), dataset.walk_mode_to_class


def attach_predicted_modes_to_gt_cycles(
    gt_cycles: pd.DataFrame,
    cycle_modes: pd.DataFrame,
) -> pd.DataFrame:
    """
    Match neural predicted modes to the existing all_gait_cycles_angles.csv.

    The existing evaluator numbers cycles within record/segment. Some versions
    use step indices starting at 0 and some may use 1. We first attempt exact
    matching and then a +1/-1 step-offset recovery, but never use GT mode for
    template selection.
    """
    required_gt = {"record", "segment", "step"}
    missing = required_gt - set(gt_cycles.columns)
    if missing:
        raise ValueError(
            "GT all_gait_cycles_angles.csv must contain record, segment, step "
            f"for predicted-mode matching; missing={sorted(missing)}"
        )

    gt = gt_cycles.copy()
    cm = cycle_modes.copy()

    # Normalize to integer-like keys.
    for c in ("record", "segment", "step"):
        gt[c] = pd.to_numeric(gt[c], errors="raise").astype(int)
        cm[c] = pd.to_numeric(cm[c], errors="raise").astype(int)

    pred_cols = [
        "record", "segment", "step",
        "pred_mode_class", "pred_mode_name",
        "pred_mode_confidence", "mode_correct",
        "true_mode_class", "true_mode_name",
        "cycle_start_time_s", "cycle_end_time_s",
    ]

    def attempt(offset):
        temp = cm[pred_cols].copy()
        temp["step"] = temp["step"] + offset
        merged = gt.merge(
            temp,
            on=["record", "segment", "step"],
            how="left",
            validate="many_to_one",
        )
        coverage = float(
            merged["pred_mode_name"].notna().mean()
        )
        return merged, coverage

    candidates = [attempt(0), attempt(1), attempt(-1)]
    merged, coverage = max(candidates, key=lambda x: x[1])

    if coverage < 0.999:
        missing_keys = (
            merged.loc[
                merged["pred_mode_name"].isna(),
                ["record", "segment", "step"],
            ]
            .drop_duplicates()
            .head(20)
        )
        raise RuntimeError(
            f"Could match predicted modes to only {coverage:.2%} of GT rows. "
            "This usually means the cycle evaluator and this script used "
            "different foot/stride/min-max cycle settings. First missing keys:\n"
            f"{missing_keys}"
        )
    return merged


def compute_predicted_template_metrics(
    test_df: pd.DataFrame,
    template: pd.DataFrame,
    unconditioned_template: pd.DataFrame,
) -> pd.DataFrame:
    """
    Select template by PREDICTED mode.

    If the predicted mode has no valid gait-cycle template among the training
    subjects, fall back to the mode-unconditioned population template.

    This fallback is deployable and does NOT use ground-truth mode. It avoids
    dropping difficult cycles or using an oracle replacement. The fallback
    usage is explicitly recorded for later reporting.
    """
    if "phase_estimated_template_angle" in test_df.columns:
        # NEW PHASE-ONLY PATH. Mode labels are exactly those produced by the
        # original completed-cycle mode-voting pipeline.
        merged = test_df.copy()
        merged["template_angle"] = merged["phase_estimated_template_angle"]
        merged["template_fallback_used"] = merged[
            "phase_template_fallback_used"
        ].astype(bool)
        missing_mask = merged["template_angle"].isna()
    else:
        # ORIGINAL REFERENCE-PHASE PATH -- UNCHANGED.
        template_for_merge = template.rename(
            columns={"mode_name": "pred_mode_name"}
        )
        merged = test_df.merge(
            template_for_merge,
            on=["pred_mode_name", "joint", "axis", "gait_percent"],
            how="left",
            validate="many_to_one",
        )
        missing_mask = merged["template_angle"].isna()
        merged["template_fallback_used"] = False

    if missing_mask.any():
        fallback_lookup = unconditioned_template.rename(
            columns={"template_angle": "fallback_template_angle"}
        )

        fallback_values = (
            merged.loc[
                missing_mask,
                ["joint", "axis", "gait_percent"],
            ]
            .merge(
                fallback_lookup,
                on=["joint", "axis", "gait_percent"],
                how="left",
                validate="many_to_one",
            )["fallback_template_angle"]
            .to_numpy()
        )

        merged.loc[
            missing_mask, "template_angle"
        ] = fallback_values
        merged.loc[
            missing_mask, "template_fallback_used"
        ] = True

        if merged["template_angle"].isna().any():
            missing = (
                merged.loc[
                    merged["template_angle"].isna(),
                    [
                        "pred_mode_name", "joint",
                        "axis", "gait_percent"
                    ],
                ]
                .drop_duplicates()
                .head(20)
            )
            raise RuntimeError(
                "Both predicted-mode and unconditioned templates are "
                "missing required training-subject template points. "
                f"Missing examples:\n{missing}"
            )

    id_cols = [
        c for c in [
            "subject", "course", "mode_name", "orientation_name",
            "pred_mode_name", "pred_mode_class", "pred_mode_confidence",
            "mode_correct", "template_fallback_used",
            "joint", "axis", "record", "segment", "step",
        ]
        if c in merged.columns
    ]

    rows = []
    for keys, g in merged.groupby(
        id_cols, dropna=False, sort=False
    ):
        g = g.sort_values("gait_percent")
        pct = g["gait_percent"].to_numpy(float)
        gt = g["true_angle"].to_numpy(float)
        pred = g["template_angle"].to_numpy(float)

        ok = np.isfinite(pct) & np.isfinite(gt) & np.isfinite(pred)
        pct, gt, pred = pct[ok], gt[ok], pred[ok]
        if len(gt) < 3:
            continue

        err = pred - gt
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        gt_rom = float(np.max(gt) - np.min(gt))
        pred_rom = float(np.max(pred) - np.min(pred))
        nmae = (
            100.0 * mae / gt_rom if gt_rom > 1e-8 else np.nan
        )
        nrmse = (
            100.0 * rmse / gt_rom if gt_rom > 1e-8 else np.nan
        )
        r = safe_pearson_r(gt, pred)

        peak_type, gt_i, gt_peak = dominant_extremum(gt)
        pred_i = (
            int(np.argmax(pred))
            if peak_type == "max"
            else int(np.argmin(pred))
        )
        pred_peak = float(pred[pred_i])
        peak_angle_signed = pred_peak - gt_peak
        peak_timing_signed = float(
            pct[pred_i] - pct[gt_i]
        )
        rom_signed = pred_rom - gt_rom

        phase = {}
        for a, b in [
            (0, 20), (20, 40), (40, 60),
            (60, 80), (80, 100.000001),
        ]:
            mask = (pct >= a) & (pct < b)
            key = (
                f"phase_mae_{a:02d}_"
                f"{min(int(b),100):02d}_deg"
            )
            phase[key] = (
                float(np.mean(np.abs(err[mask])))
                if mask.any() else np.nan
            )

        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(id_cols, key_tuple))
        row.update({
            "joint_family": joint_family(
                row.get("joint", "")
            ),
            "mae_deg": mae,
            "rmse_deg": rmse,
            "gt_rom_deg": gt_rom,
            "pred_rom_deg": pred_rom,
            "nmae_rom_pct": nmae,
            "nrmse_rom_pct": nrmse,
            "pearson_r": r,
            "peak_type": peak_type,
            "peak_angle_error_deg": abs(
                peak_angle_signed
            ),
            "peak_angle_signed_error_deg":
                peak_angle_signed,
            "peak_timing_error_pct": abs(
                peak_timing_signed
            ),
            "peak_timing_signed_error_pct":
                peak_timing_signed,
            "rom_error_deg": abs(rom_signed),
            "rom_signed_error_deg": rom_signed,
            **phase,
        })
        rows.append(row)

    return pd.DataFrame(rows)



# -----------------------------------------------------------------------------
# NEW: Phase-only ablation. Original template and mode-voting logic are intact.
# -----------------------------------------------------------------------------
PHASE_COLUMNS = (
    "participant_id", "record_index", "anchor_index", "time_ms",
    "foot", "phase_pred_pct", "phase_pred_sin", "phase_pred_cos",
)


def load_left_phase_predictions(source: Path, subjects: list[int]) -> dict[int, dict[int, pd.DataFrame]]:
    """Load only required columns, in chunks; never load the huge angle JSON column.

    Accept the combined all_phase_predictions.csv or a directory of per-fold
    phase_predictions_*.csv. A directory containing all_phase_predictions.csv
    always uses only the combined file to prevent duplicate predictions.
    """
    if source.is_file():
        paths = [source]
    elif source.is_dir():
        combined = source / "all_phase_predictions.csv"
        paths = [combined] if combined.exists() else sorted(source.rglob("phase_predictions_*.csv"))
    else:
        raise FileNotFoundError(f"Phase predictions not found: {source}")
    if not paths:
        raise FileNotFoundError(f"No phase_predictions_*.csv in {source}")

    selected = set(subjects)
    chunks_by_subject = {subject: [] for subject in subjects}
    for path in paths:
        columns = pd.read_csv(path, nrows=0).columns.tolist()
        necessary = set(PHASE_COLUMNS[:6])
        missing = necessary - set(columns)
        if missing:
            raise KeyError(f"{path}: missing phase columns {sorted(missing)}")
        usecols = list(necessary) + [c for c in PHASE_COLUMNS[6:] if c in columns]
        print(f"Loading LEFT-foot predicted phases from {path}")
        for chunk in pd.read_csv(path, usecols=usecols, chunksize=150000):
            chunk = chunk.loc[
                chunk["foot"].astype(str).str.lower().eq("left")
                & chunk["participant_id"].isin(selected)
            ].copy()
            if chunk.empty:
                continue
            for subject, group in chunk.groupby("participant_id", sort=False):
                chunks_by_subject[int(subject)].append(group)

    result = {}
    for subject in subjects:
        if not chunks_by_subject[subject]:
            raise RuntimeError(f"No LEFT-foot predictions for S{subject:02d}")
        df = pd.concat(chunks_by_subject[subject], ignore_index=True)
        df["record_index"] = pd.to_numeric(df["record_index"], errors="raise").astype(int)
        df["anchor_index"] = pd.to_numeric(df["anchor_index"], errors="raise").astype(int)
        df["time_ms"] = pd.to_numeric(df["time_ms"], errors="raise")
        df["phase_pred_pct"] = pd.to_numeric(df["phase_pred_pct"], errors="raise")
        if df.duplicated(["record_index", "anchor_index"]).any():
            raise ValueError(f"S{subject:02d}: duplicate (record_index, anchor_index) phase predictions")
        if (df["phase_pred_pct"].isna() | ~np.isfinite(df["phase_pred_pct"])).any():
            raise ValueError(f"S{subject:02d}: invalid phase predictions")
        result[subject] = {}
        for record, group in df.groupby("record_index"):
            group = group.sort_values("time_ms").reset_index(drop=True)
            if not group["time_ms"].is_monotonic_increasing or group["time_ms"].duplicated().any():
                raise ValueError(f"S{subject:02d}, record {record}: non-unique or unordered times")
            result[subject][int(record)] = group
        print(f"  S{subject:02d}: {len(df):,} left-foot anchor predictions")
    return result


def build_phase_estimated_test_df(test_with_mode: pd.DataFrame,
                                  phase_record_map: dict[int, pd.DataFrame],
                                  mode_template: pd.DataFrame,
                                  unconditioned_template: pd.DataFrame,
                                  max_phase_age_ms: float = 80.0):
    """Project existing cycle-normalized ground truth onto PAST-only phase estimates.

    The GT waveform grid is 0..100% with 101 points; for each point its original
    time is reconstructed from the original selected contact-based cycle's
    start/end timestamps. Predicted phase is ZOH from the latest already
    observed anchor. No future predictions are sampled/interpolated. A cycle
    lacking phase observations is excluded in its entirety; the original MAE
    is subsequently restricted to precisely those same eligible cycles.
    """
    needed = {"record", "segment", "step", "cycle_start_time_s",
              "cycle_end_time_s", "gait_percent", "pred_mode_name",
              "joint", "axis", "true_angle"}
    missing = needed - set(test_with_mode.columns)
    if missing:
        raise KeyError(f"Input lacks required columns: {sorted(missing)}")
    if max_phase_age_ms <= 0:
        raise ValueError("max_phase_age_ms must be positive")

    # Build lookups exactly from ORIGINAL mode-conditioned population templates.
    mode_lookup = {}
    for (mode, joint, axis), g in mode_template.groupby(["mode_name", "joint", "axis"]):
        g = g.sort_values("gait_percent")
        mode_lookup[(str(mode), str(joint), str(axis))] = (
            g["gait_percent"].to_numpy(float), g["template_angle"].to_numpy(float))
    fallback_lookup = {}
    for (joint, axis), g in unconditioned_template.groupby(["joint", "axis"]):
        g = g.sort_values("gait_percent")
        fallback_lookup[(str(joint), str(axis))] = (
            g["gait_percent"].to_numpy(float), g["template_angle"].to_numpy(float))

    # Key each cycle by original evaluator's (record, segment, step).
    # Process one cycle at a time and reuse the same phase trajectory for 6 joints.
    keyed = test_with_mode.groupby(["record", "segment", "step"], sort=False)
    projected_parts = []
    exclusions = []
    for (record, segment, step), cycle in keyed:
        record = int(record)
        key = (record, int(segment), int(step))
        try:
            first = cycle.iloc[0]
            t0 = float(first["cycle_start_time_s"]) * 1000.0
            t1 = float(first["cycle_end_time_s"]) * 1000.0
            if not np.isfinite(t0 + t1) or t1 <= t0:
                raise ValueError("invalid cycle start/end times")
            if record not in phase_record_map:
                raise ValueError("missing record in phase export")
            phase_df = phase_record_map[record]
            times = phase_df["time_ms"].to_numpy(float)
            percent = phase_df["phase_pred_pct"].to_numpy(float)

            unique_pct = np.sort(cycle["gait_percent"].astype(float).unique())
            if len(unique_pct) < 3:
                raise ValueError("too few gait-percent points")
            if np.any((unique_pct < 0) | (unique_pct > 100)):
                raise ValueError("gait_percent outside [0,100]")
            sample_times = t0 + (t1 - t0) * (unique_pct / 100.0)
            # PAST-ONLY sample-and-hold (no next prediction / no test-time GT phase).
            loc = np.searchsorted(times, sample_times, side="right") - 1
            if np.any(loc < 0):
                raise ValueError("phase prediction starts after cycle sample")
            ages = sample_times - times[loc]
            if np.any(ages < -1e-5) or np.any(ages > max_phase_age_ms):
                raise ValueError("phase predictions missing/too old within cycle")
            predicted_pct = percent[loc]
            pct_map = dict(zip(unique_pct.tolist(), predicted_pct.tolist()))
            piece = cycle.copy()
            piece["phase_estimated_pct"] = piece["gait_percent"].astype(float).map(pct_map)
            if piece["phase_estimated_pct"].isna().any():
                raise ValueError("phase-to-GT percentage alignment failed")

            piece["phase_estimated_template_angle"] = np.nan
            piece["phase_template_fallback_used"] = False
            for (joint, axis), gg in piece.groupby(["joint", "axis"], sort=False):
                mode = str(gg["pred_mode_name"].iloc[0])
                lookup = mode_lookup.get((mode, str(joint), str(axis)))
                fallback = lookup is None
                if fallback:
                    lookup = fallback_lookup.get((str(joint), str(axis)))
                if lookup is None:
                    raise ValueError(f"no population template: {mode}/{joint}/{axis}")
                xp, yp = lookup
                piece.loc[gg.index, "phase_estimated_template_angle"] = np.interp(
                    gg["phase_estimated_pct"].to_numpy(float), xp, yp)
                piece.loc[gg.index, "phase_template_fallback_used"] = bool(fallback)
            if piece["phase_estimated_template_angle"].isna().any():
                raise ValueError("some joint angles were not reconstructed")
            projected_parts.append(piece)
        except (ValueError, KeyError) as exc:
            exclusions.append({"record": key[0], "segment": key[1],
                               "step": key[2], "reason": str(exc)})

    if not projected_parts:
        raise RuntimeError("No cycles could be projected onto predicted gait phase. "
                           "Check timestamps, phase-file coverage and --max-phase-age-ms.")
    projected = pd.concat(projected_parts, ignore_index=True)
    diag = pd.DataFrame(exclusions, columns=["record", "segment", "step", "reason"])
    n_cycles_all = len(keyed)
    print(f"  phase-only eligible cycles={len(projected_parts)}/{n_cycles_all}; "
          f"excluded={len(exclusions)}")
    return projected, diag


def matched_phase_only_comparison(reference_cycle: pd.DataFrame,
                                  estimated_cycle: pd.DataFrame):
    """Compute A vs B differences on identical cycle/joint entries."""
    keys = ["subject", "record", "segment", "step", "joint", "axis", "joint_family"]
    original = reference_cycle[keys + ["mae_deg"]].rename(
        columns={"mae_deg": "reference_phase_mae_deg"})
    new = estimated_cycle[keys + ["mae_deg"]].rename(
        columns={"mae_deg": "estimated_phase_mae_deg"})
    paired = original.merge(new, on=keys, how="inner", validate="one_to_one")
    if len(paired) != len(new):
        raise RuntimeError("Matched phase-only comparison lost estimated-phase cycle rows")
    paired["delta_mae_estimated_minus_reference_deg"] = (
        paired["estimated_phase_mae_deg"] - paired["reference_phase_mae_deg"])
    return paired


def summarize_phase_only(pairs: pd.DataFrame):
    subject = pairs.groupby(["subject", "joint_family"], as_index=False).agg(
        n_matched_cycles=("reference_phase_mae_deg", "size"),
        reference_phase_mae_deg=("reference_phase_mae_deg", "mean"),
        estimated_phase_mae_deg=("estimated_phase_mae_deg", "mean"),
        delta_mae_estimated_minus_reference_deg=(
            "delta_mae_estimated_minus_reference_deg", "mean"),
    )
    summary_rows = []
    for joint in FAMILY_ORDER:
        x = subject[subject["joint_family"] == joint]
        for col in ["reference_phase_mae_deg", "estimated_phase_mae_deg",
                    "delta_mae_estimated_minus_reference_deg"]:
            vals = x[col].to_numpy(float)
            summary_rows.append({"joint_family": joint, "metric": col,
                                 "n_subjects": len(vals), "mean_deg": float(np.mean(vals)),
                                 "sd_deg": float(np.std(vals, ddof=1)) if len(vals)>1 else np.nan})
    return subject, pd.DataFrame(summary_rows)

def compute_oracle_template_metrics(
    test_df: pd.DataFrame,
    template: pd.DataFrame,
) -> pd.DataFrame:
    """
    ORACLE template: select template using the test cycle's ground-truth mode.
    This is intentionally privileged and should be reported as an oracle
    reference, not a deployable baseline.
    """
    merged = test_df.merge(
        template,
        on=["mode_name", "joint", "axis", "gait_percent"],
        how="left",
        validate="many_to_one",
    )
    if merged["template_angle"].isna().any():
        missing = (
            merged.loc[
                merged["template_angle"].isna(),
                ["mode_name", "joint", "axis", "gait_percent"],
            ]
            .drop_duplicates()
            .head(20)
        )
        raise RuntimeError(
            "Oracle template is missing training template points. "
            f"Examples:\n{missing}"
        )
    return _compute_metrics_from_merged(merged)


def compute_unconditioned_template_metrics(
    test_df: pd.DataFrame,
    template: pd.DataFrame,
) -> pd.DataFrame:
    """
    MODE-UNCONDITIONED template: no GT mode and no predicted mode is used.
    Every test cycle uses the same joint-specific population waveform.
    """
    merged = test_df.merge(
        template,
        on=["joint", "axis", "gait_percent"],
        how="left",
        validate="many_to_one",
    )
    if merged["template_angle"].isna().any():
        missing = (
            merged.loc[
                merged["template_angle"].isna(),
                ["joint", "axis", "gait_percent"],
            ]
            .drop_duplicates()
            .head(20)
        )
        raise RuntimeError(
            "Unconditioned template is missing training template points. "
            f"Examples:\n{missing}"
        )
    return _compute_metrics_from_merged(merged)


def _compute_metrics_from_merged(merged: pd.DataFrame) -> pd.DataFrame:
    """
    Common per-cycle waveform metrics for all three template methods.
    """
    id_cols = [
        c for c in [
            "subject", "course", "mode_name", "orientation_name",
            "pred_mode_name", "pred_mode_class", "pred_mode_confidence",
            "mode_correct", "joint", "axis", "record", "segment", "step",
        ]
        if c in merged.columns
    ]

    rows = []
    for keys, g in merged.groupby(
        id_cols, dropna=False, sort=False
    ):
        g = g.sort_values("gait_percent")
        pct = g["gait_percent"].to_numpy(float)
        gt = g["true_angle"].to_numpy(float)
        pred = g["template_angle"].to_numpy(float)

        ok = np.isfinite(pct) & np.isfinite(gt) & np.isfinite(pred)
        pct, gt, pred = pct[ok], gt[ok], pred[ok]
        if len(gt) < 3:
            continue

        err = pred - gt
        mae = float(np.mean(np.abs(err)))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        gt_rom = float(np.max(gt) - np.min(gt))
        pred_rom = float(np.max(pred) - np.min(pred))
        nmae = (
            100.0 * mae / gt_rom if gt_rom > 1e-8 else np.nan
        )
        nrmse = (
            100.0 * rmse / gt_rom if gt_rom > 1e-8 else np.nan
        )
        r = safe_pearson_r(gt, pred)

        peak_type, gt_i, gt_peak = dominant_extremum(gt)
        pred_i = (
            int(np.argmax(pred))
            if peak_type == "max"
            else int(np.argmin(pred))
        )
        pred_peak = float(pred[pred_i])
        peak_angle_signed = pred_peak - gt_peak
        peak_timing_signed = float(
            pct[pred_i] - pct[gt_i]
        )
        rom_signed = pred_rom - gt_rom

        phase = {}
        for a, b in [
            (0, 20), (20, 40), (40, 60),
            (60, 80), (80, 100.000001),
        ]:
            mask = (pct >= a) & (pct < b)
            key = (
                f"phase_mae_{a:02d}_"
                f"{min(int(b),100):02d}_deg"
            )
            phase[key] = (
                float(np.mean(np.abs(err[mask])))
                if mask.any() else np.nan
            )

        key_tuple = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(id_cols, key_tuple))
        row.update({
            "joint_family": joint_family(
                row.get("joint", "")
            ),
            "mae_deg": mae,
            "rmse_deg": rmse,
            "gt_rom_deg": gt_rom,
            "pred_rom_deg": pred_rom,
            "nmae_rom_pct": nmae,
            "nrmse_rom_pct": nrmse,
            "pearson_r": r,
            "peak_type": peak_type,
            "peak_angle_error_deg": abs(
                peak_angle_signed
            ),
            "peak_angle_signed_error_deg":
                peak_angle_signed,
            "peak_timing_error_pct": abs(
                peak_timing_signed
            ),
            "peak_timing_signed_error_pct":
                peak_timing_signed,
            "rom_error_deg": abs(rom_signed),
            "rom_signed_error_deg": rom_signed,
            **phase,
        })
        rows.append(row)

    return pd.DataFrame(rows)


def summarize_subject_joint(per_cycle):
    metrics = [
        "mae_deg", "rmse_deg", "nmae_rom_pct",
        "nrmse_rom_pct", "pearson_r",
        "peak_angle_error_deg", "peak_timing_error_pct",
        "rom_error_deg",
        "phase_mae_00_20_deg", "phase_mae_20_40_deg",
        "phase_mae_40_60_deg", "phase_mae_60_80_deg",
        "phase_mae_80_100_deg",
    ]
    rows = []
    for (subject, family), g in per_cycle.groupby(
        ["subject", "joint_family"], dropna=False
    ):
        row = {
            "subject": int(subject),
            "joint_family": family,
            "n_cycles": int(len(g)),
        }
        for metric in metrics:
            if metric not in g.columns:
                continue
            v = pd.to_numeric(
                g[metric], errors="coerce"
            ).to_numpy(float)
            v = v[np.isfinite(v)]
            row[metric] = (
                float(np.mean(v)) if len(v) else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_subject_true_mode(per_cycle):
    metrics = [
        "mae_deg", "rmse_deg", "nmae_rom_pct",
        "pearson_r", "rom_error_deg",
    ]
    rows = []
    true_mode_col = (
        "mode_name" if "mode_name" in per_cycle.columns
        else "true_mode_name"
    )
    for (subject, mode), g in per_cycle.groupby(
        ["subject", true_mode_col], dropna=False
    ):
        row = {
            "subject": int(subject),
            "true_mode_name": mode,
            "n_cycles": int(len(g)),
            "mode_cycle_accuracy": float(
                pd.to_numeric(
                    g["mode_correct"], errors="coerce"
                ).mean()
            ),
        }
        for metric in metrics:
            v = pd.to_numeric(
                g[metric], errors="coerce"
            ).to_numpy(float)
            v = v[np.isfinite(v)]
            row[metric] = (
                float(np.mean(v)) if len(v) else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_loso(subject_joint, method_name: str):
    metrics = [
        "mae_deg", "rmse_deg", "nmae_rom_pct",
        "nrmse_rom_pct", "pearson_r",
        "peak_angle_error_deg", "peak_timing_error_pct",
        "rom_error_deg",
        "phase_mae_00_20_deg", "phase_mae_20_40_deg",
        "phase_mae_40_60_deg", "phase_mae_60_80_deg",
        "phase_mae_80_100_deg",
    ]
    rows = []
    for family in FAMILY_ORDER:
        g = subject_joint[
            subject_joint["joint_family"] == family
        ]
        if g.empty:
            continue
        row = {
            "method": method_name,
            "joint_family": family,
            "n_subjects": int(g["subject"].nunique()),
        }
        for metric in metrics:
            if metric not in g.columns:
                continue
            v = pd.to_numeric(
                g[metric], errors="coerce"
            ).to_numpy(float)
            v = v[np.isfinite(v)]
            row[f"{metric}_mean"] = (
                float(np.mean(v)) if len(v) else np.nan
            )
            row[f"{metric}_sd"] = (
                float(np.std(v, ddof=1))
                if len(v) > 1 else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def cycle_level_mode_report(cycle_mode_df):
    """
    One vote per gait cycle (not one vote per joint/axis row).
    """
    unique = cycle_mode_df.drop_duplicates(
        ["subject", "record", "segment", "step"]
    ).copy()

    accuracy = float(unique["mode_correct"].mean())
    classes = list(range(len(MODE_NAMES)))
    cm = np.zeros(
        (len(classes), len(classes)), dtype=int
    )
    for _, r in unique.iterrows():
        t = int(r["true_mode_class"])
        p = int(r["pred_mode_class"])
        cm[t, p] += 1

    per_class = []
    for c, name in enumerate(MODE_NAMES):
        tp = cm[c, c]
        support = cm[c].sum()
        predicted = cm[:, c].sum()
        recall = tp / support if support else np.nan
        precision = tp / predicted if predicted else np.nan
        f1 = (
            2 * precision * recall / (precision + recall)
            if np.isfinite(precision)
            and np.isfinite(recall)
            and (precision + recall) > 0
            else np.nan
        )
        per_class.append({
            "class": c,
            "mode_name": name,
            "support_cycles": int(support),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    f1_values = [
        r["f1"] for r in per_class
        if np.isfinite(r["f1"])
    ]
    macro_f1 = (
        float(np.mean(f1_values))
        if f1_values else np.nan
    )
    return {
        "cycle_accuracy": accuracy,
        "cycle_macro_f1": macro_f1,
        "class_order": MODE_NAMES,
        "confusion_matrix": cm.tolist(),
        "per_class": per_class,
        "n_cycles": int(len(unique)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--subjects",
        required=True,
        help="Comma-separated IDs, e.g. "
             "1,2,3,4,5,7,8,10,12,13,14,15,16,17,18,19,22,23,24,25",
    )
    p.add_argument(
        "--model-root",
        type=Path,
        required=True,
        help="D2-TP LOSO root containing test_XX/config_loso.yaml "
             "and test_XX/best_mode_f1.pt",
    )
    p.add_argument(
        "--mode-model",
        choices=["d2", "d2tp"],
        default="d2",
        help=(
            "Model architecture used only to obtain predicted locomotion "
            "modes. Use 'd2' with original D2 LOSO checkpoints, or 'd2tp' "
            "with D2-TP LOSO checkpoints. Default: d2."
        ),
    )
    p.add_argument(
        "--cycles-root",
        type=Path,
        required=True,
        help="Root containing GT all_gait_cycles_angles.csv for all subjects. "
             "Only GT columns are used.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    p.add_argument("--n-val", type=int, default=2)
    p.add_argument(
        "--evaluation-stride-frames",
        type=int,
        default=2,
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument(
        "--min-cycle-duration",
        type=float,
        default=0.6,
    )
    p.add_argument(
        "--max-cycle-duration",
        type=float,
        default=2.0,
    )
    p.add_argument(
        "--foot",
        choices=["left", "right"],
        default="left",
        help="Must match the gait-cycle file generation setting.",
    )
    p.add_argument(
        "--phase-predictions", type=Path, default=None,
        help="all_phase_predictions.csv OR directory containing per-fold phase_predictions_*.csv; "
             "only LEFT foot is used for the original left-HS templates.",
    )
    p.add_argument(
        "--max-phase-age-ms", type=float, default=80.0,
        help="Maximum age of last available predicted-phase anchor (past-only lookup).",
    )
    args = p.parse_args()

    subjects = parse_subjects(args.subjects)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Predicted-mode source architecture: {args.mode_model}")
    print("Loading GT gait-cycle data...")
    subject_gt = {}
    for subject in subjects:
        subject_gt[subject] = load_subject_gt_cycles(
            args.cycles_root, subject
        )
        print(
            f"  S{subject:02d}: "
            f"{len(subject_gt[subject])} sagittal rows"
        )

    phase_predictions = (
        load_left_phase_predictions(args.phase_predictions, subjects)
        if args.phase_predictions is not None else None
    )
    all_phase_estimated_metrics = []
    all_phase_only_pairs = []
    all_predicted_metrics = []
    all_oracle_metrics = []
    all_unconditioned_metrics = []
    all_cycle_modes = []
    manifest = []

    for test_subject in subjects:
        train_subjects, val_subjects = make_fold(
            subjects, test_subject, args.n_val
        )
        fold = args.model_root / f"test_{test_subject:02d}"
        config_path = fold / "config_loso.yaml"
        checkpoint_path = fold / "best_mode_f1.pt"

        if not config_path.exists():
            raise FileNotFoundError(
                f"Missing fold config: {config_path}"
            )
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Missing checkpoint: {checkpoint_path}"
            )

        print("\n" + "=" * 78)
        print(
            f"S{test_subject:02d}: "
            f"train={train_subjects}, val={val_subjects}"
        )

        train_df = pd.concat(
            [subject_gt[s] for s in train_subjects],
            ignore_index=True,
        )
        mode_template = build_mode_templates(train_df)
        unconditioned_template = build_unconditioned_template(train_df)

        cycle_modes, mapping = infer_cycle_modes(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            subject=test_subject,
            evaluation_stride_frames=(
                args.evaluation_stride_frames
            ),
            batch_size=args.batch_size,
            min_cycle_duration=args.min_cycle_duration,
            max_cycle_duration=args.max_cycle_duration,
            foot=args.foot,
            mode_model=args.mode_model,
        )

        test_df = subject_gt[test_subject].copy()
        test_with_pred_mode = attach_predicted_modes_to_gt_cycles(
            test_df,
            cycle_modes,
        )

        predicted_metrics = compute_predicted_template_metrics(
            test_with_pred_mode,
            mode_template,
            unconditioned_template,
        )
        predicted_metrics["test_subject"] = test_subject
        predicted_metrics["method"] = (
            "Predicted-mode population template"
        )

        if phase_predictions is not None:
            phase_df, exclusions = build_phase_estimated_test_df(
                test_with_pred_mode,
                phase_predictions[test_subject],
                mode_template,
                unconditioned_template,
                max_phase_age_ms=args.max_phase_age_ms,
            )
            phase_metrics = compute_predicted_template_metrics(
                phase_df, mode_template, unconditioned_template)
            phase_metrics["test_subject"] = test_subject
            phase_metrics["method"] = "Phase-estimated predicted-mode population template"
            phase_pairs = matched_phase_only_comparison(
                predicted_metrics, phase_metrics)
            all_phase_estimated_metrics.append(phase_metrics)
            all_phase_only_pairs.append(phase_pairs)
        else:
            phase_metrics, exclusions = None, None

        oracle_metrics = compute_oracle_template_metrics(
            test_with_pred_mode,
            mode_template,
        )
        oracle_metrics["test_subject"] = test_subject
        oracle_metrics["method"] = (
            "Oracle mode-conditioned population template"
        )

        unconditioned_metrics = (
            compute_unconditioned_template_metrics(
                test_with_pred_mode,
                unconditioned_template,
            )
        )
        unconditioned_metrics["test_subject"] = test_subject
        unconditioned_metrics["method"] = (
            "Mode-unconditioned population template"
        )

        fold_dir = (
            args.output_dir / f"test_{test_subject:02d}"
        )
        fold_dir.mkdir(parents=True, exist_ok=True)

        mode_template.to_csv(
            fold_dir / "training_mode_templates.csv",
            index=False,
        )
        unconditioned_template.to_csv(
            fold_dir / "training_unconditioned_template.csv",
            index=False,
        )
        cycle_modes.to_csv(
            fold_dir / "predicted_mode_per_cycle.csv",
            index=False,
        )
        predicted_metrics.to_csv(
            fold_dir / "predicted_mode_template_per_cycle.csv",
            index=False,
        )
        if phase_metrics is not None:
            phase_metrics.to_csv(
                fold_dir / "phase_estimated_template_per_cycle.csv", index=False)
            phase_pairs.to_csv(
                fold_dir / "phase_only_matched_per_cycle.csv", index=False)
            exclusions.to_csv(
                fold_dir / "phase_only_excluded_cycles.csv", index=False)
        oracle_metrics.to_csv(
            fold_dir / "oracle_mode_template_per_cycle.csv",
            index=False,
        )
        unconditioned_metrics.to_csv(
            fold_dir / "unconditioned_template_per_cycle.csv",
            index=False,
        )

        mode_report = cycle_level_mode_report(cycle_modes)
        with (
            fold_dir / "predicted_mode_cycle_report.json"
        ).open("w", encoding="utf-8") as f:
            json.dump(
                mode_report, f,
                ensure_ascii=False, indent=2,
            )

        print(
            f"  cycle mode accuracy="
            f"{mode_report['cycle_accuracy']:.4f}, "
            f"macro-F1="
            f"{mode_report['cycle_macro_f1']:.4f}, "
            f"n_cycles={mode_report['n_cycles']}"
        )

        fallback_cycle_df = predicted_metrics[
            [
                "subject", "record", "segment", "step",
                "template_fallback_used",
            ]
        ].drop_duplicates()

        fallback_cycle_rate = float(
            fallback_cycle_df["template_fallback_used"].mean()
        )
        fallback_cycle_count = int(
            fallback_cycle_df["template_fallback_used"].sum()
        )

        print(
            f"  predicted-template fallback="
            f"{fallback_cycle_count}/{len(fallback_cycle_df)} cycles "
            f"({fallback_cycle_rate:.2%})"
        )

        all_predicted_metrics.append(predicted_metrics)
        all_oracle_metrics.append(oracle_metrics)
        all_unconditioned_metrics.append(unconditioned_metrics)
        all_cycle_modes.append(cycle_modes)

        manifest.append({
            "test_subject": test_subject,
            "train_subjects": train_subjects,
            "val_subjects_excluded_from_template":
                val_subjects,
            "checkpoint": str(checkpoint_path),
            "config": str(config_path),
            "mode_model": args.mode_model,
            "n_train_subjects": len(train_subjects),
            "n_predicted_cycles": int(len(cycle_modes)),
            "cycle_mode_accuracy":
                mode_report["cycle_accuracy"],
            "cycle_mode_macro_f1":
                mode_report["cycle_macro_f1"],
            "predicted_template_fallback_cycles":
                fallback_cycle_count,
            "predicted_template_fallback_rate":
                fallback_cycle_rate,
            "walk_mode_mapping": {
                str(k): int(v)
                for k, v in mapping.items()
            },
        })

    if phase_predictions is not None:
        estimated_per_cycle = pd.concat(all_phase_estimated_metrics, ignore_index=True)
        phase_only_pairs = pd.concat(all_phase_only_pairs, ignore_index=True)
        estimated_per_cycle.to_csv(
            args.output_dir / "phase_estimated_template_per_cycle.csv", index=False)
        phase_only_pairs.to_csv(
            args.output_dir / "phase_only_matched_per_cycle.csv", index=False)
        phase_subject_joint, phase_loso_summary = summarize_phase_only(phase_only_pairs)
        phase_subject_joint.to_csv(
            args.output_dir / "phase_only_matched_by_subject_joint.csv", index=False)
        phase_loso_summary.to_csv(
            args.output_dir / "phase_only_matched_loso_summary.csv", index=False)
        estimated_subject_joint = summarize_subject_joint(estimated_per_cycle)
        estimated_subject_joint.to_csv(
            args.output_dir / "phase_estimated_template_by_subject_joint.csv", index=False)
        estimated_summary = summarize_loso(
            estimated_subject_joint, "Phase-estimated predicted-mode population template")
        estimated_summary.to_csv(
            args.output_dir / "phase_estimated_template_loso_summary.csv", index=False)
        print("\nPHASE-ONLY MATCHED RESULTS (estimated phase minus reference phase):")
        print(phase_loso_summary.to_string(index=False))

    predicted_per_cycle = pd.concat(
        all_predicted_metrics, ignore_index=True
    )
    oracle_per_cycle = pd.concat(
        all_oracle_metrics, ignore_index=True
    )
    unconditioned_per_cycle = pd.concat(
        all_unconditioned_metrics, ignore_index=True
    )
    all_modes = pd.concat(
        all_cycle_modes, ignore_index=True
    )

    predicted_subject_joint = summarize_subject_joint(
        predicted_per_cycle
    )
    oracle_subject_joint = summarize_subject_joint(
        oracle_per_cycle
    )
    unconditioned_subject_joint = summarize_subject_joint(
        unconditioned_per_cycle
    )

    predicted_subject_mode = summarize_subject_true_mode(
        predicted_per_cycle
    )
    oracle_subject_mode = summarize_subject_true_mode(
        oracle_per_cycle
    )
    unconditioned_subject_mode = summarize_subject_true_mode(
        unconditioned_per_cycle
    )

    predicted_summary = summarize_loso(
        predicted_subject_joint,
        "Predicted-mode population template",
    )
    oracle_summary = summarize_loso(
        oracle_subject_joint,
        "Oracle mode-conditioned population template",
    )
    unconditioned_summary = summarize_loso(
        unconditioned_subject_joint,
        "Mode-unconditioned population template",
    )

    comparison_summary = pd.concat(
        [
            unconditioned_summary,
            predicted_summary,
            oracle_summary,
        ],
        ignore_index=True,
    )

    combined_per_cycle = pd.concat(
        [
            unconditioned_per_cycle,
            predicted_per_cycle,
            oracle_per_cycle,
        ],
        ignore_index=True,
    )
    combined_subject_joint = pd.concat(
        [
            unconditioned_subject_joint.assign(
                method="Mode-unconditioned population template"
            ),
            predicted_subject_joint.assign(
                method="Predicted-mode population template"
            ),
            oracle_subject_joint.assign(
                method="Oracle mode-conditioned population template"
            ),
        ],
        ignore_index=True,
    )

    overall_mode_report = cycle_level_mode_report(
        all_modes
    )

    # -------------------------
    # Save method-specific files
    # -------------------------
    unconditioned_per_cycle.to_csv(
        args.output_dir
        / "unconditioned_template_per_cycle.csv",
        index=False,
    )
    predicted_per_cycle.to_csv(
        args.output_dir
        / "predicted_mode_template_per_cycle.csv",
        index=False,
    )
    oracle_per_cycle.to_csv(
        args.output_dir
        / "oracle_mode_template_per_cycle.csv",
        index=False,
    )

    unconditioned_subject_joint.to_csv(
        args.output_dir
        / "unconditioned_template_by_subject_joint.csv",
        index=False,
    )
    predicted_subject_joint.to_csv(
        args.output_dir
        / "predicted_mode_template_by_subject_joint.csv",
        index=False,
    )
    oracle_subject_joint.to_csv(
        args.output_dir
        / "oracle_mode_template_by_subject_joint.csv",
        index=False,
    )

    unconditioned_subject_mode.to_csv(
        args.output_dir
        / "unconditioned_template_by_subject_true_mode.csv",
        index=False,
    )
    predicted_subject_mode.to_csv(
        args.output_dir
        / "predicted_mode_template_by_subject_true_mode.csv",
        index=False,
    )
    oracle_subject_mode.to_csv(
        args.output_dir
        / "oracle_mode_template_by_subject_true_mode.csv",
        index=False,
    )

    unconditioned_summary.to_csv(
        args.output_dir
        / "unconditioned_template_loso_summary.csv",
        index=False,
    )
    predicted_summary.to_csv(
        args.output_dir
        / "predicted_mode_template_loso_summary.csv",
        index=False,
    )
    oracle_summary.to_csv(
        args.output_dir
        / "oracle_mode_template_loso_summary.csv",
        index=False,
    )

    # -------------------------
    # Save direct comparison files
    # -------------------------
    comparison_summary.to_csv(
        args.output_dir
        / "three_template_comparison_loso_summary.csv",
        index=False,
    )
    combined_per_cycle.to_csv(
        args.output_dir
        / "three_template_comparison_per_cycle.csv",
        index=False,
    )
    combined_subject_joint.to_csv(
        args.output_dir
        / "three_template_comparison_by_subject_joint.csv",
        index=False,
    )

    all_modes.to_csv(
        args.output_dir
        / "predicted_mode_all_cycles.csv",
        index=False,
    )

    with (
        args.output_dir
        / "predicted_mode_overall_cycle_report.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(
            overall_mode_report,
            f,
            ensure_ascii=False,
            indent=2,
        )

    with (
        args.output_dir
        / "three_template_fold_manifest.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(
            manifest,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\nDone.")
    print("\nThree-template LOSO comparison:")
    print(comparison_summary.to_string(index=False))
    print(
        "\nOverall D2-TP cycle-level mode accuracy:",
        f"{overall_mode_report['cycle_accuracy']:.4f}",
    )
    print(
        "Overall D2-TP cycle-level mode macro-F1:",
        f"{overall_mode_report['cycle_macro_f1']:.4f}",
    )


    predicted_unique_cycles = predicted_per_cycle[
        [
            "subject", "record", "segment", "step",
            "template_fallback_used",
        ]
    ].drop_duplicates()
    overall_fallback_rate = float(
        predicted_unique_cycles["template_fallback_used"].mean()
    )
    overall_fallback_count = int(
        predicted_unique_cycles["template_fallback_used"].sum()
    )
    print(
        "Overall predicted-template unconditioned fallback:",
        f"{overall_fallback_count}/{len(predicted_unique_cycles)} cycles "
        f"({overall_fallback_rate:.2%})",
    )


if __name__ == "__main__":
    main()
