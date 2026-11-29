#!/usr/bin/env python3
"""
evaluate_loso_sagittal_current_future_dilated_tcn_tp_slim.py

Slim LOSO evaluator for the final Dilated TCN-TP sensor-only experiment.

Keeps only what is needed for the manuscript/final LOSO:
  - current sagittal Hip/Knee/Ankle gait-cycle angles
  - future sagittal angles at each configured horizon
  - MAE, RMSE, NMAE-ROM, NRMSE-ROM
  - Pearson r
  - peak-angle error
  - peak-timing error
  - ROM error
  - five 20%-wide phase-bin MAEs
  - per-mode and overall summaries
  - current all_gait_cycles_angles.csv for the mode-conditioned template baseline

Removed from the original evaluator:
  - all plotting / matplotlib
  - X/Y/Z pooled summaries
  - joint_angle_summary.csv / overview.csv
  - automatic sagittal-axis identification
  - redundant exoskeleton table hierarchy
  - course×mode×orientation image folders

For the final NEWMMGD LOSO protocol, sagittal axes default to Z.
Future predictions are aligned at TARGET TIME (t+h), not anchor time t.
"""

from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from ssvmocap.data.dataset import NEWMMGDWindowDataset
from ssvmocap.models.model_dilatedTCN_tpa import SparseSensorVirtualMoCapTPA
from ssvmocap.utils.config import load_config
from ssvmocap.utils.seed import set_seed


JOINT_NAMES = [
    "RightHip",
    "RightKnee",
    "RightAnkle",
    "LeftHip",
    "LeftKnee",
    "LeftAnkle",
]

FAMILIES = ["Hip", "Knee", "Ankle"]

ORIENTATION_CLASS_KEYS = (
    "walk_orientation",
    "_walk_orientation_class",
    "orientation",
    "orientation_class",
)
ORIENTATION_ID_KEYS = (
    "_walk_orientation_class",
    "walk_orientation",
    "_raw_orientation_id",
    "_orientation_id",
    "orientation",
    "orientation_class",
)
ORIENTATION_NAME_KEYS = (
    "_walk_orientation_name",
    "_orientation_name",
    "_orientation_text",
    "_orientation_label",
)


def move_batch_to_device(batch, device):
    return {
        k: v.to(device) if torch.is_tensor(v) else v
        for k, v in batch.items()
    }


def _batch_scalar(batch, keys, index, default=None):
    for key in keys:
        if key not in batch:
            continue
        value = batch[key]
        if torch.is_tensor(value):
            value = value[index]
            if value.numel() == 1:
                return value.item()
            return value.detach().cpu().numpy()
        try:
            return value[index]
        except (TypeError, IndexError, KeyError):
            return value
    return default


def _batch_text(batch, keys, index, default=None):
    value = _batch_scalar(batch, keys, index, default)
    return default if value is None else str(value)


def resolve_orientation_metadata(batch, index):
    orientation_class = _batch_scalar(
        batch, ORIENTATION_CLASS_KEYS, index, default=None
    )
    if orientation_class is None:
        raise KeyError(
            "Walk-orientation metadata is required to split contiguous segments."
        )
    orientation_id = _batch_scalar(
        batch, ORIENTATION_ID_KEYS, index, default=orientation_class
    )
    orientation_name = _batch_text(
        batch,
        ORIENTATION_NAME_KEYS,
        index,
        default=f"orientation_{int(orientation_class)}",
    )
    return int(orientation_id), int(orientation_class), orientation_name


def joint_family(joint_name):
    name = str(joint_name).lower()
    if "hip" in name:
        return "Hip"
    if "knee" in name:
        return "Knee"
    if "ankle" in name:
        return "Ankle"
    return "Other"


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


def split_contiguous_segments(record_results):
    """Split when course/mode/orientation changes or timestamps cease to rise."""
    if not record_results:
        return []

    ordered = sorted(record_results, key=lambda x: x["anchor_index"])
    segments = []
    current = [ordered[0]]

    for item in ordered[1:]:
        previous = current[-1]
        same_semantics = (
            item["task_name"] == previous["task_name"]
            and item["mode_id"] == previous["mode_id"]
            and item["mode_class"] == previous["mode_class"]
            and item["orientation_id"] == previous["orientation_id"]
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


def normalize_future_array(value, n_horizons):
    """Normalize one-sample future-angle array to [H, 6, 3]."""
    arr = np.asarray(value)

    if arr.shape == (n_horizons, 6, 3):
        return arr
    if arr.shape == (6, 3, n_horizons):
        return np.transpose(arr, (2, 0, 1))
    if arr.shape == (6, n_horizons, 3):
        return np.transpose(arr, (1, 0, 2))

    raise ValueError(
        "Unsupported future-angle shape. Expected [H,6,3], [6,3,H], "
        f"or [6,H,3] with H={n_horizons}; got {arr.shape}."
    )


def interp_values_at_phase(
    values,
    sample_time_s,
    cycle_start_s,
    cycle_end_s,
    n_points=101,
):
    """Interpolate [N,6,3] values to a normalized 0–100% gait cycle."""
    values = np.asarray(values)
    sample_time_s = np.asarray(sample_time_s, dtype=np.float64)

    mask = (
        np.isfinite(sample_time_s)
        & (sample_time_s >= cycle_start_s)
        & (sample_time_s <= cycle_end_s)
    )
    if int(mask.sum()) < 2:
        return None

    t = sample_time_s[mask]
    v = values[mask]

    order = np.argsort(t)
    t, v = t[order], v[order]

    keep = np.concatenate([[True], np.diff(t) > 0])
    t, v = t[keep], v[keep]
    if len(t) < 2:
        return None

    phase = (
        100.0 * (t - cycle_start_s) / (cycle_end_s - cycle_start_s)
    )
    new_phase = np.linspace(0.0, 100.0, n_points)

    result = np.empty((n_points, 6, 3), dtype=np.float32)
    for j in range(6):
        for a in range(3):
            result[:, j, a] = np.interp(
                new_phase, phase, v[:, j, a]
            )
    return result


def safe_pearson_r(true_values, pred_values):
    true_values = np.asarray(true_values, dtype=float)
    pred_values = np.asarray(pred_values, dtype=float)
    ok = np.isfinite(true_values) & np.isfinite(pred_values)
    true_values = true_values[ok]
    pred_values = pred_values[ok]

    if len(true_values) < 3:
        return np.nan
    if np.std(true_values) < 1e-8 or np.std(pred_values) < 1e-8:
        return np.nan
    return float(np.corrcoef(true_values, pred_values)[0, 1])


def dominant_extremum(values):
    values = np.asarray(values, dtype=float)
    median = float(np.nanmedian(values))
    max_idx = int(np.nanargmax(values))
    min_idx = int(np.nanargmin(values))
    max_val = float(values[max_idx])
    min_val = float(values[min_idx])

    if abs(max_val - median) >= abs(min_val - median):
        return "max", max_idx, max_val
    return "min", min_idx, min_val


def build_sagittal_cycle_rows(
    *,
    subject,
    encoder_name,
    use_video,
    record_id,
    segment_id,
    task_name,
    mode_id,
    mode_name,
    mode_class,
    orientation_id,
    orientation_name,
    orientation_class,
    step_index,
    true_cycle,
    pred_cycle,
    sagittal_mapping,
    horizon_ms=0,
    alignment="current",
):
    """Long-format sagittal rows only; this is also template-baseline input."""
    rows = []
    gait_percent = np.linspace(0.0, 100.0, true_cycle.shape[0])

    axis_to_index = {"X": 0, "Y": 1, "Z": 2}

    for joint_index, joint_name in enumerate(JOINT_NAMES):
        family = joint_family(joint_name)
        axis_name = sagittal_mapping[family]
        axis_index = axis_to_index[axis_name]

        true_values = true_cycle[:, joint_index, axis_index]
        pred_values = pred_cycle[:, joint_index, axis_index]

        for p_index, percent in enumerate(gait_percent):
            true_value = float(true_values[p_index])
            pred_value = float(pred_values[p_index])
            error = pred_value - true_value

            rows.append({
                "subject": int(subject),
                "temporal_encoder": encoder_name,
                "use_video": bool(use_video),
                "horizon_ms": int(horizon_ms),
                "alignment": alignment,
                "record": int(record_id),
                "segment": int(segment_id),
                "course": task_name,
                "mode_id": int(mode_id),
                "mode_name": mode_name,
                "mode_class": int(mode_class),
                "orientation_id": int(orientation_id),
                "orientation_name": orientation_name,
                "orientation_class": int(orientation_class),
                "step": int(step_index),
                "gait_percent": float(percent),
                "joint": joint_name,
                "joint_family": family,
                "axis": axis_name,
                "true_angle": true_value,
                "pred_angle": pred_value,
                "abs_error": abs(error),
                "squared_error": error * error,
            })
    return rows


def build_cycle_metrics(cycle_df):
    """Per-cycle sagittal pointwise + waveform metrics."""
    if cycle_df.empty:
        return pd.DataFrame()

    group_cols = [
        "subject",
        "temporal_encoder",
        "use_video",
        "horizon_ms",
        "alignment",
        "course",
        "mode_id",
        "mode_name",
        "mode_class",
        "orientation_id",
        "orientation_name",
        "orientation_class",
        "joint",
        "joint_family",
        "axis",
        "record",
        "segment",
        "step",
    ]

    rows = []

    for keys, group in cycle_df.groupby(
        group_cols, dropna=False, sort=False
    ):
        group = group.sort_values("gait_percent")

        gait_pct = group["gait_percent"].to_numpy(dtype=float)
        true = group["true_angle"].to_numpy(dtype=float)
        pred = group["pred_angle"].to_numpy(dtype=float)

        ok = np.isfinite(gait_pct) & np.isfinite(true) & np.isfinite(pred)
        gait_pct, true, pred = gait_pct[ok], true[ok], pred[ok]
        if len(true) < 3:
            continue

        error = pred - true
        mae = float(np.mean(np.abs(error)))
        rmse = float(np.sqrt(np.mean(error ** 2)))

        gt_rom = float(np.max(true) - np.min(true))
        pred_rom = float(np.max(pred) - np.min(pred))

        nmae = 100.0 * mae / gt_rom if gt_rom > 1e-6 else np.nan
        nrmse = 100.0 * rmse / gt_rom if gt_rom > 1e-6 else np.nan

        pearson_r = safe_pearson_r(true, pred)

        peak_type, gt_peak_idx, gt_peak = dominant_extremum(true)
        if peak_type == "max":
            pred_peak_idx = int(np.nanargmax(pred))
        else:
            pred_peak_idx = int(np.nanargmin(pred))

        pred_peak = float(pred[pred_peak_idx])

        peak_angle_signed = pred_peak - gt_peak
        peak_timing_signed = (
            float(gait_pct[pred_peak_idx]) - float(gait_pct[gt_peak_idx])
        )
        rom_signed = pred_rom - gt_rom

        phase_mae = {}
        for start, end in [
            (0, 20),
            (20, 40),
            (40, 60),
            (60, 80),
            (80, 100.000001),
        ]:
            mask = (gait_pct >= start) & (gait_pct < end)
            key = (
                f"phase_mae_{start:02d}_{min(int(end),100):02d}_deg"
            )
            phase_mae[key] = (
                float(np.mean(np.abs(error[mask])))
                if mask.any()
                else np.nan
            )

        rows.append({
            **dict(zip(group_cols, keys)),
            "n_points": int(len(true)),
            "mae_deg": mae,
            "rmse_deg": rmse,
            "gt_rom_deg": gt_rom,
            "pred_rom_deg": pred_rom,
            "nmae_rom_pct": nmae,
            "nrmse_rom_pct": nrmse,
            "pearson_r": pearson_r,
            "peak_type": peak_type,
            "gt_peak_angle_deg": float(gt_peak),
            "pred_peak_angle_deg": pred_peak,
            "peak_angle_signed_error_deg": float(peak_angle_signed),
            "peak_angle_error_deg": abs(float(peak_angle_signed)),
            "gt_peak_timing_pct": float(gait_pct[gt_peak_idx]),
            "pred_peak_timing_pct": float(gait_pct[pred_peak_idx]),
            "peak_timing_signed_error_pct": float(peak_timing_signed),
            "peak_timing_error_pct": abs(float(peak_timing_signed)),
            "rom_signed_error_deg": float(rom_signed),
            "rom_error_deg": abs(float(rom_signed)),
            **phase_mae,
        })

    return pd.DataFrame(rows)


METRIC_COLS = [
    "mae_deg",
    "rmse_deg",
    "nmae_rom_pct",
    "nrmse_rom_pct",
    "pearson_r",
    "peak_angle_error_deg",
    "peak_angle_signed_error_deg",
    "peak_timing_error_pct",
    "peak_timing_signed_error_pct",
    "rom_error_deg",
    "rom_signed_error_deg",
    "phase_mae_00_20_deg",
    "phase_mae_20_40_deg",
    "phase_mae_40_60_deg",
    "phase_mae_60_80_deg",
    "phase_mae_80_100_deg",
]


def aggregate_cycle_metrics(cycle_metrics, grouping):
    """Equal-cycle aggregation with mean/SD/median."""
    if cycle_metrics.empty:
        return pd.DataFrame()

    rows = []
    for keys, group in cycle_metrics.groupby(
        grouping, dropna=False, sort=True
    ):
        row = {
            **dict(zip(grouping, keys)),
            "n_steps": int(len(group)),
        }

        # Keep a useful ROM reference.
        rom = group["gt_rom_deg"].to_numpy(dtype=float)
        finite_rom = np.isfinite(rom)
        row["mean_gt_rom_deg"] = (
            float(np.mean(rom[finite_rom])) if finite_rom.any() else np.nan
        )

        for col in METRIC_COLS:
            values = group[col].to_numpy(dtype=float)
            finite = np.isfinite(values)
            row[f"{col}_mean"] = (
                float(np.mean(values[finite])) if finite.any() else np.nan
            )
            row[f"{col}_sd"] = (
                float(np.std(values[finite], ddof=1))
                if finite.sum() > 1
                else np.nan
            )
            row[f"{col}_median"] = (
                float(np.median(values[finite]))
                if finite.any()
                else np.nan
            )
        rows.append(row)

    return pd.DataFrame(rows)


def make_model(model_config, dataset, horizons, device):
    """Instantiate the Dilated TCN-TP model while filtering stale YAML-only keys."""
    cfg = dict(model_config)
    cfg["use_video"] = False
    cfg["num_walk_modes"] = dataset.num_walk_modes
    if hasattr(dataset, "num_orientations"):
        cfg["num_walk_orientations"] = dataset.num_orientations

    signature = inspect.signature(SparseSensorVirtualMoCapTPA.__init__)
    accepted = {
        name
        for name, parameter in signature.parameters.items()
        if name != "self"
        and parameter.kind
        not in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        )
    }

    explicit = {
        "sensor_dim",
        "left_sensor_dim",
        "right_sensor_dim",
        "horizons",
    }

    unsupported = sorted(set(cfg) - (accepted - explicit))
    if unsupported:
        print("Ignoring unsupported/legacy model config keys:", unsupported)

    cfg = {
        k: v for k, v in cfg.items()
        if k in accepted and k not in explicit
    }

    model = SparseSensorVirtualMoCapTPA(
        sensor_dim=len(dataset.sensor_cols),
        left_sensor_dim=len(dataset.left_sensor_cols),
        right_sensor_dim=len(dataset.right_sensor_cols),
        horizons=horizons,
        **cfg,
    ).to(device)

    return model


def parse_args():
    p = argparse.ArgumentParser(
        description="Slim sagittal current/future LOSO gait-cycle evaluator."
    )
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--subject", type=int, required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument(
        "--temporal-encoder",
        choices=[
            "standard_tcn",
            "dilated_tcn",
            "temporal_pyramid",
            "quartznet",
        ],
        default=None,
    )
    p.add_argument("--foot", choices=["left", "right"], default="left")
    p.add_argument("--evaluation-stride-frames", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--min-cycle-duration", type=float, default=0.6)
    p.add_argument("--max-cycle-duration", type=float, default=2.0)

    p.add_argument("--use-video", action="store_true")
    p.add_argument("--no-video", action="store_true")

    p.add_argument("--hip-sagittal-axis", choices=["X", "Y", "Z"], default="Z")
    p.add_argument("--knee-sagittal-axis", choices=["X", "Y", "Z"], default="Z")
    p.add_argument("--ankle-sagittal-axis", choices=["X", "Y", "Z"], default="Z")
    return p.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    set_seed(config["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    data_config = dict(config["data"])
    model_config = dict(config["model"])

    if args.temporal_encoder is not None:
        model_config["temporal_encoder"] = args.temporal_encoder

    # Final LOSO is sensor-only.
    use_video = False
    if args.use_video:
        raise ValueError(
            "This slim evaluator is intended for final sensor-only LOSO. "
            "Do not pass --use-video."
        )

    stride = (
        args.evaluation_stride_frames
        if args.evaluation_stride_frames is not None
        else data_config.get("evaluation_stride_frames", 2)
    )

    dataset = NEWMMGDWindowDataset(
        root=data_config["root"],
        courses=data_config["courses"],
        subject_ids=[args.subject],
        sampling_hz=data_config["sampling_hz"],
        short_window_s=data_config["short_window_s"],
        long_window_s=data_config["long_window_s"],
        stride_frames=stride,
        horizons_ms=data_config["horizons_ms"],
        use_video=False,
        video_size=data_config["video_size"],
        roi_size=data_config["roi_size"],
        gaze_y_origin=data_config["gaze_y_origin"],
        use_insole_imu=data_config["use_insole_imu"],
        return_metadata=True,
    )

    encoder_name = str(
        model_config.get("temporal_encoder", "standard_tcn")
    )
    horizons_ms = [int(x) for x in data_config["horizons_ms"]]

    print("Temporal encoder:", encoder_name)
    print("Use video:", False)
    print("Evaluation stride:", stride)
    print("Future horizons (ms):", horizons_ms)
    print(
        "Sensor dimensions:",
        f"global={len(dataset.sensor_cols)},",
        f"left={len(dataset.left_sensor_cols)},",
        f"right={len(dataset.right_sensor_cols)}",
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    model = make_model(
        model_config,
        dataset,
        len(horizons_ms),
        device,
    )

    checkpoint = torch.load(args.checkpoint, map_location=device)
    state_dict = checkpoint["model_state_dict"]
    model.load_state_dict(state_dict)
    model.eval()

    results = []

    with torch.no_grad():
        for batch in loader:
            batch = move_batch_to_device(batch, device)
            output = model(batch)

            if "future_angles" not in output:
                raise KeyError(
                    "Model output does not contain future_angles."
                )
            if "future_angles" not in batch:
                raise KeyError(
                    "Dataset batch does not contain future_angles."
                )

            batch_size = output["current_angles"].shape[0]

            for i in range(batch_size):
                (
                    orientation_id,
                    orientation_class,
                    orientation_name,
                ) = resolve_orientation_metadata(batch, i)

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
                    "mode_id": int(
                        batch["_raw_walk_mode_id"][i].item()
                    ),
                    "mode_class": int(
                        batch["walk_mode"][i].item()
                    ),
                    "mode_name": str(
                        batch["_walk_mode_name"][i]
                    ),
                    "orientation_id": orientation_id,
                    "orientation_class": orientation_class,
                    "orientation_name": orientation_name,
                    "task_name": str(
                        batch["_task_text"][i]
                    ),
                    "true_angle": (
                        batch["current_angles"][i]
                        .detach().cpu().numpy()
                    ),
                    "pred_angle": (
                        output["current_angles"][i]
                        .detach().cpu().numpy()
                    ),
                    "true_future": normalize_future_array(
                        batch["future_angles"][i]
                        .detach().cpu().numpy(),
                        len(horizons_ms),
                    ),
                    "pred_future": normalize_future_array(
                        output["future_angles"][i]
                        .detach().cpu().numpy(),
                        len(horizons_ms),
                    ),
                    "contact": (
                        batch["contact"][i]
                        .detach().cpu().numpy()
                    ),
                })

    output_root = (
        Path(args.output_dir)
        / f"encoder_{encoder_name}"
        / "video_false"
        / f"subject_{args.subject:02d}"
    )
    output_root.mkdir(parents=True, exist_ok=True)

    sagittal_mapping = {
        "Hip": args.hip_sagittal_axis,
        "Knee": args.knee_sagittal_axis,
        "Ankle": args.ankle_sagittal_axis,
    }
    print("Sagittal mapping:", sagittal_mapping)

    foot_index = 0 if args.foot == "left" else 1

    rows_by_horizon = {0: []}
    for h in horizons_ms:
        rows_by_horizon[h] = []

    record_ids = sorted({r["record_index"] for r in results})

    for record_id in record_ids:
        record_results = [
            r for r in results
            if r["record_index"] == record_id
        ]

        segments = split_contiguous_segments(record_results)

        for segment_id, segment_results in enumerate(
            segments, start=1
        ):
            if len(segment_results) < 20:
                continue

            metadata = segment_results[0]

            time_s = (
                np.asarray(
                    [r["time_ms"] for r in segment_results],
                    dtype=np.float64,
                )
                / 1000.0
            )
            true_angles = np.stack(
                [r["true_angle"] for r in segment_results]
            )
            pred_angles = np.stack(
                [r["pred_angle"] for r in segment_results]
            )
            true_future = np.stack(
                [r["true_future"] for r in segment_results]
            )
            pred_future = np.stack(
                [r["pred_future"] for r in segment_results]
            )
            contacts = np.stack(
                [r["contact"] for r in segment_results]
            )

            keep = np.concatenate(
                [[True], np.diff(time_s) > 0]
            )
            time_s = time_s[keep]
            true_angles = true_angles[keep]
            pred_angles = pred_angles[keep]
            true_future = true_future[keep]
            pred_future = pred_future[keep]
            contacts = contacts[keep]

            if len(time_s) < 20:
                continue

            cycles = detect_gait_cycles(
                contacts,
                time_s,
                foot_index=foot_index,
                min_duration=args.min_cycle_duration,
                max_duration=args.max_cycle_duration,
            )
            if not cycles:
                continue

            for cycle_number, (start, end) in enumerate(
                cycles, start=1
            ):
                cycle_start_s = float(time_s[start])
                cycle_end_s = float(time_s[end])

                current_true_cycle = interp_values_at_phase(
                    true_angles,
                    time_s,
                    cycle_start_s,
                    cycle_end_s,
                )
                current_pred_cycle = interp_values_at_phase(
                    pred_angles,
                    time_s,
                    cycle_start_s,
                    cycle_end_s,
                )

                if (
                    current_true_cycle is not None
                    and current_pred_cycle is not None
                ):
                    rows_by_horizon[0].extend(
                        build_sagittal_cycle_rows(
                            subject=args.subject,
                            encoder_name=encoder_name,
                            use_video=False,
                            record_id=record_id,
                            segment_id=segment_id,
                            task_name=metadata["task_name"],
                            mode_id=metadata["mode_id"],
                            mode_name=metadata["mode_name"],
                            mode_class=metadata["mode_class"],
                            orientation_id=metadata["orientation_id"],
                            orientation_name=metadata["orientation_name"],
                            orientation_class=metadata["orientation_class"],
                            step_index=cycle_number,
                            true_cycle=current_true_cycle,
                            pred_cycle=current_pred_cycle,
                            sagittal_mapping=sagittal_mapping,
                            horizon_ms=0,
                            alignment="current",
                        )
                    )

                for h_index, horizon_ms in enumerate(horizons_ms):
                    target_time_s = (
                        time_s + float(horizon_ms) / 1000.0
                    )

                    future_true_cycle = interp_values_at_phase(
                        true_future[:, h_index, :, :],
                        target_time_s,
                        cycle_start_s,
                        cycle_end_s,
                    )
                    future_pred_cycle = interp_values_at_phase(
                        pred_future[:, h_index, :, :],
                        target_time_s,
                        cycle_start_s,
                        cycle_end_s,
                    )

                    if (
                        future_true_cycle is None
                        or future_pred_cycle is None
                    ):
                        continue

                    rows_by_horizon[horizon_ms].extend(
                        build_sagittal_cycle_rows(
                            subject=args.subject,
                            encoder_name=encoder_name,
                            use_video=False,
                            record_id=record_id,
                            segment_id=segment_id,
                            task_name=metadata["task_name"],
                            mode_id=metadata["mode_id"],
                            mode_name=metadata["mode_name"],
                            mode_class=metadata["mode_class"],
                            orientation_id=metadata["orientation_id"],
                            orientation_name=metadata["orientation_name"],
                            orientation_class=metadata["orientation_class"],
                            step_index=cycle_number,
                            true_cycle=future_true_cycle,
                            pred_cycle=future_pred_cycle,
                            sagittal_mapping=sagittal_mapping,
                            horizon_ms=horizon_ms,
                            alignment="target_time",
                        )
                    )

    if not rows_by_horizon[0]:
        raise RuntimeError(
            "No valid current gait cycles detected. Check contact labels, "
            "evaluation stride, selected foot, and duration bounds."
        )

    # --------------------------------------------------------------
    # Current outputs
    # --------------------------------------------------------------
    current_df = pd.DataFrame(rows_by_horizon[0])

    # Important: keep this exact filename for the template baseline script.
    current_df.to_csv(
        output_root / "all_gait_cycles_angles.csv",
        index=False,
    )

    current_cycle_metrics = build_cycle_metrics(current_df)
    current_cycle_metrics.to_csv(
        output_root / "sagittal_metrics_per_cycle.csv",
        index=False,
    )

    current_by_mode = aggregate_cycle_metrics(
        current_cycle_metrics,
        [
            "subject",
            "temporal_encoder",
            "use_video",
            "horizon_ms",
            "alignment",
            "mode_id",
            "mode_name",
            "joint",
            "joint_family",
            "axis",
        ],
    )
    current_by_mode.to_csv(
        output_root / "sagittal_metrics_by_mode.csv",
        index=False,
    )

    current_overall = aggregate_cycle_metrics(
        current_cycle_metrics,
        [
            "subject",
            "temporal_encoder",
            "use_video",
            "horizon_ms",
            "alignment",
            "joint",
            "joint_family",
            "axis",
        ],
    )
    current_overall.to_csv(
        output_root / "sagittal_metrics_overall.csv",
        index=False,
    )

    # --------------------------------------------------------------
    # Future outputs
    # --------------------------------------------------------------
    future_summary_frames = []

    for horizon_ms in horizons_ms:
        rows = rows_by_horizon[horizon_ms]
        if not rows:
            print(
                f"WARNING: no valid future gait cycles at {horizon_ms} ms."
            )
            continue

        hdir = output_root / f"future_{horizon_ms}ms"
        hdir.mkdir(parents=True, exist_ok=True)

        future_df = pd.DataFrame(rows)
        future_df.to_csv(
            hdir / "all_gait_cycles_angles.csv",
            index=False,
        )

        future_cycle_metrics = build_cycle_metrics(future_df)
        future_cycle_metrics.to_csv(
            hdir / "sagittal_metrics_per_cycle.csv",
            index=False,
        )

        future_by_mode = aggregate_cycle_metrics(
            future_cycle_metrics,
            [
                "subject",
                "temporal_encoder",
                "use_video",
                "horizon_ms",
                "alignment",
                "mode_id",
                "mode_name",
                "joint",
                "joint_family",
                "axis",
            ],
        )
        future_by_mode.to_csv(
            hdir / "sagittal_metrics_by_mode.csv",
            index=False,
        )

        future_overall = aggregate_cycle_metrics(
            future_cycle_metrics,
            [
                "subject",
                "temporal_encoder",
                "use_video",
                "horizon_ms",
                "alignment",
                "joint",
                "joint_family",
                "axis",
            ],
        )
        future_overall.to_csv(
            hdir / "sagittal_metrics_overall.csv",
            index=False,
        )
        future_summary_frames.append(future_overall)

    if future_summary_frames:
        future_summary = pd.concat(
            future_summary_frames,
            ignore_index=True,
        )
        # Completion marker used by the LOSO --skip-existing wrapper.
        future_summary.to_csv(
            output_root / "future_horizon_sagittal_summary.csv",
            index=False,
        )

    print()
    print("Evaluation completed.")
    print("Output root:", output_root)
    print(
        "Current cycles:",
        current_cycle_metrics[
            ["record", "segment", "step"]
        ].drop_duplicates().shape[0],
    )
    print(
        "Current overall:",
        output_root / "sagittal_metrics_overall.csv",
    )
    print(
        "Template input:",
        output_root / "all_gait_cycles_angles.csv",
    )
    print(
        "Future summary:",
        output_root / "future_horizon_sagittal_summary.csv",
    )


if __name__ == "__main__":
    main()
