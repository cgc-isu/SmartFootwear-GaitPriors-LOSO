#!/usr/bin/env python3
"""Audit D2-TP checkpoints and export phase predictions for LOSO held-out subjects.

Run from the repository root containing the `ssvmocap` package.
The audit works without the NEWMMGD data; export requires the data and model code.
Only load trusted local PyTorch checkpoints (torch.load may unpickle objects).
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def load_checkpoint(path):
    # This project's checkpoint stores model/optimizer states, configuration and metrics.
    # WARNING: only use checkpoints you trust.
    return torch.load(path, map_location="cpu", weights_only=False)


def checkpoint_paths(args):
    paths = [Path(x) for x in args.checkpoint]
    if args.checkpoint_root:
        paths += sorted(Path(args.checkpoint_root).rglob(args.pattern))
    if args.checkpoint_glob:
        paths += [Path(x) for x in sorted(glob.glob(args.checkpoint_glob, recursive=True))]
    paths = list(dict.fromkeys(p.resolve() for p in paths))
    if not paths:
        raise ValueError("Provide --checkpoint, --checkpoint-root, or --checkpoint-glob.")
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(p)
    return paths


def model_cfg(config):
    out = dict(config.get("model", {}))
    if "model" in out and isinstance(out["model"], dict):
        inner = dict(out.pop("model"))
        inner.update(out)
        out = inner
    if "hidden_dim" in out:
        out["hidden"] = out.pop("hidden_dim")
    for key in ("predict_full_future", "gated_fusion",
                "bilateral_foot_encoding", "residual_graph"):
        out.pop(key, None)
    return out


def audit_one(path, ckpt):
    sd = ckpt.get("model_state_dict", {})
    config = ckpt.get("config", {})
    dc = config.get("data", {})
    mc = model_cfg(config)
    loss_cfg = config.get("loss", {})
    pw = sd.get("phase_head.weight")
    pb = sd.get("phase_head.bias")
    pwshape = list(pw.shape) if torch.is_tensor(pw) else None
    pbshape = list(pb.shape) if torch.is_tensor(pb) else None
    has_keys = pwshape is not None and pbshape is not None
    enabled = mc.get("enable_phase_head", None)
    phase_weight = loss_cfg.get("phase", None)
    test_subjects = dc.get("test_subjects", [])
    if isinstance(test_subjects, (int, str)):
        test_subjects = [test_subjects]
    issues = []
    if not config:
        issues.append("MISSING_CHECKPOINT_CONFIG")
    if not has_keys:
        issues.append("MISSING_PHASE_HEAD_WEIGHTS")
    if has_keys and (pwshape != [4, int(mc.get("hidden", 128))] or pbshape != [4]):
        issues.append("PHASE_HEAD_SHAPE_MISMATCH")
    if enabled is not True:
        issues.append("PHASE_HEAD_NOT_ENABLED_IN_CONFIG")
    if phase_weight is None or float(phase_weight) <= 0:
        issues.append("PHASE_LOSS_NOT_POSITIVE_IN_CONFIG")
    if not test_subjects:
        issues.append("MISSING_TEST_SUBJECTS")
    if dc.get("use_video", False):
        issues.append("VIDEO_ENABLED")
    if not bool(dc.get("use_insole_imu", True)):
        issues.append("INSOLE_IMU_DISABLED")
    return {
        "checkpoint": str(path), "epoch": ckpt.get("epoch"),
        "test_subjects": ",".join(str(x) for x in test_subjects),
        "train_subjects": ",".join(str(x) for x in dc.get("train_subjects", [])),
        "val_subjects": ",".join(str(x) for x in dc.get("val_subjects", [])),
        "enable_phase_head": enabled, "loss_phase_weight": phase_weight,
        "phase_head_weight_shape": str(pwshape),
        "phase_head_bias_shape": str(pbshape),
        "use_endpoint_attention": mc.get("use_endpoint_attention"),
        "temporal_causal": mc.get("temporal_causal"),
        "use_video": dc.get("use_video"),
        "use_insole_imu": dc.get("use_insole_imu"),
        "sampling_hz": dc.get("sampling_hz"),
        "short_window_s": dc.get("short_window_s"),
        "horizons_ms": str(dc.get("horizons_ms")),
        "best_val_angle": ckpt.get("best_val_angle"),
        "audit_pass": len(issues) == 0,
        "issues": ";".join(issues)
    }


def write_rows(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def to_device(batch, device):
    return {key: val.to(device) if torch.is_tensor(val) else val
            for key, val in batch.items()}


def phase_percent(array):
    # Input last dimension = (sine, cosine)
    s, c = array[..., 0], array[..., 1]
    return np.mod(np.degrees(np.arctan2(s, c)) / 3.6, 100.0)


def configure_project_imports(project_root):
    """Ensure `ssvmocap` is importable before processing any checkpoints."""
    candidates = []
    if project_root is not None:
        candidates.append(Path(project_root).expanduser().resolve())
    else:
        here = Path(__file__).resolve().parent
        candidates.extend([Path.cwd().resolve(), here, *here.parents])

    found = next((p for p in candidates if (p / "ssvmocap").is_dir()), None)
    if found is None:
        looked = ", ".join(str(p) for p in candidates)
        raise RuntimeError(
            "Cannot locate the 'ssvmocap' package directory. "
            "Pass --project-root /path/to/project, where that directory "
            "DIRECTLY contains ssvmocap/. Searched: " + looked
        )
    if str(found) not in sys.path:
        sys.path.insert(0, str(found))
    try:
        import ssvmocap.data.dataset  # noqa: F401
        import ssvmocap.data.tpa_targets  # noqa: F401
        import ssvmocap.models.model_d2_tpa  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            f"Located ssvmocap at {found / 'ssvmocap'}, but its project "
            f"modules could not be imported: {exc!r}. Check that the "
            "package source and Python dependencies are present."
        ) from exc
    print(f"Project package imports OK: {found / 'ssvmocap'}", flush=True)


def export_one(path, ckpt, args, device):
    from torch.utils.data import DataLoader
    from ssvmocap.data.dataset import NEWMMGDWindowDataset
    from ssvmocap.data.schema import JOINT_ANGLE_COLUMNS
    from ssvmocap.data.tpa_targets import TPAAugmentedDataset
    from ssvmocap.models.model_d2_tpa import SparseSensorVirtualMoCapTPA

    cfg = ckpt["config"]
    dc = dict(cfg["data"])
    mc = model_cfg(cfg)
    subjects = list(dc["test_subjects"])
    # A true LOSO audit should have exactly one held-out subject per checkpoint.
    if len(subjects) != 1 and not args.allow_multi_test_subjects:
        raise ValueError(f"{path}: expected one test subject (LOSO), got {subjects}. "
                         "Use --allow-multi-test-subjects only for development-split checks.")
    if set(map(int, subjects)) & (set(map(int, dc.get("train_subjects", []))) |
                                 set(map(int, dc.get("val_subjects", [])))):
        raise ValueError(f"{path}: test participant overlaps train/validation.")
    if args.data_root:
        dc["root"] = str(args.data_root)
    if bool(dc.get("use_video", False)):
        raise ValueError(f"{path}: export is footwear-only; checkpoint config enables video.")
    stride = args.evaluation_stride_frames
    if stride is None:
        stride = int(dc.get("evaluation_stride_frames", 2))
    if stride <= 0:
        raise ValueError("--evaluation-stride-frames must be positive.")
    base = NEWMMGDWindowDataset(
        root=dc["root"], courses=dc["courses"], subject_ids=subjects,
        sampling_hz=int(dc["sampling_hz"]),
        short_window_s=float(dc["short_window_s"]),
        long_window_s=float(dc["long_window_s"]),
        stride_frames=stride, horizons_ms=dc["horizons_ms"],
        use_video=False,
        video_size=dc.get("video_size", (224, 224)),
        roi_size=dc.get("roi_size", 224),
        gaze_y_origin=dc.get("gaze_y_origin", "top"),
        use_insole_imu=bool(dc.get("use_insole_imu", True)),
        return_metadata=True
    )
    ds = TPAAugmentedDataset(base, JOINT_ANGLE_COLUMNS)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda")

    mc["use_video"] = False
    mc["num_walk_modes"] = base.num_walk_modes
    mc["num_walk_orientations"] = base.num_walk_orientations
    mc["pretrained_visual"] = False
    mc["freeze_visual"] = True
    model = SparseSensorVirtualMoCapTPA(
        sensor_dim=len(base.sensor_cols),
        left_sensor_dim=len(base.left_sensor_cols),
        right_sensor_dim=len(base.right_sensor_cols),
        horizons=len(dc["horizons_ms"]),
        **mc,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    fold_rows = []
    mode_names = list(base.valid_walk_modes)
    with torch.inference_mode():
        for batch in loader:
            out = model(to_device(batch, device))
            if "phase_sincos" not in out:
                raise RuntimeError(f"{path}: model did not produce phase_sincos.")
            pred_vector = out["phase_sincos"].detach().cpu().numpy()
            target_vector = batch["gait_phase_sincos"].numpy()
            valid = batch["gait_phase_valid"].numpy()
            pp = phase_percent(pred_vector)
            rp = phase_percent(target_vector)
            probs = torch.softmax(out["mode_logits"], dim=-1).cpu().numpy()
            angles = out["current_angles"].cpu().numpy()
            for i in range(len(pp)):
                common = {
                    "checkpoint": str(path),
                    "epoch": ckpt.get("epoch"),
                    "participant_id": int(batch["_participant_id"][i]),
                    "record_index": int(batch["_record_index"][i]),
                    "anchor_index": int(batch["_anchor_index"][i]),
                    "time_ms": float(batch["_anchor_time_ms"][i]),
                    "task": str(batch["_task_text"][i]),
                    "walk_mode_ref": str(batch["_walk_mode_name"][i]),
                    "walk_mode_pred": mode_names[int(probs[i].argmax())],
                    "walk_orientation_ref": str(batch["_walk_orientation_name"][i]),
                }
                for m, name in enumerate(mode_names):
                    common[f"mode_prob_{name}"] = float(probs[i, m])
                for foot in (0, 1):
                    is_valid = bool(valid[i, foot] > .5)
                    err = float(abs(pp[i, foot] - rp[i, foot]))
                    err = min(err, 100.0 - err)
                    row = dict(common)
                    row.update({
                        "foot": ("left", "right")[foot],
                        "phase_pred_pct": float(pp[i, foot]),
                        "phase_ref_pct": float(rp[i, foot]) if is_valid else math.nan,
                        "phase_valid": int(is_valid),
                        "phase_abs_circular_error_pct": err if is_valid else math.nan,
                        "phase_pred_sin": float(pred_vector[i, foot, 0]),
                        "phase_pred_cos": float(pred_vector[i, foot, 1]),
                        "current_angles_pred_sagittal_Z_deg": json.dumps(
                            [float(x) for x in angles[i, :, 2]]),
                    })
                    fold_rows.append(row)
    if not fold_rows:
        raise RuntimeError(f"{path}: no predictions generated.")
    # Avoid silent overwrites for multiple checkpoints for the same participant.
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:10]
    output_name = args.output_dir / f"phase_predictions_{path.parent.name}_{path.stem}_{digest}.csv"
    write_rows(output_name, fold_rows, list(fold_rows[0].keys()))
    print(f"Exported {len(fold_rows)} foot-level rows: {output_name}")
    return fold_rows


def summarize(rows):
    grouped = defaultdict(list)
    for r in rows:
        grouped[(r["checkpoint"], r["participant_id"], r["foot"])].append(r)
    result = []
    for (ckpt, subj, foot), group in grouped.items():
        e = np.array([r["phase_abs_circular_error_pct"] for r in group
                      if r["phase_valid"] and np.isfinite(r["phase_abs_circular_error_pct"])])
        result.append({
            "checkpoint": ckpt, "participant_id": subj, "foot": foot,
            "n_anchor_samples": len(group), "n_valid_reference": len(e),
            "reference_coverage_pct": round(len(e) / len(group) * 100, 6),
            "circular_phase_mae_pp": float(e.mean()) if len(e) else math.nan,
            "circular_phase_rmse_pp": float(np.sqrt(np.mean(e**2))) if len(e) else math.nan,
            "circular_phase_p95_pp": float(np.percentile(e, 95)) if len(e) else math.nan,
        })
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", action="append", default=[], help="Repeat for individual checkpoints.")
    ap.add_argument("--checkpoint-root", type=Path, help="Recursively locate checkpoints.")
    ap.add_argument("--checkpoint-glob", help="Alternative recursive glob pattern.")
    ap.add_argument("--pattern", default="best_angle.pt")
    ap.add_argument("--output-dir", type=Path, default=Path("runs/phase_audit_export"))
    ap.add_argument("--mode", choices=["audit", "export", "both"], default="both")
    ap.add_argument("--data-root", type=Path, help="Override data.root from checkpoint config.")
    ap.add_argument("--project-root", type=Path, help="Directory directly containing ssvmocap/ (Colab/Drive compatible).")
    ap.add_argument("--evaluation-stride-frames", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--allow-multi-test-subjects", action="store_true")
    args = ap.parse_args()

    # Avoid repeating the same import failure across all 20 checkpoint folds.
    if args.mode in ("both", "export"):
        configure_project_imports(args.project_root)
    paths = checkpoint_paths(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit = []
    all_preds = []
    errors = []
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    for path in paths:
        print(f"Checking: {path}", flush=True)
        try:
            checkpoint = load_checkpoint(path)
            status = audit_one(path, checkpoint)
            audit.append(status)
            if args.mode in ("export", "both"):
                if not status["audit_pass"]:
                    raise RuntimeError("Checkpoint did not pass audit: " + status["issues"])
                all_preds.extend(export_one(path, checkpoint, args, device))
        except Exception as ex:
            errors.append({"checkpoint": str(path), "error": f"{type(ex).__name__}: {ex}"})
            print(f"ERROR: {path}: {ex}", flush=True)

    if audit:
        write_rows(args.output_dir / "checkpoint_audit.csv", audit, list(audit[0].keys()))
    if all_preds:
        # A single combined CSV supports participant-level LOSO comparisons.
        write_rows(args.output_dir / "all_phase_predictions.csv",
                   all_preds, list(all_preds[0].keys()))
        summaries = summarize(all_preds)
        write_rows(args.output_dir / "phase_metrics_by_subject_foot.csv",
                   summaries, list(summaries[0].keys()))
    if errors:
        write_rows(args.output_dir / "errors.csv", errors, ["checkpoint", "error"])
    report = {
        "n_checkpoints_requested": len(paths),
        "n_checkpoints_audited": len(audit),
        "n_audit_pass": sum(int(x["audit_pass"]) for x in audit),
        "n_prediction_rows": len(all_preds),
        "errors": errors,
        "warnings": [
            "Reference phase is built retrospectively from consecutive foot-specific heel strikes.",
            "No inferences about real-time sensor causality should be made without preprocessing audit.",
            "Only sampled anchors are exported (stride controlled by --evaluation-stride-frames).",
            "Reference coverage is not estimator abstention; model produces a phase vector for every exported anchor.",
            "Angle outputs are included only to assist future template comparisons and must not be used as phase estimator inputs.",
        ]
    }
    (args.output_dir / "run_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k!="warnings"}, indent=2))
    if errors or any(not x["audit_pass"] for x in audit):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
