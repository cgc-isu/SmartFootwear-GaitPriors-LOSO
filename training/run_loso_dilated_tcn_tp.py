#!/usr/bin/env python3
"""
run_loso_dilated_tcn_tp.py

20-fold LOSO orchestrator for the final Dilated TCN-TP evaluation.

Design
------
For each held-out test subject:
  1) one subject is test;
  2) n_val subjects are selected deterministically from the remaining subjects;
  3) all remaining subjects are training subjects;
  4) every fold uses the same fixed seed and the same split rule;
  5) an existing Dilated-TCN-TP YAML is copied and only fold-specific
     fields are changed;
  6) the existing training script is called with the fold-specific YAML;
  7) optionally, the current-kinematics gait-cycle evaluator is called on
     best_angle.pt.

Recommended 20-subject list used in the study:
  1,2,3,4,5,7,8,10,12,13,14,15,16,17,18,19,22,23,24,25

Example
-------
python scripts/run_loso_dilated_tcn_tp.py \
  --subjects 1,2,3,4,5,7,8,10,12,13,14,15,16,17,18,19,22,23,24,25 \
  --dilatedTCNtp-config configs//default_dilatedTCN_TP.yaml \
  --train-script scripts/train_dilated_tcn_tpa.py \
  --evaluator-script scripts/evaluate_loso_sagittal_current_future_dilated_tcn_tp_slim.py \
  --output-root runs/LOSO_final/DilatedTCN_TP \
  --seed 42 \
  --n-val 2 \
  --run-evaluator \
  --skip-existing

Validation rule
---------------
For the test subject at position i in the ordered subject list, the next n_val
subjects cyclically are used as validation. This split is deterministic and is
independent of test performance.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import yaml


DEFAULT_SUBJECTS = "1,2,3,4,5,7,8,10,12,13,14,15,16,17,18,19,22,23,24,25"
MODEL_NAME = "DilatedTCN_TP"
TEMPORAL_ENCODER = "dilated_tcn"


def parse_subjects(text: str) -> list[int]:
    text = text.strip()
    if "-" in text and "," not in text:
        a, b = text.split("-", 1)
        a, b = int(a), int(b)
        step = 1 if b >= a else -1
        values = list(range(a, b + step, step))
    else:
        values = [int(x.strip()) for x in text.split(",") if x.strip()]

    if len(values) != len(set(values)):
        raise ValueError("Duplicate subject IDs are not allowed.")
    return values


def make_fold(subjects: list[int], test_subject: int, n_val: int):
    if test_subject not in subjects:
        raise ValueError(f"Unknown test subject: {test_subject}")
    if n_val < 1:
        raise ValueError("n_val must be >= 1")
    if len(subjects) < n_val + 2:
        raise ValueError("Need at least n_val + 2 total subjects.")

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
    return train_subjects, val_subjects, [test_subject]


def load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must contain a YAML mapping: {path}")
    return cfg


def save_yaml(data: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def run_command(cmd: list[str], log_path: Path, dry_run: bool = False):
    print("\n$", " ".join(str(x) for x in cmd), flush=True)
    if dry_run:
        return

    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            log.write(line)
        rc = proc.wait()

    if rc != 0:
        raise RuntimeError(
            f"Command failed with exit code {rc}. See {log_path}"
        )


def adapt_config(
    base: dict,
    train_subjects: list[int],
    val_subjects: list[int],
    test_subjects: list[int],
    seed: int,
    output_dir: Path,
):
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(seed)

    if "data" not in cfg:
        raise KeyError("Config is missing top-level 'data'.")
    if "train" not in cfg:
        raise KeyError("Config is missing top-level 'train'.")

    cfg["data"]["train_subjects"] = train_subjects
    cfg["data"]["val_subjects"] = val_subjects
    cfg["data"]["test_subjects"] = test_subjects
    cfg["data"]["use_video"] = False

    cfg["train"]["output_dir"] = str(output_dir)

    model_cfg = cfg.setdefault("model", {})
    model_cfg["temporal_encoder"] = TEMPORAL_ENCODER
    model_cfg.setdefault("temporal_kernel_size", 3)
    model_cfg.setdefault("temporal_dilations", [1, 2, 4, 8])
    model_cfg.setdefault("temporal_causal", True)

    return cfg


def evaluation_is_complete(eval_output_root: Path, markers: list[str]) -> Path | None:
    """Return the first existing completion marker, otherwise None."""
    for marker in markers:
        p = eval_output_root / marker
        if p.exists():
            return p
    return None


def main():
    p = argparse.ArgumentParser(
        description="20-fold LOSO runner for the final Dilated TCN-TP model."
    )
    p.add_argument(
        "--subjects",
        default=DEFAULT_SUBJECTS,
        help=(
            "Ordered LOSO subject IDs. Default is the 20-subject study cohort: "
            + DEFAULT_SUBJECTS
        ),
    )
    p.add_argument("--dilatedTCNtp-config", type=Path, required=True)
    p.add_argument("--train-script", type=Path, required=True)
    p.add_argument("--evaluator-script", type=Path, default=None)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-val", type=int, default=2)
    p.add_argument("--python", default=sys.executable)
    p.add_argument("--run-evaluator", action="store_true")
    p.add_argument("--evaluation-stride-frames", type=int, default=2)
    p.add_argument("--batch-size-eval", type=int, default=2)
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--resume",
        default=None,
        help=(
            "Optional value passed to train.py as '--resume VALUE' (for example "
            "'auto'). Omit if the training script/config does not support resume."
        ),
    )
    p.add_argument(
        "--eval-completion-marker",
        action="append",
        default=None,
        help=(
            "Filename used to detect a completed current-kinematics evaluation. "
            "May be supplied multiple times. Defaults to common sagittal summary names."
        ),
    )
    args = p.parse_args()

    subjects = parse_subjects(args.subjects)
    if len(subjects) != 20:
        print(
            f"[WARN] Subject list contains {len(subjects)} subjects, not 20. "
            "The script will run the supplied cohort, but this is not a 20-fold LOSO."
        )

    if args.run_evaluator and args.evaluator_script is None:
        raise ValueError("--run-evaluator requires --evaluator-script")
    if not args.train_script.exists():
        raise FileNotFoundError(
            f"Training script not found: {args.train_script.resolve()}"
        )
    if args.run_evaluator and not args.evaluator_script.exists():
        raise FileNotFoundError(
            "Evaluator script not found before LOSO execution: "
            f"{args.evaluator_script.resolve()}\n"
            "Use the DilatedTCN-TP-compatible evaluator, e.g. "
            "scripts/evaluate_loso_sagittal_current_future_dilated_tcn_tp_slim.py"
        )

    base_config = load_yaml(args.dilatedTCNtp_config)
    
    completion_markers = args.eval_completion_marker or [
        "sagittal_metrics_overall.csv",
        "sagittal_waveform_metrics_overall.csv",
        "sagittal_current_summary.csv",
        "sagittal_summary.csv",
    ]

    split_manifest = []

    for test_subject in subjects:
        train_subjects, val_subjects, test_subjects = make_fold(
            subjects, test_subject, args.n_val
        )

        fold_name = f"test_{test_subject:02d}"
        model_root = args.output_root / fold_name
        model_root.mkdir(parents=True, exist_ok=True)
        best_path = model_root / "best_angle.pt"

        print("\n" + "=" * 80)
        print(
            f"LOSO fold {fold_name}: "
            f"train={train_subjects}, val={val_subjects}, test={test_subjects}"
        )

        fold_record = {
            "fold": fold_name,
            "model": MODEL_NAME,
            "temporal_encoder": TEMPORAL_ENCODER,
            "test_subject": test_subject,
            "train_subjects": train_subjects,
            "val_subjects": val_subjects,
            "n_train_subjects": len(train_subjects),
            "n_val_subjects": len(val_subjects),
            "seed": args.seed,
            "checkpoint": str(best_path),
        }
        split_manifest.append(fold_record)

        cfg = adapt_config(
            base_config,
            train_subjects,
            val_subjects,
            test_subjects,
            args.seed,
            model_root,
        )
        fold_cfg = model_root / "config_loso.yaml"
        save_yaml(cfg, fold_cfg)

        if args.skip_existing and best_path.exists():
            print(f"[SKIP TRAIN] Existing checkpoint: {best_path}")
        else:
            train_cmd = [
                args.python,
                str(args.train_script),
                "--config",
                str(fold_cfg),
            ]
            if args.resume is not None:
                train_cmd.extend(["--resume", str(args.resume)])

            run_command(
                train_cmd,
                model_root / "train.log",
                dry_run=args.dry_run,
            )

        if args.run_evaluator:
            if not args.dry_run and not best_path.exists():
                raise FileNotFoundError(
                    f"Expected best-angle checkpoint was not found: {best_path}"
                )

            eval_dir = model_root / "gait_cycle_eval"
            eval_output_root = (
                eval_dir
                / f"encoder_{TEMPORAL_ENCODER}"
                / "video_false"
                / f"subject_{test_subject:02d}"
            )

            done_path = evaluation_is_complete(
                eval_output_root, completion_markers
            )
            if args.skip_existing and done_path is not None:
                print(f"[SKIP EVAL] Existing complete evaluation: {done_path}")
                continue

            eval_cmd = [
                args.python,
                str(args.evaluator_script),
                "--config",
                str(fold_cfg),
                "--checkpoint",
                str(best_path),
                "--subject",
                str(test_subject),
                "--temporal-encoder",
                TEMPORAL_ENCODER,
                "--no-video",
                "--evaluation-stride-frames",
                str(args.evaluation_stride_frames),
                "--batch-size",
                str(args.batch_size_eval),
                "--hip-sagittal-axis",
                "Z",
                "--knee-sagittal-axis",
                "Z",
                "--ankle-sagittal-axis",
                "Z",
                "--output-dir",
                str(eval_dir),
            ]
            run_command(
                eval_cmd,
                model_root / "evaluate.log",
                dry_run=args.dry_run,
            )

    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_root / "loso_split_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(split_manifest, f, ensure_ascii=False, indent=2)

    print("\n20-fold Dilated TCN-TP LOSO orchestration complete.")
    print("Split manifest:", manifest_path)


if __name__ == "__main__":
    main()
