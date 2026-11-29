from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from ssvmocap.data.dataset import NEWMMGDWindowDataset
from ssvmocap.models.model import SparseSensorVirtualMoCap
from ssvmocap.training.engine import run_epoch
from ssvmocap.training.losses import compute_losses
from ssvmocap.utils.config import load_config
from ssvmocap.utils.seed import set_seed


def resolve_device(device_config: str) -> torch.device:
    if device_config == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_config)


def compute_anchor_class_weights(
    dataset,
    label_column: str,
    label_to_class: dict[str, int],
    num_classes: int,
    exponent: float = 0.5,
    max_weight: float = 5.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute inverse-frequency weights from training-window anchors."""
    if exponent < 0:
        raise ValueError(
            "class_weight_exponent must be non-negative."
        )
    if max_weight <= 0:
        raise ValueError(
            "class_weight_max must be positive."
        )

    counts = torch.zeros(
        num_classes,
        dtype=torch.long,
    )

    for record_index, anchor_index in dataset.samples:
        frame = dataset.records[record_index]
        label = str(
            frame.iloc[anchor_index][label_column]
        ).strip().lower()

        if label not in label_to_class:
            raise ValueError(
                f"Unknown {label_column}={label!r} at "
                f"record={record_index}, anchor={anchor_index}."
            )

        counts[int(label_to_class[label])] += 1

    if torch.any(counts == 0):
        missing = [
            index
            for index, count in enumerate(
                counts.tolist()
            )
            if count == 0
        ]
        raise ValueError(
            f"{label_column} has zero samples for "
            f"classes {missing}."
        )

    frequencies = counts.to(torch.float32)
    class_weights = (
        frequencies.sum() / frequencies
    ).pow(exponent)

    class_weights = (
        class_weights / class_weights.mean()
    )
    class_weights = class_weights.clamp(
        max=max_weight
    )
    class_weights = (
        class_weights / class_weights.mean()
    )

    return class_weights, counts


def class_balance_report(
    class_names: list[str],
    counts: torch.Tensor,
    class_weights: torch.Tensor,
) -> dict:
    return {
        class_name: {
            "count": int(counts[index]),
            "weight": round(
                float(class_weights[index]),
                6,
            ),
        }
        for index, class_name in enumerate(class_names)
    }


def dataset_mode_summary(name: str, dataset: NEWMMGDWindowDataset) -> None:
    semantic_modes = sorted(
        {
            str(value)
            for frame in dataset.records
            for value in frame["walk_mode"].dropna().unique()
        }
    )
    raw_pairs = sorted(
        {
            (str(frame["task"].iloc[0]), int(value))
            for frame in dataset.records
            for value in frame["walk_mode_id"].dropna().unique()
        }
    )
    semantic_orientations = sorted(
        {
            str(value)
            for frame in dataset.records
            if "walk_orientation" in frame.columns
            for value in frame["walk_orientation"].dropna().unique()
        }
    )

    ignored_orientation_rows = getattr(
        dataset,
        "ignored_walk_orientation_rows",
        0,
    )

    print(
        f"{name}: samples={len(dataset)}, "
        f"semantic walk_modes={semantic_modes}, "
        f"walk_orientations={semantic_orientations}, "
        f"course/raw-id pairs={raw_pairs}, "
        f"ignored invalid mode rows={dataset.ignored_walk_mode_rows}, "
        f"ignored invalid orientation rows={ignored_orientation_rows}"
    )


def compact_metrics(metrics: dict) -> dict:
    """Keep scalar metrics only for compact epoch logging."""
    excluded = {
        "mode_per_class_recall",
        "mode_per_class_precision",
        "mode_per_class_f1",
        "mode_confusion_matrix",
        "mode_support",
        "orientation_per_class_recall",
        "orientation_per_class_precision",
        "orientation_per_class_f1",
        "orientation_confusion_matrix",
        "orientation_support",
    }
    return {
        key: value
        for key, value in metrics.items()
        if key not in excluded
    }


def named_mode_metrics(metrics: dict, mode_names: list[str]) -> dict:
    """Convert per-class metric arrays into a readable name-keyed report."""
    required = (
        "mode_per_class_recall",
        "mode_per_class_precision",
        "mode_per_class_f1",
        "mode_support",
    )
    if not all(key in metrics for key in required):
        return {}

    return {
        mode_name: {
            "recall": float(metrics["mode_per_class_recall"][index]),
            "precision": float(metrics["mode_per_class_precision"][index]),
            "f1": float(metrics["mode_per_class_f1"][index]),
            "support": int(metrics["mode_support"][index]),
        }
        for index, mode_name in enumerate(mode_names)
    }


def named_orientation_metrics(
    metrics: dict,
    orientation_names: list[str],
) -> dict:
    """Convert orientation metric arrays into a readable name-keyed report."""
    required = (
        "orientation_per_class_recall",
        "orientation_per_class_precision",
        "orientation_per_class_f1",
        "orientation_support",
    )
    if not all(key in metrics for key in required):
        return {}

    return {
        orientation_name: {
            "recall": float(
                metrics["orientation_per_class_recall"][index]
            ),
            "precision": float(
                metrics["orientation_per_class_precision"][index]
            ),
            "f1": float(
                metrics["orientation_per_class_f1"][index]
            ),
            "support": int(
                metrics["orientation_support"][index]
            ),
        }
        for index, orientation_name in enumerate(
            orientation_names
        )
    }


def save_confusion_matrix(
    confusion_matrix,
    class_names,
    output_path: Path,
    title: str,
    normalize: bool = False,
) -> None:
    """Save a raw or row-normalized confusion matrix."""
    matrix = np.asarray(confusion_matrix, dtype=np.float64)

    if normalize:
        row_sum = matrix.sum(axis=1, keepdims=True)
        matrix = np.divide(
            matrix,
            row_sum,
            out=np.zeros_like(matrix),
            where=row_sum != 0,
        )

    figure, axis = plt.subplots(figsize=(9, 8))
    image = axis.imshow(matrix)
    figure.colorbar(image, ax=axis)

    positions = np.arange(len(class_names))
    axis.set_xticks(positions)
    axis.set_yticks(positions)
    axis.set_xticklabels(class_names, rotation=45, ha="right")
    axis.set_yticklabels(class_names)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("Ground-truth class")
    axis.set_title(
        f"Normalized {title}"
        if normalize
        else title
    )

    threshold = float(matrix.max() / 2.0) if matrix.size else 0.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            label = f"{value:.2f}" if normalize else f"{int(value)}"
            axis.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                color="white" if value > threshold else "black",
                fontsize=8,
            )

    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--inspect-walk-modes",
        action="store_true",
        help="Print filtered mode IDs and exit before training.",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        metavar="CHECKPOINT",
        help=(
            "Resume training. Use --resume to load <output_dir>/last.pt, "
            "or --resume PATH to load a specified checkpoint."
        ),
    )
    args = parser.parse_args()

    config = load_config(args.config)
    set_seed(config["seed"])
    device = resolve_device(config.get("device", "auto"))
    print(f"Using device: {device}")

    data_config = config["data"]
    train_config = config["train"]

    def build_dataset(subject_ids):
        return NEWMMGDWindowDataset(
            root=data_config["root"],
            courses=data_config["courses"],
            subject_ids=subject_ids,
            sampling_hz=data_config["sampling_hz"],
            short_window_s=data_config["short_window_s"],
            long_window_s=data_config["long_window_s"],
            stride_frames=data_config["stride_frames"],
            horizons_ms=data_config["horizons_ms"],
            use_video=data_config["use_video"],
            video_size=data_config["video_size"],
            roi_size=data_config["roi_size"],
            gaze_y_origin=data_config["gaze_y_origin"],
            use_insole_imu=data_config["use_insole_imu"],
        )

    train_dataset = build_dataset(data_config["train_subjects"])
    val_dataset = build_dataset(data_config["val_subjects"])
    test_dataset = build_dataset(data_config["test_subjects"])

    dataset_mode_summary("Train", train_dataset)
    dataset_mode_summary("Validation", val_dataset)
    dataset_mode_summary("Test", test_dataset)

    expected_modes = train_dataset.valid_walk_modes
    for name, dataset in (
        ("Validation", val_dataset),
        ("Test", test_dataset),
    ):
        if dataset.valid_walk_modes != expected_modes:
            raise ValueError(
                f"{name} semantic walk-mode mapping differs from training."
            )

    mode_names = list(train_dataset.valid_walk_modes)
    print("Walk-mode class order:", mode_names)

    if not hasattr(train_dataset, "valid_walk_orientations"):
        raise AttributeError(
            "Dataset is missing valid_walk_orientations. "
            "Update dataset.py before training the orientation head."
        )

    expected_orientations = train_dataset.valid_walk_orientations
    for name, dataset in (
        ("Validation", val_dataset),
        ("Test", test_dataset),
    ):
        if not hasattr(dataset, "valid_walk_orientations"):
            raise AttributeError(
                f"{name} dataset is missing valid_walk_orientations."
            )
        if dataset.valid_walk_orientations != expected_orientations:
            raise ValueError(
                f"{name} walk-orientation mapping differs from training."
            )

    orientation_names = list(
        train_dataset.valid_walk_orientations
    )
    print(
        "Walk-orientation class order:",
        orientation_names,
    )

    class_weight_exponent = float(
        train_config.get(
            "class_weight_exponent",
            0.5,
        )
    )
    class_weight_max = float(
        train_config.get(
            "class_weight_max",
            5.0,
        )
    )

    mode_class_weights, mode_class_counts = (
        compute_anchor_class_weights(
            dataset=train_dataset,
            label_column="walk_mode",
            label_to_class=(
                train_dataset.walk_mode_to_class
            ),
            num_classes=(
                train_dataset.num_walk_modes
            ),
            exponent=class_weight_exponent,
            max_weight=class_weight_max,
        )
    )

    (
        orientation_class_weights,
        orientation_class_counts,
    ) = compute_anchor_class_weights(
        dataset=train_dataset,
        label_column="walk_orientation",
        label_to_class=(
            train_dataset.orientation_to_class
        ),
        num_classes=(
            train_dataset.num_walk_orientations
        ),
        exponent=class_weight_exponent,
        max_weight=class_weight_max,
    )

    print(
        "Walk-mode class balance:",
        json.dumps(
            class_balance_report(
                mode_names,
                mode_class_counts,
                mode_class_weights,
            ),
            ensure_ascii=False,
        ),
    )
    print(
        "Walk-orientation class balance:",
        json.dumps(
            class_balance_report(
                orientation_names,
                orientation_class_counts,
                orientation_class_weights,
            ),
            ensure_ascii=False,
        ),
    )

    class_balance_info = {
        "exponent": class_weight_exponent,
        "max_weight": class_weight_max,
        "mode_counts":
            mode_class_counts.tolist(),
        "mode_weights":
            mode_class_weights.tolist(),
        "orientation_counts":
            orientation_class_counts.tolist(),
        "orientation_weights":
            orientation_class_weights.tolist(),
    }

    if args.inspect_walk_modes:
        print(
            "Inspection completed; semantic walk_mode labels were validated "
            "and mapped to seven shared classes."
        )
        return

    num_workers = int(train_config.get("num_workers", 0))
    loader_kwargs = {
        "batch_size": int(train_config["batch_size"]),
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    model_config = dict(config.get("model", {}))
    if "model" in model_config and isinstance(model_config["model"], dict):
        nested = dict(model_config.pop("model"))
        nested.update(model_config)
        model_config = nested
    if "hidden_dim" in model_config:
        model_config["hidden"] = model_config.pop("hidden_dim")
    model_config.pop("predict_full_future", None)
    model_config.pop("gated_fusion", None)
    model_config.pop("bilateral_foot_encoding", None)
    model_config.pop("residual_graph", None)

    temporal_encoder = str(
        model_config.get(
            "temporal_encoder",
            "standard_tcn",
        )
    ).strip().lower()
    if temporal_encoder not in {
        "standard_tcn",
        "dilated_tcn",
        "temporal_pyramid",
        "quartznet",
    }:
        raise ValueError(
            "model.temporal_encoder must be one of "
            "'standard_tcn', 'dilated_tcn', 'temporal_pyramid', "
            "or 'quartznet'."
        )
    model_config["temporal_encoder"] = temporal_encoder

    temporal_kernel_size = int(
        model_config.get("temporal_kernel_size", 3)
    )
    if (
        temporal_kernel_size <= 0
        or temporal_kernel_size % 2 == 0
    ):
        raise ValueError(
            "model.temporal_kernel_size must be "
            "a positive odd integer."
        )
    model_config["temporal_kernel_size"] = (
        temporal_kernel_size
    )

    temporal_dilations = tuple(
        int(value)
        for value in model_config.get(
            "temporal_dilations",
            [1, 2, 4, 8, 16],
        )
    )
    if (
        not temporal_dilations
        or any(value <= 0 for value in temporal_dilations)
    ):
        raise ValueError(
            "model.temporal_dilations must contain "
            "positive integers."
        )
    model_config["temporal_dilations"] = (
        temporal_dilations
    )
    model_config["temporal_causal"] = bool(
        model_config.get("temporal_causal", True)
    )

    if temporal_encoder == "dilated_tcn":
        receptive_field = (
            1
            + 2
            * (temporal_kernel_size - 1)
            * sum(temporal_dilations)
        )
        long_window_frames = round(
            float(data_config["long_window_s"])
            * float(data_config["sampling_hz"])
        )
        print(
            "Dilated TCN configuration: "
            f"kernel={temporal_kernel_size}, "
            f"dilations={temporal_dilations}, "
            f"causal={model_config['temporal_causal']}, "
            f"receptive_field={receptive_field} frames, "
            f"long_window={long_window_frames} frames."
        )

    if temporal_encoder == "quartznet":
        quartz_channels = int(
            model_config.get(
                "quartz_channels",
                model_config.get("hidden", 128),
            )
        )
        if quartz_channels <= 0:
            raise ValueError(
                "model.quartz_channels must be positive."
            )
        model_config["quartz_channels"] = quartz_channels

        quartz_kernels = tuple(
            int(value)
            for value in model_config.get(
                "quartz_kernels",
                [5, 7, 9, 11],
            )
        )
        if (
            not quartz_kernels
            or any(
                value <= 0 or value % 2 == 0
                for value in quartz_kernels
            )
        ):
            raise ValueError(
                "model.quartz_kernels must contain "
                "positive odd integers."
            )
        model_config["quartz_kernels"] = quartz_kernels

        quartz_repeats = int(
            model_config.get("quartz_repeats", 2)
        )
        if quartz_repeats <= 0:
            raise ValueError(
                "model.quartz_repeats must be positive."
            )
        model_config["quartz_repeats"] = quartz_repeats

        quartz_receptive_field = (
            1
            + quartz_repeats
            * sum(kernel - 1 for kernel in quartz_kernels)
        )
        long_window_frames = round(
            float(data_config["long_window_s"])
            * float(data_config["sampling_hz"])
        )
        print(
            "QuartzNet configuration: "
            f"channels={quartz_channels}, "
            f"kernels={quartz_kernels}, "
            f"repeats={quartz_repeats}, "
            f"causal={model_config['temporal_causal']}, "
            f"receptive_field={quartz_receptive_field} frames, "
            f"long_window={long_window_frames} frames."
        )

    configured_modes = int(
        model_config.get("num_walk_modes", train_dataset.num_walk_modes)
    )
    if configured_modes != train_dataset.num_walk_modes:
        raise ValueError(
            f"model.num_walk_modes={configured_modes}, but the dataset uses "
            f"{train_dataset.num_walk_modes} semantic modes "
            f"{list(train_dataset.valid_walk_modes)}."
        )
    model_config["num_walk_modes"] = train_dataset.num_walk_modes

    configured_orientations = int(
        model_config.get(
            "num_walk_orientations",
            train_dataset.num_walk_orientations,
        )
    )
    if (
        configured_orientations
        != train_dataset.num_walk_orientations
    ):
        raise ValueError(
            "model.num_walk_orientations="
            f"{configured_orientations}, but the dataset uses "
            f"{train_dataset.num_walk_orientations} orientations "
            f"{list(train_dataset.valid_walk_orientations)}."
        )

    model_config["num_walk_orientations"] = (
        train_dataset.num_walk_orientations
    )
    model_config["use_video"] = bool(
        data_config.get("use_video", False)
    )

    if not model_config["use_video"]:
        model_config["pretrained_visual"] = False
        model_config["freeze_visual"] = True

    print(f"Using model config: {model_config}")
    model = SparseSensorVirtualMoCap(
        sensor_dim=len(train_dataset.sensor_cols),
        left_sensor_dim=len(
            train_dataset.left_sensor_cols
        ),
        right_sensor_dim=len(
            train_dataset.right_sensor_cols
        ),
        horizons=len(data_config["horizons_ms"]),
        **model_config,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config["lr"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    horizon_s = (
        torch.tensor(
            data_config["horizons_ms"],
            device=device,
            dtype=torch.float32,
        )
        / 1000.0
    )
    loss_weights = config["loss"]
    mode_class_weights = mode_class_weights.to(device)
    orientation_class_weights = (
        orientation_class_weights.to(device)
    )

    def loss_fn(outputs, batch):
        return compute_losses(
            outputs,
            batch,
            loss_weights,
            horizon_s,
            mode_class_weights=mode_class_weights,
            orientation_class_weights=(
                orientation_class_weights
            ),
        )

    output_dir = Path(train_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    best_angle_path = output_dir / "best_angle.pt"
    best_mode_path = output_dir / "best_mode_f1.pt"
    best_orientation_path = output_dir / "best_orientation_f1.pt"
    last_checkpoint_path = output_dir / "last.pt"

    best_val_angle = float("inf")
    best_val_mode_f1 = float("-inf")
    best_val_orientation_f1 = float("-inf")
    patience_counter = 0
    start_epoch = 1
    early_stopping = int(train_config.get("early_stopping", 10))
    epochs = int(train_config["epochs"])

    if args.resume is not None:
        resume_path = (
            last_checkpoint_path
            if args.resume == "auto"
            else Path(args.resume)
        )

        if not resume_path.exists():
            raise FileNotFoundError(
                f"Resume checkpoint not found: {resume_path}"
            )

        resume_checkpoint = torch.load(
            resume_path,
            map_location="cpu",
            weights_only=False,
        )

        if "model_state_dict" not in resume_checkpoint:
            raise KeyError(
                f"{resume_path} does not contain model_state_dict."
            )

        model.load_state_dict(
            resume_checkpoint["model_state_dict"]
        )

        if "optimizer_state_dict" in resume_checkpoint:
            optimizer.load_state_dict(
                resume_checkpoint["optimizer_state_dict"]
            )
            # Ensure optimizer tensors are on the selected device.
            for optimizer_state in optimizer.state.values():
                for key, value in optimizer_state.items():
                    if torch.is_tensor(value):
                        optimizer_state[key] = value.to(device)
        else:
            print(
                "Warning: checkpoint has no optimizer state; "
                "optimizer starts from the configured learning rate."
            )

        completed_epoch = int(
            resume_checkpoint.get("epoch", 0)
        )
        start_epoch = completed_epoch + 1
        best_val_angle = float(
            resume_checkpoint.get(
                "best_val_angle",
                float("inf"),
            )
        )
        previous_val_metrics = resume_checkpoint.get("val_metrics", {})
        best_val_mode_f1 = float(
            resume_checkpoint.get(
                "best_val_mode_f1",
                previous_val_metrics.get("mode_macro_f1", float("-inf")),
            )
        )
        best_val_orientation_f1 = float(
            resume_checkpoint.get(
                "best_val_orientation_f1",
                previous_val_metrics.get("orientation_macro_f1", float("-inf")),
            )
        )
        patience_counter = int(
            resume_checkpoint.get(
                "patience_counter",
                0,
            )
        )

        rng_state = resume_checkpoint.get("rng_state")
        if rng_state is not None:
            if "python" in rng_state:
                random.setstate(rng_state["python"])
            if "numpy" in rng_state:
                np.random.set_state(rng_state["numpy"])
            if "torch" in rng_state:
                torch.set_rng_state(rng_state["torch"])
            if (
                device.type == "cuda"
                and torch.cuda.is_available()
                and "cuda" in rng_state
                and rng_state["cuda"] is not None
            ):
                torch.cuda.set_rng_state_all(
                    rng_state["cuda"]
                )

        print(
            f"Resumed from {resume_path}: "
            f"completed_epoch={completed_epoch}, "
            f"next_epoch={start_epoch}, "
            f"best_val_angle={best_val_angle:.6f}, "
            f"best_val_mode_f1={best_val_mode_f1:.6f}, "
            f"best_val_orientation_f1={best_val_orientation_f1:.6f}, "
            f"patience_counter={patience_counter}"
        )

    if start_epoch > epochs:
        print(
            f"Checkpoint already completed epoch {start_epoch - 1}, "
            f"which is not less than train.epochs={epochs}. "
            "No additional training will be run."
        )

    for epoch in range(start_epoch, epochs + 1):
        print(
            f"Starting epoch {epoch}/{epochs}: "
            f"train_batches={len(train_loader)}, "
            f"val_batches={len(val_loader)}",
            flush=True,
        )

        train_metrics = run_epoch(
            model,
            train_loader,
            loss_fn,
            device,
            optimizer,
            phase=f"epoch {epoch} train",
            collect_classification_metrics=False,
        )

        print(
            f"Epoch {epoch}: training completed; starting validation.",
            flush=True,
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            loss_fn,
            device,
            phase=f"epoch {epoch} val",
            collect_classification_metrics=True,
        )

        monitor_value = float(val_metrics["angle"])
        current_mode_f1 = float(val_metrics.get("mode_macro_f1", float("-inf")))
        current_orientation_f1 = float(
            val_metrics.get("orientation_macro_f1", float("-inf"))
        )

        train_log_metrics = compact_metrics(train_metrics)
        val_log_metrics = compact_metrics(val_metrics)

        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train": train_log_metrics,
                    "val": val_log_metrics,
                    "monitor": {
                        "name": "val_angle",
                        "value": monitor_value,
                    },
                },
                ensure_ascii=False,
            )
        )

        if "mode_accuracy" in val_metrics:
            print(
                "Validation walk-mode metrics:",
                json.dumps(
                    {
                        "accuracy": float(
                            val_metrics["mode_accuracy"]
                        ),
                        "macro_f1": float(
                            val_metrics["mode_macro_f1"]
                        ),
                        "classes": named_mode_metrics(
                            val_metrics,
                            mode_names,
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            )

        if "orientation_accuracy" in val_metrics:
            print(
                "Validation walk-orientation metrics:",
                json.dumps(
                    {
                        "accuracy": float(
                            val_metrics[
                                "orientation_accuracy"
                            ]
                        ),
                        "macro_f1": float(
                            val_metrics[
                                "orientation_macro_f1"
                            ]
                        ),
                        "classes": named_orientation_metrics(
                            val_metrics,
                            orientation_names,
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            )

        if monitor_value < best_val_angle:
            best_val_angle = monitor_value
            patience_counter = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_angle": best_val_angle,
                    "best_val_mode_f1": best_val_mode_f1,
                    "best_val_orientation_f1": best_val_orientation_f1,
                    "patience_counter": patience_counter,
                    "val_metrics": val_metrics,
                    "mode_names": mode_names,
                    "orientation_names": orientation_names,
                    "config": config,
                    "class_balance_info":
                        class_balance_info,
                },
                best_angle_path,
            )
            print(
                f"Saved best angle model: epoch={epoch}, "
                f"val_angle={best_val_angle:.6f}"
            )
        else:
            patience_counter += 1

        if current_mode_f1 > best_val_mode_f1:
            best_val_mode_f1 = current_mode_f1
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_angle": best_val_angle,
                    "best_val_mode_f1": best_val_mode_f1,
                    "best_val_orientation_f1": best_val_orientation_f1,
                    "patience_counter": patience_counter,
                    "val_metrics": val_metrics,
                    "mode_names": mode_names,
                    "orientation_names": orientation_names,
                    "config": config,
                    "class_balance_info":
                        class_balance_info,
                },
                best_mode_path,
            )
            print(
                f"Saved best mode-F1 model: epoch={epoch}, "
                f"val_mode_macro_f1={best_val_mode_f1:.6f}"
            )

        if current_orientation_f1 > best_val_orientation_f1:
            best_val_orientation_f1 = current_orientation_f1
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_angle": best_val_angle,
                    "best_val_mode_f1": best_val_mode_f1,
                    "best_val_orientation_f1": best_val_orientation_f1,
                    "patience_counter": patience_counter,
                    "val_metrics": val_metrics,
                    "mode_names": mode_names,
                    "orientation_names": orientation_names,
                    "config": config,
                    "class_balance_info":
                        class_balance_info,
                },
                best_orientation_path,
            )
            print(
                f"Saved best orientation-F1 model: epoch={epoch}, "
                f"val_orientation_macro_f1={best_val_orientation_f1:.6f}"
            )

        rng_state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            ),
        }

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_angle": best_val_angle,
                "best_val_mode_f1": best_val_mode_f1,
                "best_val_orientation_f1": best_val_orientation_f1,
                "patience_counter": patience_counter,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "mode_names": mode_names,
                "orientation_names": orientation_names,
                "rng_state": rng_state,
                "config": config,
                "class_balance_info":
                    class_balance_info,
            },
            last_checkpoint_path,
        )
        print(
            f"Saved last checkpoint: epoch={epoch} -> "
            f"{last_checkpoint_path}"
        )

        if patience_counter >= early_stopping:
            print(
                f"Early stopping at epoch {epoch}. "
                f"Best val angle={best_val_angle:.6f}"
            )
            break

    if not best_angle_path.exists():
        raise RuntimeError(
            "Training finished without creating best_angle.pt. "
            "When resuming, keep the original best_angle.pt in the same output_dir."
        )

    checkpoint = torch.load(
        best_angle_path,
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    print(
        f"Starting final test: test_batches={len(test_loader)}",
        flush=True,
    )
    test_metrics = run_epoch(
        model,
        test_loader,
        loss_fn,
        device,
        phase="test",
        collect_classification_metrics=True,
    )

    print(
        "TEST",
        json.dumps(
            compact_metrics(test_metrics),
            ensure_ascii=False,
        ),
    )

    with (output_dir / "test_metrics.json").open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(test_metrics, file, ensure_ascii=False, indent=2)

    if "mode_accuracy" in test_metrics:
        test_mode_report = {
            "class_order": mode_names,
            "accuracy": float(test_metrics["mode_accuracy"]),
            "macro_f1": float(test_metrics["mode_macro_f1"]),
            "classes": named_mode_metrics(
                test_metrics,
                mode_names,
            ),
            "confusion_matrix": test_metrics[
                "mode_confusion_matrix"
            ],
        }

        print(
            "TEST walk-mode classification:",
            json.dumps(
                test_mode_report,
                ensure_ascii=False,
                indent=2,
            ),
        )

        with (
            output_dir / "test_mode_classification.json"
        ).open("w", encoding="utf-8") as file:
            json.dump(
                test_mode_report,
                file,
                ensure_ascii=False,
                indent=2,
            )

        save_confusion_matrix(
            confusion_matrix=test_metrics[
                "mode_confusion_matrix"
            ],
            class_names=mode_names,
            output_path=(
                output_dir
                / "test_mode_confusion_matrix.png"
            ),
            title="Walk-mode confusion matrix",
            normalize=False,
        )

        save_confusion_matrix(
            confusion_matrix=test_metrics[
                "mode_confusion_matrix"
            ],
            class_names=mode_names,
            output_path=(
                output_dir
                / "test_mode_confusion_matrix_normalized.png"
            ),
            title="Walk-mode confusion matrix",
            normalize=True,
        )


    if "orientation_accuracy" in test_metrics:
        test_orientation_report = {
            "class_order": orientation_names,
            "accuracy": float(
                test_metrics["orientation_accuracy"]
            ),
            "macro_f1": float(
                test_metrics["orientation_macro_f1"]
            ),
            "classes": named_orientation_metrics(
                test_metrics,
                orientation_names,
            ),
            "confusion_matrix": test_metrics[
                "orientation_confusion_matrix"
            ],
        }

        print(
            "TEST walk-orientation classification:",
            json.dumps(
                test_orientation_report,
                ensure_ascii=False,
                indent=2,
            ),
        )

        with (
            output_dir
            / "test_orientation_classification.json"
        ).open("w", encoding="utf-8") as file:
            json.dump(
                test_orientation_report,
                file,
                ensure_ascii=False,
                indent=2,
            )

        save_confusion_matrix(
            confusion_matrix=test_metrics[
                "orientation_confusion_matrix"
            ],
            class_names=orientation_names,
            output_path=(
                output_dir
                / "test_orientation_confusion_matrix.png"
            ),
            title="Walk-orientation confusion matrix",
            normalize=False,
        )

        save_confusion_matrix(
            confusion_matrix=test_metrics[
                "orientation_confusion_matrix"
            ],
            class_names=orientation_names,
            output_path=(
                output_dir
                / "test_orientation_confusion_matrix_normalized.png"
            ),
            title="Walk-orientation confusion matrix",
            normalize=True,
        )


if __name__ == "__main__":
    main()
