#!/usr/bin/env python3
"""Aggregate 7-class locomotion-mode classification across LOSO test folds.

The script reads one ``test_mode_classification*.json`` file from each
``test_*`` directory.  Metrics are recalculated from the confusion matrices;
values already stored in the JSON files are not averaged.

Expected JSON fields
--------------------
``class_order``
    Ordered list of class keys used by the confusion matrix.
``confusion_matrix``
    Square matrix with ground-truth classes in rows and predicted classes in
    columns.

Default input layout
--------------------
runs/LOSO_final/DilatedTCN_TP/
  test_01/test_mode_classification.json
  ...
  test_25/test_mode_classification.json

Only directories that actually exist are used.  By default, exactly 20 test
participants are required.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_CLASS_ORDER = [
    "walk",
    "slope_up",
    "slope_down",
    "stairs_up",
    "stairs_down",
    "pavement_up",
    "pavement_down",
]

DISPLAY_LABELS = {
    "walk": "Level walking",
    "slope_up": "Slope ascent",
    "slope_down": "Slope descent",
    "stairs_up": "Stair ascent",
    "stairs_down": "Stair descent",
    "pavement_up": "Pavement ascent",
    "pavement_down": "Pavement descent",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate participant-level and pooled locomotion-mode "
            "classification results from LOSO test folders."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("runs/LOSO_final/DilatedTCN_TP"),
        help="Directory containing test_XX folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory. Default: "
            "<root>/locomotion_mode_classification_summary"
        ),
    )
    parser.add_argument(
        "--json-pattern",
        default="test_mode_classification*.json",
        help="Glob pattern used within each test folder.",
    )
    parser.add_argument(
        "--expected-participants",
        type=int,
        default=20,
        help="Required number of test folders; set to 0 to disable the check.",
    )
    parser.add_argument(
        "--title",
        default="Row-normalized locomotion-mode confusion matrix",
        help="Title for the confusion-matrix figure.",
    )
    return parser.parse_args()


def participant_sort_key(path: Path) -> tuple[int, str]:
    match = re.fullmatch(r"test_(\d+)", path.name)
    if not match:
        return (10**9, path.name)
    return (int(match.group(1)), path.name)


def participant_label(path: Path) -> str:
    match = re.fullmatch(r"test_(\d+)", path.name)
    if not match:
        raise ValueError(f"Unexpected test-directory name: {path.name}")
    return f"S{int(match.group(1)):02d}"


def find_result_json(test_dir: Path, pattern: str) -> Path:
    matches = sorted(test_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"No file matching {pattern!r} was found in {test_dir}"
        )
    if len(matches) > 1:
        names = ", ".join(path.name for path in matches)
        raise RuntimeError(
            f"Multiple files matching {pattern!r} were found in {test_dir}: "
            f"{names}. Use --json-pattern to select exactly one file."
        )
    return matches[0]


def load_and_reorder_confusion_matrix(
    json_path: Path, target_order: Sequence[str]
) -> np.ndarray:
    with json_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if "class_order" not in payload or "confusion_matrix" not in payload:
        raise KeyError(
            f"{json_path} must contain 'class_order' and 'confusion_matrix'."
        )

    source_order = [str(item) for item in payload["class_order"]]
    if len(source_order) != len(set(source_order)):
        raise ValueError(f"Duplicate class names in {json_path}: {source_order}")
    if set(source_order) != set(target_order):
        missing = sorted(set(target_order) - set(source_order))
        extra = sorted(set(source_order) - set(target_order))
        raise ValueError(
            f"Class mismatch in {json_path}. Missing={missing}; extra={extra}"
        )

    matrix = np.asarray(payload["confusion_matrix"], dtype=float)
    expected_shape = (len(source_order), len(source_order))
    if matrix.shape != expected_shape:
        raise ValueError(
            f"Confusion matrix in {json_path} has shape {matrix.shape}; "
            f"expected {expected_shape}."
        )
    if not np.all(np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError(f"Invalid confusion-matrix values in {json_path}.")
    if not np.allclose(matrix, np.rint(matrix)):
        raise ValueError(
            f"Confusion matrix in {json_path} must contain integer counts."
        )

    index = {name: idx for idx, name in enumerate(source_order)}
    reorder = [index[name] for name in target_order]
    return np.rint(matrix[np.ix_(reorder, reorder)]).astype(np.int64)


def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    output = np.zeros_like(numerator, dtype=float)
    np.divide(numerator, denominator, out=output, where=denominator != 0)
    return output


def class_metrics(matrix: np.ndarray) -> dict[str, np.ndarray]:
    true_positive = np.diag(matrix).astype(float)
    support = matrix.sum(axis=1).astype(float)
    predicted = matrix.sum(axis=0).astype(float)
    precision = safe_divide(true_positive, predicted)
    recall = safe_divide(true_positive, support)
    f1 = safe_divide(2.0 * precision * recall, precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
        "predicted_count": predicted,
    }


def participant_metrics(matrix: np.ndarray) -> dict[str, float | int]:
    metrics = class_metrics(matrix)
    support = metrics["support"]
    present = support > 0
    total = int(matrix.sum())
    if total == 0 or not np.any(present):
        raise ValueError("A participant confusion matrix contains no observations.")

    accuracy = float(np.trace(matrix) / total)
    macro_precision = float(np.mean(metrics["precision"][present]))
    macro_recall = float(np.mean(metrics["recall"][present]))
    macro_f1 = float(np.mean(metrics["f1"][present]))
    weighted_f1 = float(np.average(metrics["f1"][present], weights=support[present]))

    return {
        "total_support": total,
        "n_present_classes": int(np.sum(present)),
        "accuracy": accuracy,
        "balanced_accuracy": macro_recall,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }


def write_csv(path: Path, fieldnames: Sequence[str], rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_matrix_csv(
    path: Path,
    matrix: np.ndarray,
    class_order: Sequence[str],
    numeric_format: str | None = None,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["ground_truth\\predicted", *class_order])
        for class_name, row in zip(class_order, matrix):
            if numeric_format is None:
                values = [int(value) for value in row]
            else:
                values = [format(float(value), numeric_format) for value in row]
            writer.writerow([class_name, *values])


def describe(values: Sequence[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=float)
    return {
        "n": int(array.size),
        "mean": float(np.mean(array)),
        "sd": float(np.std(array, ddof=1)) if array.size > 1 else 0.0,
        "median": float(np.median(array)),
        "q1": float(np.percentile(array, 25)),
        "q3": float(np.percentile(array, 75)),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def plot_normalized_confusion_matrix(
    normalized: np.ndarray,
    display_labels: Sequence[str],
    output_dir: Path,
    title: str,
) -> None:
    figure, axis = plt.subplots(figsize=(9.6, 8.2))
    image = axis.imshow(normalized, cmap="viridis", vmin=0.0, vmax=1.0)
    colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("Proportion of true class", fontsize=11)

    positions = np.arange(len(display_labels))
    axis.set_xticks(positions, labels=display_labels, rotation=35, ha="right")
    axis.set_yticks(positions, labels=display_labels)
    axis.set_xlabel("Predicted class", fontsize=12)
    axis.set_ylabel("Ground-truth class", fontsize=12)
    axis.set_title(title, fontsize=14, pad=14)
    axis.tick_params(axis="both", labelsize=10)

    for row in range(normalized.shape[0]):
        for column in range(normalized.shape[1]):
            value = normalized[row, column]
            text_color = "white" if value >= 0.55 else "black"
            axis.text(
                column,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
            )

    for spine in axis.spines.values():
        spine.set_linewidth(0.8)
    figure.tight_layout()
    figure.savefig(
        output_dir / "locomotion_mode_confusion_matrix_row_normalized.png",
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        output_dir / "locomotion_mode_confusion_matrix_row_normalized.pdf",
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else root / "locomotion_mode_classification_summary"
    )

    if not root.is_dir():
        raise FileNotFoundError(f"Input root does not exist: {root}")

    candidate_dirs = sorted(
        [path for path in root.glob("test_*") if path.is_dir()],
        key=participant_sort_key,
    )
    # Ignore unrelated or incomplete test_* directories that do not contain
    # the requested result file.  The participant-count check below still
    # prevents silent analysis of an incomplete 20-fold result set.
    test_dirs = [
        path for path in candidate_dirs if any(path.glob(args.json_pattern))
    ]
    if args.expected_participants and len(test_dirs) != args.expected_participants:
        raise RuntimeError(
            f"Found {len(test_dirs)} test directories under {root}; "
            f"expected {args.expected_participants}. Found: "
            + ", ".join(path.name for path in test_dirs)
        )
    if not test_dirs:
        raise RuntimeError(f"No test_* directories were found under {root}")

    output_dir.mkdir(parents=True, exist_ok=True)
    class_order = DEFAULT_CLASS_ORDER
    display_labels = [DISPLAY_LABELS[name] for name in class_order]

    matrices: list[np.ndarray] = []
    participant_rows: list[dict] = []
    participant_class_rows: list[dict] = []
    source_files: list[str] = []

    for test_dir in test_dirs:
        participant = participant_label(test_dir)
        json_path = find_result_json(test_dir, args.json_pattern)
        matrix = load_and_reorder_confusion_matrix(json_path, class_order)
        matrices.append(matrix)
        source_files.append(str(json_path))

        summary = participant_metrics(matrix)
        participant_rows.append({"participant": participant, **summary})

        per_class = class_metrics(matrix)
        for index, class_key in enumerate(class_order):
            participant_class_rows.append(
                {
                    "participant": participant,
                    "class_key": class_key,
                    "class": DISPLAY_LABELS[class_key],
                    "precision": float(per_class["precision"][index]),
                    "recall": float(per_class["recall"][index]),
                    "f1": float(per_class["f1"][index]),
                    "support": int(per_class["support"][index]),
                    "predicted_count": int(per_class["predicted_count"][index]),
                }
            )

    pooled_matrix = np.sum(np.stack(matrices, axis=0), axis=0)
    pooled_class = class_metrics(pooled_matrix)
    pooled_summary = participant_metrics(pooled_matrix)
    row_totals = pooled_matrix.sum(axis=1, keepdims=True)
    normalized = safe_divide(pooled_matrix.astype(float), row_totals.astype(float))

    pooled_class_rows = []
    for index, class_key in enumerate(class_order):
        pooled_class_rows.append(
            {
                "class_key": class_key,
                "class": DISPLAY_LABELS[class_key],
                "precision": float(pooled_class["precision"][index]),
                "recall": float(pooled_class["recall"][index]),
                "f1": float(pooled_class["f1"][index]),
                "support": int(pooled_class["support"][index]),
                "predicted_count": int(pooled_class["predicted_count"][index]),
            }
        )

    write_csv(
        output_dir / "locomotion_mode_class_metrics_pooled.csv",
        [
            "class_key",
            "class",
            "precision",
            "recall",
            "f1",
            "support",
            "predicted_count",
        ],
        pooled_class_rows,
    )
    write_csv(
        output_dir / "locomotion_mode_class_metrics_by_participant.csv",
        [
            "participant",
            "class_key",
            "class",
            "precision",
            "recall",
            "f1",
            "support",
            "predicted_count",
        ],
        participant_class_rows,
    )
    write_csv(
        output_dir / "locomotion_mode_participant_metrics.csv",
        [
            "participant",
            "total_support",
            "n_present_classes",
            "accuracy",
            "balanced_accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
        ],
        participant_rows,
    )

    summary_metric_names = [
        "total_support",
        "n_present_classes",
        "accuracy",
        "balanced_accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "weighted_f1",
    ]
    cohort_summary_rows = []
    for metric_name in summary_metric_names:
        values = [float(row[metric_name]) for row in participant_rows]
        cohort_summary_rows.append({"metric": metric_name, **describe(values)})
    write_csv(
        output_dir / "locomotion_mode_participant_summary.csv",
        ["metric", "n", "mean", "sd", "median", "q1", "q3", "min", "max"],
        cohort_summary_rows,
    )

    write_matrix_csv(
        output_dir / "locomotion_mode_confusion_matrix_counts.csv",
        pooled_matrix,
        class_order,
    )
    write_matrix_csv(
        output_dir / "locomotion_mode_confusion_matrix_row_normalized.csv",
        normalized,
        class_order,
        numeric_format=".8f",
    )
    plot_normalized_confusion_matrix(
        normalized,
        display_labels,
        output_dir,
        args.title,
    )

    metadata = {
        "input_root": str(root),
        "json_pattern": args.json_pattern,
        "n_participants": len(participant_rows),
        "participants": [row["participant"] for row in participant_rows],
        "class_order": class_order,
        "display_labels": display_labels,
        "pooled_metrics": pooled_summary,
        "participant_macro_metric_definition": (
            "Unweighted mean over classes with nonzero ground-truth support "
            "for that participant."
        ),
        "confusion_matrix_orientation": (
            "Rows are ground-truth classes; columns are predicted classes."
        ),
        "source_files": source_files,
    }
    with (output_dir / "locomotion_mode_analysis_summary.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)

    print(f"Processed {len(participant_rows)} participants.")
    print(f"Outputs written to: {output_dir}")


if __name__ == "__main__":
    main()
