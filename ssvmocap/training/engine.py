from __future__ import annotations

import torch
from tqdm import tqdm


def compute_classification_metrics(
    targets: torch.Tensor,
    predictions: torch.Tensor,
    num_classes: int,
) -> dict:
    targets = targets.to(torch.long).cpu()
    predictions = predictions.to(torch.long).cpu()

    valid = (
        (targets >= 0)
        & (targets < num_classes)
        & (predictions >= 0)
        & (predictions < num_classes)
    )
    targets = targets[valid]
    predictions = predictions[valid]

    indices = targets * num_classes + predictions
    confusion = torch.bincount(
        indices,
        minlength=num_classes * num_classes,
    ).reshape(num_classes, num_classes)

    confusion_float = confusion.to(torch.float64)
    true_positive = confusion_float.diag()
    actual_count = confusion_float.sum(dim=1)
    predicted_count = confusion_float.sum(dim=0)

    recall = torch.where(
        actual_count > 0,
        true_positive / actual_count,
        torch.zeros_like(actual_count),
    )
    precision = torch.where(
        predicted_count > 0,
        true_positive / predicted_count,
        torch.zeros_like(predicted_count),
    )
    f1 = torch.where(
        precision + recall > 0,
        2.0 * precision * recall / (precision + recall),
        torch.zeros_like(precision),
    )

    total = confusion_float.sum()
    accuracy = float(true_positive.sum() / total) if total > 0 else 0.0
    macro_f1 = float(f1.mean())

    return {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "per_class_recall": recall.tolist(),
        "per_class_precision": precision.tolist(),
        "per_class_f1": f1.tolist(),
        "confusion_matrix": confusion.tolist(),
        "support": actual_count.to(torch.long).tolist(),
    }


def move(batch, device):
    return {
        key: (
            value.to(device, non_blocking=True)
            if torch.is_tensor(value)
            else value
        )
        for key, value in batch.items()
    }


def run_epoch(
    model,
    loader,
    loss_fn,
    device,
    optimizer=None,
    phase: str | None = None,
    progress_update_every: int = 50,
    collect_classification_metrics: bool = True,
):
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    if phase is None:
        phase = "train" if is_training else "eval"

    metric_sums = {}
    sample_count = 0

    current_abs_error_sum = 0.0
    current_squared_error_sum = 0.0
    current_element_count = 0

    future_abs_error_sum = 0.0
    future_squared_error_sum = 0.0
    future_element_count = 0

    mode_targets = []
    mode_predictions = []
    orientation_targets = []
    orientation_predictions = []

    progress = tqdm(
        loader,
        desc=phase,
        total=len(loader),
        leave=True,
        dynamic_ncols=True,
        mininterval=1.0,
    )

    
    for batch_index, batch in enumerate(progress, start=1):
        
        batch = move(batch, device)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            outputs = model(batch)

            losses = loss_fn(outputs, batch)
            total_loss = losses["total"]

            if not torch.isfinite(total_loss):
                raise FloatingPointError(
                    f"{phase}: non-finite total loss at batch "
                    f"{batch_index}: {total_loss.detach().item()}"
                )

            if is_training:
                total_loss.backward()
                optimizer.step()

               
        batch_size = batch["sensor"].shape[0]
        sample_count += batch_size

        current_error = (
            outputs["current_angles"]
            - batch["current_angles"]
        ).detach().float()
        future_error = (
            outputs["future_angles"]
            - batch["future_angles"]
        ).detach().float()

        current_abs_error_sum += current_error.abs().sum().item()
        current_squared_error_sum += current_error.square().sum().item()
        current_element_count += current_error.numel()

        future_abs_error_sum += future_error.abs().sum().item()
        future_squared_error_sum += future_error.square().sum().item()
        future_element_count += future_error.numel()

        for name, value in losses.items():
            metric_sums[name] = (
                metric_sums.get(name, 0.0)
                + float(value.detach().item()) * batch_size
            )

        if (
            collect_classification_metrics
            and "mode_logits" in outputs
            and "walk_mode" in batch
        ):
            predicted_mode = outputs["mode_logits"].argmax(dim=1)
            mode_targets.append(batch["walk_mode"].detach().cpu())
            mode_predictions.append(predicted_mode.detach().cpu())

        if (
            collect_classification_metrics
            and "orientation_logits" in outputs
            and "walk_orientation" in batch
        ):
            predicted_orientation = outputs[
                "orientation_logits"
            ].argmax(dim=1)
            orientation_targets.append(
                batch["walk_orientation"].detach().cpu()
            )
            orientation_predictions.append(
                predicted_orientation.detach().cpu()
            )

        if (
            batch_index == 1
            or batch_index % max(progress_update_every, 1) == 0
            or batch_index == len(loader)
        ):
            postfix = {
                "batch": f"{batch_index}/{len(loader)}",
                "total": f"{float(total_loss.detach()):.4f}",
            }
            if "angle" in losses:
                postfix["angle"] = f"{float(losses['angle'].detach()):.4f}"
            if "velocity" in losses:
                postfix["velocity"] = f"{float(losses['velocity'].detach()):.4f}"
            progress.set_postfix(postfix)

    metrics = {
        name: value / max(sample_count, 1)
        for name, value in metric_sums.items()
    }

    metrics.update({
        "current_angle_mae_deg": current_abs_error_sum / max(current_element_count, 1),
        "current_angle_rmse_deg": (current_squared_error_sum / max(current_element_count, 1)) ** 0.5,
        "future_angle_mae_deg": future_abs_error_sum / max(future_element_count, 1),
        "future_angle_rmse_deg": (future_squared_error_sum / max(future_element_count, 1)) ** 0.5,
    })

    if mode_targets:
        mode_metrics = compute_classification_metrics(
            targets=torch.cat(mode_targets, dim=0),
            predictions=torch.cat(mode_predictions, dim=0),
            num_classes=int(outputs["mode_logits"].shape[1]),
        )
        metrics.update({
            "mode_accuracy": mode_metrics["accuracy"],
            "mode_macro_f1": mode_metrics["macro_f1"],
            "mode_per_class_recall": mode_metrics["per_class_recall"],
            "mode_per_class_precision": mode_metrics["per_class_precision"],
            "mode_per_class_f1": mode_metrics["per_class_f1"],
            "mode_confusion_matrix": mode_metrics["confusion_matrix"],
            "mode_support": mode_metrics["support"],
        })

    if orientation_targets:
        orientation_metrics = compute_classification_metrics(
            targets=torch.cat(orientation_targets, dim=0),
            predictions=torch.cat(orientation_predictions, dim=0),
            num_classes=int(outputs["orientation_logits"].shape[1]),
        )
        metrics.update({
            "orientation_accuracy": orientation_metrics["accuracy"],
            "orientation_macro_f1": orientation_metrics["macro_f1"],
            "orientation_per_class_recall": orientation_metrics["per_class_recall"],
            "orientation_per_class_precision": orientation_metrics["per_class_precision"],
            "orientation_per_class_f1": orientation_metrics["per_class_f1"],
            "orientation_confusion_matrix": orientation_metrics["confusion_matrix"],
            "orientation_support": orientation_metrics["support"],
        })

    return metrics
