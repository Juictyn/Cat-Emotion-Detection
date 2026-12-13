"""Shared inference, metrics, prediction files and plots."""

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    labels = []
    predictions = []
    probabilities = []

    with torch.no_grad():
        for images, batch_labels in loader:
            images, batch_labels = images.to(device), batch_labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, batch_labels).item() * images.size(0)
            labels.extend(batch_labels.cpu().tolist())
            predictions.extend(outputs.argmax(dim=1).cpu().tolist())
            probabilities.extend(outputs.softmax(dim=1).cpu().tolist())

    if not labels:
        raise ValueError("Cannot evaluate an empty dataset")

    return {
        "loss": total_loss / len(labels),
        "accuracy": sum(a == b for a, b in zip(labels, predictions)) / len(labels),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "labels": labels,
        "predictions": predictions,
        "probabilities": probabilities,
    }


def summarize(labels: Sequence[int], predictions: Sequence[int], class_names: List[str], title: str = "") -> Dict:
    """Print overall, balanced and per-class accuracy, macro F1 and the confusion matrix."""
    labels = np.asarray(labels)
    predictions = np.asarray(predictions)
    class_indices = list(range(len(class_names)))
    matrix = confusion_matrix(labels, predictions, labels=class_indices)
    support = matrix.sum(axis=1)
    per_class = {
        name: (float(matrix[i, i] / support[i]) if support[i] else None)
        for i, name in enumerate(class_names)
    }
    present = sorted(set(labels.tolist()))
    result = {
        "n": int(len(labels)),
        "accuracy": float((labels == predictions).mean()),
        # Averaged over the classes that actually occur in this split.
        "balanced_accuracy": float(np.mean([per_class[class_names[i]] for i in present])),
        "macro_f1": float(f1_score(labels, predictions, labels=present, average="macro", zero_division=0)),
        "per_class_accuracy": per_class,
        "support": {name: int(support[i]) for i, name in enumerate(class_names)},
        "confusion_matrix": matrix.tolist(),
    }

    if title:
        print(f"\n=== {title} ===")
    print(f"Samples: {result['n']}")
    print(f"Accuracy: {result['accuracy']:.1%}")
    print(f"Balanced accuracy: {result['balanced_accuracy']:.1%}")
    print(f"Macro F1-score: {result['macro_f1']:.4f}")
    print("\nClassification report:")
    print(classification_report(labels, predictions, labels=class_indices, target_names=class_names, zero_division=0))
    print("Per-class accuracy:")
    for name in class_names:
        accuracy = per_class[name]
        shown = f"{accuracy:.1%}" if accuracy is not None else "N/A (no images)"
        print(f"  {name:12s} {shown}  (n={result['support'][name]})")
    print(f"\nConfusion matrix (rows=true, columns=predicted; order={class_names}):")
    print(matrix)
    return result


def save_predictions(
    path: Path,
    image_paths: Sequence[str],
    labels: Sequence[int],
    predictions: Sequence[int],
    class_names: List[str],
    probabilities: Optional[Sequence[Sequence[float]]] = None,
) -> None:
    """One row per image: path, label, prediction (class names) and optional class probabilities.

    scripts.compare joins these files on `path`, so every model must be run on the same split.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["path", "label", "prediction", "correct"]
    if probabilities is not None:
        header += [f"prob_{name}" for name in class_names]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for index, (image_path, label, prediction) in enumerate(zip(image_paths, labels, predictions)):
            row = [image_path, class_names[label], class_names[prediction], int(label == prediction)]
            if probabilities is not None:
                row += [f"{p:.6f}" for p in probabilities[index]]
            writer.writerow(row)
    print(f"Saved predictions: {path}")


def save_json(path: Path, data: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def plot_confusion_matrix(matrix, class_names: List[str], title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(confusion_matrix=np.asarray(matrix), display_labels=class_names).plot(
        ax=ax, cmap="Blues", xticks_rotation=45, colorbar=False
    )
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved confusion matrix: {path}")


def plot_history(history: List[Dict], title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="Training")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="Validation")
    axes[0].set_ylabel("Loss")
    axes[1].plot(epochs, [row["train_acc"] for row in history], label="Training")
    axes[1].plot(epochs, [row["val_acc"] for row in history], label="Validation")
    axes[1].set_ylabel("Accuracy")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved training curves: {path}")
