"""Evaluate a training checkpoint against <data>/test."""

import argparse
from pathlib import Path

import torch
from torch import nn
from sklearn.metrics import (
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from data_loader import create_test_dataloader
from metrics import evaluate
from models import build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a model on the test split")
    parser.add_argument("--data", default="./dataset", help="Dataset root containing test/")
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/ViT_best.pth"), help="Checkpoint saved by python -m scripts.train")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def run_evaluation(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    class_names = checkpoint["class_names"]
    model = build_model(
        checkpoint["model_name"],
        num_classes=len(class_names),
        img_size=checkpoint["img_size"],
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    test_loader = create_test_dataloader(
        data_dir=args.data,
        class_names=class_names,
        batch_size=args.batch_size,
        img_size=checkpoint["img_size"],
        num_workers=args.num_workers,
    )
    metrics = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)
    labels, predictions = metrics["labels"], metrics["predictions"]
    class_indices = list(range(len(class_names)))
    print(f"Device: {device} | Model: {checkpoint['model_name']} | Test samples: {len(labels)}")
    print(f"Test Loss: {metrics['loss']:.4f} | Test Acc: {metrics['accuracy']:.1%}")
    print(f"Balanced Accuracy: {balanced_accuracy_score(labels, predictions):.1%}")
    print(f"Macro F1-score: {f1_score(labels, predictions, labels=class_indices, average='macro', zero_division=0):.4f}")
    print("\nClassification report:")
    print(classification_report(labels, predictions, labels=class_indices, target_names=class_names, zero_division=0))
    matrix = confusion_matrix(labels, predictions, labels=class_indices)
    print("Per-class accuracy:")
    for index, name in enumerate(class_names):
        total = matrix[index].sum()
        accuracy = f"{matrix[index, index] / total:.1%}" if total else "N/A"
        print(f"  {name}: {accuracy}")
    print(f"\nConfusion matrix (rows=true, columns=predicted; order={class_names}):")
    print(matrix)
    return metrics


if __name__ == "__main__":
    run_evaluation(parse_args())
