"""Evaluate a training checkpoint on <data>/test (or another split).

Writes, under --results-dir:
  <run>_<split>_preds.csv      one row per image (input for scripts.compare)
  <run>_<split>_metrics.json   accuracy, balanced accuracy, macro F1, per-class accuracy
  <run>_<split>_confusion.png  confusion matrix
"""

import argparse
from pathlib import Path

from torch import nn

from data_loader import create_eval_dataloader, relative_paths
from metrics import evaluate, plot_confusion_matrix, save_json, save_predictions, summarize
from models import load_checkpoint
from utils import get_device


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a model on the test split")
    parser.add_argument("--data", default="./dataset", help="Dataset root containing test/")
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/ViT_best.pth"), help="Checkpoint saved by python -m scripts.train")
    parser.add_argument("--split", default="test", help="Folder under --data to evaluate (default: test)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda or mps")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    return parser.parse_args()


def run_evaluation(args):
    device = get_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    class_names = checkpoint["class_names"]
    name = checkpoint.get("run_name", checkpoint["model_name"])
    loader = create_eval_dataloader(
        data_dir=args.data,
        class_names=class_names,
        split=args.split,
        batch_size=args.batch_size,
        img_size=checkpoint["img_size"],
        num_workers=args.num_workers,
    )
    metrics = evaluate(model, loader, nn.CrossEntropyLoss(), device)
    print(f"Device: {device} | Run: {name} | Split: {args.split} | Samples: {len(metrics['labels'])}")
    print(f"Loss: {metrics['loss']:.4f}")
    summary = summarize(metrics["labels"], metrics["predictions"], class_names, title=f"{name} on {args.split}")

    prefix = Path(args.results_dir) / f"{name}_{args.split}"
    save_predictions(
        prefix.with_name(prefix.name + "_preds.csv"),
        relative_paths(loader.dataset),
        metrics["labels"],
        metrics["predictions"],
        class_names,
        metrics["probabilities"],
    )
    save_json(prefix.with_name(prefix.name + "_metrics.json"), {"run_name": name, "split": args.split, "loss": metrics["loss"], **summary})
    plot_confusion_matrix(
        summary["confusion_matrix"], class_names, f"{name} ({args.split})", prefix.with_name(prefix.name + "_confusion.png")
    )
    return metrics


if __name__ == "__main__":
    run_evaluation(parse_args())
