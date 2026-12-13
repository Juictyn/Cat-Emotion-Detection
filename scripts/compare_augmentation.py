"""Run 8 paired validation experiments: python -m scripts.compare_augmentation"""

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from data_loader import get_transforms
from metrics import plot_confusion_matrix, save_json, summarize
from models import build_feature_extractor
from scripts import train
from utils import get_device, set_seed


@torch.no_grad()
def extract(dataset, transform, extractor, args):
    dataset.transform = transform
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    rows = []
    for images, _ in loader:
        if extractor is not None:
            images = extractor(images.to(get_device(args.device)))
        rows.append(images.flatten(1).cpu().numpy())
    return np.concatenate(rows)


def classical(args, training, valid, weights, record, modes=("raw", "aug"), test=None):
    for pixels in (True, False):
        if pixels:
            # Preserve RGB values in [0, 1] before fitting the pixel scaler.
            aug, plain = get_transforms("strong", 32, (0.,) * 3, (1.,) * 3)
            extractor = None
            methods = [("knn_pixels32_k31", StandardScaler(), KNeighborsClassifier(31, weights="distance"))]
        else:
            aug, plain = get_transforms("strong", 224)
            extractor = build_feature_extractor("ViT").to(get_device(args.device))
            methods = [
                ("knn_ViT_k3", Normalizer(), KNeighborsClassifier(3, weights="distance")),
                ("logreg_ViT_C0.03", StandardScaler(),
                 LogisticRegression(C=0.03, class_weight="balanced", max_iter=5000, random_state=args.seed)),
            ]
        x = extract(training, plain, extractor, args)
        y = np.asarray(training.targets)
        validation = extract(valid, plain, extractor, args)
        if test is not None:
            validation = np.concatenate([validation, extract(test, plain, extractor, args)])
        for mode in modes:
            if mode == "aug":
                set_seed(args.seed)
                x = np.concatenate([x, extract(training, aug, extractor, args)])
                y = np.tile(y, 2)
            for name, scaler, classifier in methods:
                pipeline = make_pipeline(scaler, classifier).fit(x, y)
                joblib.dump({"pipeline": pipeline, "classes": training.classes},
                            weights / f"{name}_{mode}.joblib")
                record(name, mode, pipeline.predict(validation))


def write_table(folder, scores):
    rows = []
    for name, pair in scores.items():
        row = {"method": name}
        for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
            for mode, values in pair.items():
                row[f"{mode}_{metric}"] = round(values[metric], 6)
            if len(pair) == 2:
                row[f"delta_{metric}_pp"] = round(100 * (pair["aug"][metric] - pair["raw"][metric]), 3)
        rows.append(row)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (folder / "comparison.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vit-trial", action="store_true", help="Only linear probe and u2, with dropout and early stopping")
    parser.add_argument("--data", type=Path, default=Path("CatEmotions"))
    parser.add_argument("--output", type=Path, default=Path("results/augmentation"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true", help="Reuse completed pairs/runs on unchanged data")
    args = parser.parse_args()
    if args.vit_trial and args.output == Path("results/augmentation"):
        args.output = Path("results/vit_trial")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive")
    training = ImageFolder(args.data / "train")
    valid = ImageFolder(args.data / "valid")
    if len(training) < 31 or training.classes != valid.classes:
        parser.error("Need at least 31 training images and matching train/valid classes")
    folder = args.output
    weights = folder / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    config = {"data": str(args.data.resolve()), "epochs": args.epochs, "batch_size": args.batch_size,
              "seed": args.seed, "device": str(get_device(args.device)), "classes": training.classes,
              "train": len(training), "valid": len(valid)}
    manifest = folder / "config.json"
    if args.vit_trial:
        config.update(vit_trial=True, head_dropout=0.3, patience=5, weight_decay=0.05,
                      lr=5e-4, backbone_lr_mult=0.02, label_smoothing=0.1)
    if manifest.exists():
        if not args.resume or json.loads(manifest.read_text()) != config:
            parser.error("Use a new --output directory or --resume with identical settings and data")
    save_json(manifest, config)
    scores = {}

    def record(name, mode, predictions):
        run = f"{name}_{mode}"
        metrics = summarize(valid.targets, predictions, training.classes, title=run)
        plot_confusion_matrix(metrics["confusion_matrix"], training.classes, run, folder / f"{run}_confusion.png")
        save_json(folder / f"{run}_metrics.json", metrics)
        scores.setdefault(name, {})[mode] = metrics
        write_table(folder, scores)

    # Recompute the inexpensive classical fits together to share frozen features.
    set_seed(args.seed)
    if not args.vit_trial:
        classical(args, training, valid, weights, record)
    depths = (0, 2) if args.vit_trial else (0, 2, 4, 6, 8)
    for depth in depths:
        name = f"ViT_u{depth}" if depth else "ViT_linear"
        for mode in ("raw", "aug"):
            run = f"{name}_{mode}"
            saved = folder / f"{run}_metrics.json"
            if args.resume and saved.exists() and (weights / f"{run}_best.pth").exists():
                scores.setdefault(name, {})[mode] = json.loads(saved.read_text())
                write_table(folder, scores)
                continue
            options = train.parse_args([
                "--model", "ViT", "--data", str(args.data), "--unfreeze", str(depth),
                "--tag", mode if depth else f"linear_{mode}", "--aug", "none" if mode == "raw" else "strong",
                "--epochs", str(args.epochs), "--batch-size", str(args.batch_size), "--num-workers", "0",
                "--device", args.device, "--seed", str(args.seed), "--lr", "5e-4",
                "--backbone-lr-mult", "0.05", "--scheduler", "cosine", "--label-smoothing", "0.1",
                "--results-dir", str(folder), "--weights-dir", str(weights),
            ])
            if args.vit_trial:
                options.head_dropout = config["head_dropout"]
                options.patience = config["patience"]
                options.weight_decay = config["weight_decay"]
                options.backbone_lr_mult = config["backbone_lr_mult"]
            best = train.run_training(options)
            assert best["labels"] == valid.targets
            record(name, mode, best["predictions"])
    print(f"Validation comparison: {folder / 'comparison.csv'}")


if __name__ == "__main__":
    main()
