"""Original without augmentation vs Revised with strong augmentation."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
from torchvision.datasets import ImageFolder

from metrics import plot_confusion_matrix, save_json, summarize
from scripts import train
from scripts.compare_augmentation import classical
from scripts.evaluate import run_evaluation
from utils import get_device, set_seed


def fingerprint(dataset):
    h = hashlib.sha256()
    for path, label in dataset.samples:
        h.update(Path(path).relative_to(dataset.root).as_posix().encode())
        h.update(bytes([label]))
        h.update(hashlib.sha256(Path(path).read_bytes()).digest())
    return h.hexdigest()


def save_scores(folder, scores):
    frame = pd.DataFrame(scores)
    frame.to_csv(folder / "runs.csv", index=False)
    pivot = frame.pivot(index="model", columns="group", values="test_accuracy")
    if len(pivot.columns) == 2:
        pivot["delta_pp"] = (pivot["revised_aug"] - pivot["original_raw"]) * 100
    pivot.to_csv(folder / "comparison.csv", float_format="%.6f")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=Path("CatEmotions_Original"))
    parser.add_argument("--revised", type=Path, default=Path("CatEmotions_Revised"))
    parser.add_argument("--output", type=Path, default=Path("results/original_vs_revised"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check", action="store_true", help="Verify datasets without training")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive")
    args.device = str(get_device(args.device))
    groups = {"original_raw": args.original, "revised_aug": args.revised}
    datasets = {}
    config = dict(seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, device=args.device,
                  lr=5e-4, backbone_lr_mult=0.02, patience=5, label_smoothing=0.1,
                  weight_decay=0.05, head_dropout=0.3, scheduler="cosine")
    classes = None
    for group, root in groups.items():
        splits = [ImageFolder(root / split) for split in ("train", "valid", "test")]
        classes = classes or splits[0].classes
        if len(splits[0]) < 31 or any(x.classes != classes for x in splits):
            parser.error("Check training size and class folders across splits")
        datasets[group] = splits
        config[group] = [str(root.resolve()), *map(fingerprint, splits)]
        print(group, "train/valid/test:", *map(len, splits))
    if config["original_raw"][-1] != config["revised_aug"][-1]:
        parser.error("Test files or labels differ between datasets")
    print("Identical test sets. 3 classical and 5 neural models per group.")
    if args.check:
        return
    folder = args.output
    manifest = folder / "config.json"
    if manifest.exists() and (not args.resume or json.loads(manifest.read_text()) != config):
        parser.error("Use a fresh output directory or --resume with unchanged settings and data")
    weights = folder / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    save_json(manifest, config)
    scores = []
    for group, root in groups.items():
        training, valid, test = datasets[group]
        mode = "raw" if group == "original_raw" else "aug"

        def record(name, _, predictions):
            run = f"{name}_{mode}"
            for split, ds, preds in [("valid", valid, predictions[:len(valid)]),
                                     ("test", test, predictions[len(valid):])]:
                metrics = summarize(ds.targets, preds, classes, title=f"{run} {split}")
                save_json(folder / f"{run}_{split}_metrics.json", metrics)
                plot_confusion_matrix(metrics["confusion_matrix"], classes, run,
                                      folder / f"{run}_{split}_confusion.png")

        classical_names = ["knn_pixels32_k31", "knn_ViT_k3", "logreg_ViT_C0.03"]
        if not args.resume or not all(
            (weights / f"{n}_{mode}.joblib").exists() and
            (folder / f"{n}_{mode}_test_confusion.png").exists() for n in classical_names
        ):
            set_seed(args.seed)
            classical(args, training, valid, weights, record, modes=(mode,), test=test)
        methods = dict.fromkeys(classical_names)
        methods.update({"ViT_linear": 0, "ViT_u2": 2, "ViT_u4": 4, "ViT_u6": 6, "ViT_u8": 8})
        for name, depth in methods.items():
            run = f"{name}_{mode}"
            val_file = folder / f"{run}_valid_metrics.json"
            test_file = folder / f"{run}_test_metrics.json"
            if depth is not None:
                checkpoint = weights / f"{run}_best.pth"
                reuse = args.resume and checkpoint.exists() and val_file.exists()
                if not reuse:
                    options = train.parse_args([])
                    options.data, options.model, options.unfreeze = str(root), "ViT", depth
                    options.tag = mode if depth else f"linear_{mode}"
                    options.aug = "strong" if mode == "aug" else "none"
                    options.num_workers = 0
                    options.results_dir, options.weights_dir = folder, weights
                    for key in vars(options).keys() & config.keys():
                        setattr(options, key, config[key])
                    best = train.run_training(options)
                    save_json(val_file, summarize(best["labels"], best["predictions"], classes, title=run))
                if not reuse or not test_file.exists():
                    run_evaluation(argparse.Namespace(checkpoint=checkpoint, device=args.device,
                                   data=str(root), split="test", num_workers=0,
                                   batch_size=args.batch_size, results_dir=folder))
            row = {"model": name, "group": group}
            for split, path in [("valid", val_file), ("test", test_file)]:
                metrics = json.loads(path.read_text())
                for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
                    row[f"{split}_{metric}"] = metrics[metric]
            scores.append(row)
            save_scores(folder, scores)
    print("Completed 16 runs:", folder / "comparison.csv")


if __name__ == "__main__":
    main()
