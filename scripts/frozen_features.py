"""KNN or logistic regression on fixed features (raw pixels or a frozen pretrained backbone).

Hyperparameters are chosen on the validation split, then the chosen model is
evaluated on valid and, if <data>/test exists, on test.

Examples:
  python -m scripts.frozen_features --data ./CatEmotions --features pixels --classifier knn      # proposal baseline
  python -m scripts.frozen_features --data ./CatEmotions --features ResNet50 --classifier knn
  python -m scripts.frozen_features --data ./CatEmotions --features ViT --classifier logreg

Writes, under --results-dir (run name = <classifier>-<features>):
  <run>_val_sweep.csv / .png     validation accuracy for every hyperparameter setting
  <run>_<split>_preds.csv        one row per image (input for scripts.compare)
  <run>_<split>_metrics.json     summary metrics
  <run>_<split>_confusion.png    confusion matrix
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, normalize

from features import feature_name, load_features, train_class_names
from metrics import plot_confusion_matrix, save_json, save_predictions, summarize
from models import MODEL_BUILDERS
from utils import get_device, set_seed


def parse_args():
    parser = argparse.ArgumentParser(description="Classical classifiers on fixed image features")
    parser.add_argument("--data", default="./dataset", help="Dataset root with train/, valid/ and optionally test/")
    parser.add_argument("--features", default="pixels", choices=["pixels", *MODEL_BUILDERS],
                        help="Raw pixels or a frozen pretrained backbone")
    parser.add_argument("--classifier", default="knn", choices=["knn", "logreg"])
    parser.add_argument("--pixel-size", type=int, default=32, help="Side length of the resized image for pixel features")
    parser.add_argument("--k-values", default="1,3,5,7,9,11,15,21,31", help="KNN: comma-separated k values to try")
    parser.add_argument("--c-values", default="0.0001,0.0003,0.001,0.003,0.01,0.03,0.1,0.3,1,3,10",
                        help="Logistic regression: comma-separated inverse regularization strengths to try")
    parser.add_argument("--cache-dir", type=Path, default=Path("features_cache"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or mps (feature extraction only)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def preprocess(args, X_train, others):
    """KNN on deep features uses cosine similarity (L2-normalized); everything else is standardized."""
    if args.classifier == "knn" and args.features != "pixels":
        return normalize(X_train), [normalize(X) if X is not None else None for X in others]
    scaler = StandardScaler().fit(X_train)
    return scaler.transform(X_train), [scaler.transform(X) if X is not None else None for X in others]


def candidates(args):
    if args.classifier == "knn":
        for weights in ("uniform", "distance"):
            for k in (int(v) for v in args.k_values.split(",")):
                yield {"k": k, "weights": weights}, KNeighborsClassifier(n_neighbors=k, weights=weights)
    else:
        for class_weight in (None, "balanced"):
            for c in (float(v) for v in args.c_values.split(",")):
                yield (
                    {"C": c, "class_weight": class_weight or "none"},
                    LogisticRegression(C=c, class_weight=class_weight, max_iter=5000, random_state=args.seed),
                )


def full_probabilities(classifier, X, num_classes):
    probabilities = np.zeros((len(X), num_classes))
    probabilities[:, classifier.classes_] = classifier.predict_proba(X)
    return probabilities


def plot_sweep(rows, args, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_key, group_key = ("k", "weights") if args.classifier == "knn" else ("C", "class_weight")
    fig, ax = plt.subplots(figsize=(6, 4))
    for group in dict.fromkeys(row[group_key] for row in rows):
        points = [row for row in rows if row[group_key] == group]
        ax.plot([p[x_key] for p in points], [p["val_acc"] for p in points], marker="o", label=f"{group_key}={group}")
    if args.classifier == "logreg":
        ax.set_xscale("log")
    ax.set_xlabel(x_key)
    ax.set_ylabel("Validation accuracy")
    ax.set_title(f"{args.classifier} on {feature_name(args.features, args.pixel_size)} features")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"Saved sweep plot: {path}")


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)
    class_names = train_class_names(args.data)
    num_classes = len(class_names)
    run = f"{args.classifier}-{feature_name(args.features, args.pixel_size)}"
    results_dir = Path(args.results_dir)
    print(f"Run: {run} | Classes ({num_classes}): {class_names}")

    def load(split):
        return load_features(args.data, split, class_names, args.features, args.cache_dir, device,
                             args.pixel_size, args.batch_size, args.num_workers)

    train, valid, test = load("train"), load("valid"), load("test")
    if train is None or valid is None:
        raise FileNotFoundError("Need <data>/train and <data>/valid")
    X_train, (X_valid, X_test) = preprocess(args, train[0], [valid[0], test[0] if test else None])
    y_train, y_valid = train[1], valid[1]
    print(f"Feature dimension: {X_train.shape[1]} | train {len(y_train)} | valid {len(y_valid)} | test {len(test[1]) if test else 0}")

    # Hyperparameter sweep on the validation split.
    rows = []
    best = None
    for params, classifier in candidates(args):
        classifier.fit(X_train, y_train)
        predictions = classifier.predict(X_valid)
        val_acc = float((predictions == y_valid).mean())
        val_bal = float(balanced_accuracy_score(y_valid, predictions))
        rows.append({**params, "val_acc": val_acc, "val_balanced_acc": val_bal})
        print(f"  {params}: val acc {val_acc:.1%}, balanced {val_bal:.1%}")
        if best is None or (val_acc, val_bal) > (best[0], best[1]):
            best = (val_acc, val_bal, params, classifier)

    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / f"{run}_val_sweep.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_sweep(rows, args, results_dir / f"{run}_val_sweep.png")

    _, _, best_params, classifier = best
    print(f"\nSelected on validation: {best_params}")
    swept = [row["k" if args.classifier == "knn" else "C"] for row in rows]
    chosen = best_params["k" if args.classifier == "knn" else "C"]
    if chosen in (min(swept), max(swept)):
        print("Note: the selected value is at the edge of the grid; consider extending --k-values / --c-values.")

    for split, data, X in (("valid", valid, X_valid), ("test", test, X_test)):
        if data is None:
            print(f"\nNo {split}/ folder: skipping {split} evaluation")
            continue
        _, y, paths = data
        predictions = classifier.predict(X)
        summary = summarize(y, predictions, class_names, title=f"{run} on {split}")
        prefix = results_dir / f"{run}_{split}"
        save_predictions(prefix.with_name(prefix.name + "_preds.csv"), paths, y, predictions, class_names,
                         full_probabilities(classifier, X, num_classes))
        save_json(prefix.with_name(prefix.name + "_metrics.json"),
                  {"run_name": run, "split": split, "selected_params": best_params, **summary})
        plot_confusion_matrix(summary["confusion_matrix"], class_names, f"{run} ({split})",
                              prefix.with_name(prefix.name + "_confusion.png"))


if __name__ == "__main__":
    main()
