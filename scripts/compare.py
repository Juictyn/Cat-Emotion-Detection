"""Compare models on the same split and test whether the differences are significant.

Input: the *_preds.csv files written by scripts.evaluate and scripts.frozen_features
(all on the same split, normally test). Output: a Markdown report with

- accuracy with a 95% bootstrap confidence interval, balanced accuracy, macro F1
- pairwise exact McNemar tests (paired: same images), with Holm correction
- optionally (--valence) accuracy after grouping the 7 emotions into
  positive / neutral / negative

Example:
  python -m scripts.compare results/knn-pixels32_test_preds.csv results/ResNet50_test_preds.csv \
      results/ViT_test_preds.csv results/ViT_u2_test_preds.csv --valence --out results/test_comparison.md

With many models, all-pairs testing plus Holm correction is conservative. For the
report, prefer a few planned comparisons, e.g. --reference ViT_u2 (final model
against each alternative).
"""

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score

VALENCE = {
    "happy": "positive",
    "normal": "neutral",
    "surprised": "neutral",
    "angry": "negative",
    "disgusted": "negative",
    "sad": "negative",
    "scared": "negative",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Compare prediction files with bootstrap CIs and McNemar tests")
    parser.add_argument("preds", nargs="+", type=Path, help="*_preds.csv files from the same split")
    parser.add_argument("--names", nargs="*", help="Display names (default: file names without _<split>_preds.csv)")
    parser.add_argument("--bootstrap", type=int, default=10000, help="Bootstrap resamples")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--reference", help="Only test this model against each other model (fewer tests, more power)")
    parser.add_argument("--valence", action="store_true", help="Also report positive/neutral/negative accuracy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results/comparison.md"))
    return parser.parse_args()


def default_name(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_preds"):
        stem = stem[: -len("_preds")]
    for split in ("_test", "_valid", "_val"):
        if stem.endswith(split):
            return stem[: -len(split)]
    return stem


def load(paths, names):
    frames = []
    for path, name in zip(paths, names):
        frame = pd.read_csv(path, usecols=["path", "label", "prediction"]).set_index("path")
        if frame.index.duplicated().any():
            raise ValueError(f"{path}: duplicate image paths")
        frames.append((name, frame))

    reference_name, reference = frames[0]
    for name, frame in frames[1:]:
        if set(frame.index) != set(reference.index):
            raise ValueError(f"{name} and {reference_name} were not evaluated on the same images")
        if not (frame.loc[reference.index, "label"] == reference["label"]).all():
            raise ValueError(f"{name} and {reference_name} disagree on ground-truth labels")

    labels = reference["label"].to_numpy()
    predictions = {name: frame.loc[reference.index, "prediction"].to_numpy() for name, frame in frames}
    return labels, predictions


def balanced_accuracy(labels, predictions):
    return float(np.mean([(predictions[labels == c] == c).mean() for c in np.unique(labels)]))


def bootstrap_ci(correct, resamples, alpha, rng):
    n = len(correct)
    means = correct[rng.integers(0, n, size=(resamples, n))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def mcnemar_exact(correct_a, correct_b):
    only_a = int(np.sum(correct_a & ~correct_b))
    only_b = int(np.sum(~correct_a & correct_b))
    if only_a + only_b == 0:
        return only_a, only_b, 1.0
    return only_a, only_b, float(binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue)


def holm(p_values):
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted


def to_valence(values):
    unknown = sorted({v for v in values if v.lower() not in VALENCE})
    if unknown:
        raise ValueError(f"No valence mapping for classes {unknown}; edit VALENCE in scripts/compare.py")
    return np.array([VALENCE[v.lower()] for v in values])


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def main():
    args = parse_args()
    names = args.names or [default_name(p) for p in args.preds]
    if len(names) != len(args.preds):
        raise ValueError("--names must have one name per prediction file")
    labels, predictions = load(args.preds, names)
    rng = np.random.default_rng(args.seed)
    n = len(labels)
    confidence = int(round(100 * (1 - args.alpha)))

    header = ["Model", "Accuracy", f"{confidence}% CI (bootstrap)", "Balanced acc.", "Macro F1"]
    if args.valence:
        header.append("Valence acc. (3-way)")
    rows = []
    correct = {}
    for name in names:
        pred = predictions[name]
        correct[name] = pred == labels
        low, high = bootstrap_ci(correct[name].astype(float), args.bootstrap, args.alpha, rng)
        row = [
            name,
            f"{correct[name].mean():.1%}",
            f"[{low:.1%}, {high:.1%}]",
            f"{balanced_accuracy(labels, pred):.1%}",
            f"{f1_score(labels, pred, average='macro', labels=np.unique(labels), zero_division=0):.3f}",
        ]
        if args.valence:
            row.append(f"{(to_valence(pred) == to_valence(labels)).mean():.1%}")
        rows.append(row)

    if args.reference:
        if args.reference not in names:
            raise ValueError(f"--reference {args.reference} is not one of {names}")
        pairs = [(args.reference, other) for other in names if other != args.reference]
    else:
        pairs = list(itertools.combinations(names, 2))
    tests = [mcnemar_exact(correct[a], correct[b]) for a, b in pairs]
    adjusted = holm(np.array([t[2] for t in tests])) if tests else []
    test_rows = []
    for (a, b), (only_a, only_b, p), p_holm in zip(pairs, tests, adjusted):
        verdict = "yes" if p_holm < args.alpha else "no"
        test_rows.append([f"{a} vs {b}", f"{correct[a].mean() - correct[b].mean():+.1%}", only_a, only_b,
                          f"{p:.4f}", f"{p_holm:.4f}", verdict])

    class_counts = pd.Series(labels).value_counts().sort_index()
    report = [
        f"# Model comparison ({n} images)",
        "",
        "Images per class: " + ", ".join(f"{c} {k}" for c, k in class_counts.items()),
        "",
        markdown_table(header, rows),
        "",
        f"## Pairwise exact McNemar tests (Holm-corrected, alpha = {args.alpha})",
        "",
        "`A only` = images only the first model got right; `B only` = images only the second model got right.",
        "",
        markdown_table(["Pair", "Acc. difference", "A only", "B only", "p", "p (Holm)", "Significant"], test_rows)
        if test_rows else "(need at least two models)",
        "",
    ]
    text = "\n".join(report)
    print(text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
