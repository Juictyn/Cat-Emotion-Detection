"""Collect validation results of all runs into one Markdown table (for the report).

Reads results/*_history.json (scripts.train) and results/*_val_sweep.csv
(scripts.frozen_features) and writes results/validation_summary.md.
"""

import argparse
import csv
import json
import re
import statistics
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Summarize validation results of all runs")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=None, help="Default: <results-dir>/validation_summary.md")
    return parser.parse_args()


def main():
    args = parse_args()
    rows = []
    groups = {}
    for path in sorted(args.results_dir.glob("*_history.json")):
        run = json.loads(path.read_text())
        a = run["args"]
        best = max(run["history"], key=lambda h: h["val_acc"])
        last5 = sum(h["val_acc"] for h in run["history"][-5:]) / len(run["history"][-5:])
        config = re.sub(r"_seed\d+$", "", run["run_name"])
        groups.setdefault(config, []).append((best["val_acc"], last5))
        settings = (f"unfreeze={a.get('unfreeze', '0')}, aug={a['aug']}, lr={a['lr']}, "
                    f"bb_lr_mult={a.get('backbone_lr_mult', '-')}, ls={a.get('label_smoothing', '0')}, "
                    f"class_w={a.get('class_weights', 'False')}, sched={a.get('scheduler', 'none')}, epochs={a['epochs']}")
        rows.append([run["run_name"], "end-to-end", settings, f"{run['trainable_parameters']:,}",
                     f"{best['val_acc']:.1%}", f"{best['val_balanced_acc']:.1%}", f"{last5:.1%}",
                     str(run["best_epoch"]), f"{run['train_minutes']:.1f}"])
    for path in sorted(args.results_dir.glob("*_val_sweep.csv")):
        with path.open() as handle:
            sweep = list(csv.DictReader(handle))
        best = max(sweep, key=lambda r: (float(r["val_acc"]), float(r["val_balanced_acc"])))
        params = ", ".join(f"{k}={v}" for k, v in best.items() if k not in ("val_acc", "val_balanced_acc"))
        rows.append([path.name[: -len("_val_sweep.csv")], "fixed features", params, "-",
                     f"{float(best['val_acc']):.1%}", f"{float(best['val_balanced_acc']):.1%}", "-", "-", "-"])

    rows.sort(key=lambda r: float(r[4].rstrip("%")), reverse=True)
    header = ["Run", "Type", "Selected settings", "Trainable params", "Val acc. (best epoch)", "Val balanced acc.",
              "Val acc. (mean of last 5 epochs)", "Best epoch", "Train min"]
    lines = ["# Validation results (model selection)", "",
             "Validation accuracy was used to pick hyperparameters and epochs, so it is optimistic; "
             "report final numbers on the test set.", "",
             "| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]

    def mean_std(values):
        mean = statistics.mean(values)
        return f"{mean:.1%} ± {statistics.stdev(values):.1%}" if len(values) > 1 else f"{mean:.1%}"

    seeded = {config: runs for config, runs in groups.items() if len(runs) > 1}
    if seeded:
        lines += ["", "## Across random seeds (end-to-end runs)", "",
                  "Mean ± standard deviation over training seeds.", "",
                  "| Config | Seeds | Val acc. (best epoch) | Val acc. (mean of last 5 epochs) |", "|---|---|---|---|"]
        for config, runs in sorted(seeded.items(), key=lambda item: -statistics.mean(r[1] for r in item[1])):
            lines.append(f"| {config} | {len(runs)} | {mean_std([r[0] for r in runs])} | {mean_std([r[1] for r in runs])} |")
    text = "\n".join(lines) + "\n"
    out = args.out or args.results_dir / "validation_summary.md"
    out.write_text(text, encoding="utf-8")
    print(text)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
