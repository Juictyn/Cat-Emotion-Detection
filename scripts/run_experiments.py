"""Full experiment plan, works on Windows, macOS and Linux.

Run from the project root:
  python -m scripts.run_experiments --data ./CatEmotions
  python -m scripts.run_experiments --data ./CatEmotions --phases 1            # CPU-friendly part only
  python -m scripts.run_experiments --data ./CatEmotions --skip-existing       # resume, or add test results later

When the self-collected test/ folder arrives, rerun with --skip-existing: trained
networks are not retrained, only evaluated on test (classical runs repeat, which
takes seconds because features are cached).

Phase 1  fixed features + KNN / logistic regression (fast, CPU is fine)
Phase 2  end-to-end training (GPU or Apple MPS recommended)
Phase 3  validation summary table and, if <data>/test exists, significance tests on test

Every run's console output is also saved to results/logs/<run>.log.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (run name, features, classifier)
CLASSICAL = [
    ("knn-pixels32", "pixels", "knn"),          # proposal baseline: KNN on raw pixels
    ("knn-ResNet50", "ResNet50", "knn"),        # same classifier, pretrained features
    ("knn-ViT", "ViT", "knn"),
    ("logreg-ResNet50", "ResNet50", "logreg"),  # linear probes with a tuned regularization strength
    ("logreg-ConvNeXt-T", "ConvNeXt-T", "logreg"),
    ("logreg-ViT", "ViT", "logreg"),
]

FINETUNE = "--lr 5e-4 --backbone-lr-mult 0.05 --scheduler cosine --label-smoothing 0.1 --epochs 20"
CNN_FINETUNE = "--lr 1e-3 --backbone-lr-mult 0.1 --scheduler cosine --label-smoothing 0.1 --epochs 20"

# (run name, scripts.train arguments). The run name must match scripts.train's naming.
END_TO_END = [
    # Linear probes: effect of augmentation
    ("ViT_noaug", "--model ViT --aug none --lr 5e-4 --epochs 30 --batch-size 8 --tag noaug"),
    ("ViT", "--model ViT --aug strong --lr 5e-4 --epochs 30 --batch-size 8"),
    # Partial fine-tuning: effect of how many blocks / stages are unfrozen, and of the backbone
    ("ViT_u2", f"--model ViT --unfreeze 2 {FINETUNE}"),
    ("ViT_u4", f"--model ViT --unfreeze 4 {FINETUNE}"),
    ("ViT_u6", f"--model ViT --unfreeze 6 {FINETUNE}"),
    ("ViT_u8", f"--model ViT --unfreeze 8 {FINETUNE}"),
    ("ResNet50_u1", f"--model ResNet50 --unfreeze 1 {CNN_FINETUNE}"),
    ("ConvNeXt-T_u1", f"--model ConvNeXt-T --unfreeze 1 {CNN_FINETUNE}"),
    # Class imbalance: ViT_u2 with a class-weighted loss
    ("ViT_u2_cw", f"--model ViT --unfreeze 2 {FINETUNE} --class-weights --tag cw"),
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run all experiments")
    parser.add_argument("--data", default="./CatEmotions", help="Dataset root with train/, valid/ and optionally test/")
    parser.add_argument("--phases", nargs="+", type=int, default=[1, 2, 3], choices=[1, 2, 3])
    parser.add_argument("--only", nargs="+", help="Run only these run names, e.g. --only ViT_u2 knn-pixels32")
    parser.add_argument("--skip-existing", action="store_true", help="Skip runs whose results already exist")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--device", default="auto", help="Passed to every script: auto, cpu, cuda or mps")
    parser.add_argument("--batch-size", type=int, help="Override the batch size of every end-to-end run (e.g. 8 if GPU memory runs out)")
    parser.add_argument("--epochs", type=int, help="Override the epochs of every end-to-end run (e.g. 1 for a quick smoke test)")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seeds", nargs="+", type=int,
                        help="Phase 2: also train every selected run with these extra seeds (run names get _seed<N>)")
    return parser.parse_args()


def with_seeds(runs, seeds):
    """Add a copy of each run per extra seed; scripts.train names it <run>_seed<N>."""
    expanded = []
    for name, arguments in runs:
        expanded.append((name, arguments))
        for seed in seeds or []:
            parts = arguments.split()
            if "--tag" in parts:
                index = parts.index("--tag")
                parts[index + 1] = f"{parts[index + 1]}_seed{seed}"
            else:
                parts += ["--tag", f"seed{seed}"]
            expanded.append((f"{name}_seed{seed}", " ".join(parts + ["--seed", str(seed)])))
    return expanded


def replace_option(arguments, option, value):
    if option in arguments:
        index = arguments.index(option)
        arguments[index + 1] = str(value)
    else:
        arguments += [option, str(value)]
    return arguments


def run(name, module, arguments, log_dir):
    command = [sys.executable, "-u", "-m", module, *arguments]
    print(f"\n{'=' * 70}\n[{name}] {' '.join(command[1:])}\n{'=' * 70}", flush=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with (log_dir / f"{name}.log").open("a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(command)}\n")
        # Child processes print UTF-8 so symbols such as ± survive the pipe on Windows.
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace",
                                   env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        code = process.wait()
    print(f"[{name}] {'finished' if code == 0 else f'FAILED (exit {code})'} in {(time.time() - start) / 60:.1f} min", flush=True)
    return code == 0


def main():
    args = parse_args()
    data = str(Path(args.data).resolve())
    results = ROOT / args.results_dir
    logs = results / "logs"
    has_test = (Path(data) / "test").is_dir()
    selected = set(args.only) if args.only else None
    failed = []

    def wanted(name):
        return selected is None or name in selected

    if 1 in args.phases:
        for name, features, classifier in CLASSICAL:
            if not wanted(name):
                continue
            done = (results / f"{name}_val_sweep.csv").exists()
            if has_test:
                done = done and (results / f"{name}_test_preds.csv").exists()
            if args.skip_existing and done:
                print(f"[{name}] already done, skipping")
                continue
            ok = run(name, "scripts.frozen_features", [
                "--data", data, "--features", features, "--classifier", classifier,
                "--results-dir", str(results), "--device", args.device, "--num-workers", str(args.num_workers),
            ], logs)
            if not ok:
                failed.append(name)

    if 2 in args.phases:
        runs = [(n, a) for n, a in END_TO_END if wanted(n)]
        for name, train_arguments in with_seeds(runs, args.seeds):
            arguments = train_arguments.split()
            if args.batch_size:
                replace_option(arguments, "--batch-size", args.batch_size)
            if args.epochs:
                replace_option(arguments, "--epochs", args.epochs)
            checkpoint = ROOT / "weights" / f"{name}_best.pth"
            done = (results / f"{name}_history.json").exists() and checkpoint.exists()
            if args.skip_existing and done:
                print(f"[{name}] already trained, skipping training")
            else:
                ok = run(name, "scripts.train", [
                    "--data", data, "--results-dir", str(results), "--device", args.device,
                    "--num-workers", str(args.num_workers), *arguments,
                ], logs)
                if not ok:
                    failed.append(name)
                    continue
            if has_test:
                preds = results / f"{name}_test_preds.csv"
                if not (args.skip_existing and preds.exists()):
                    if not run(f"{name}_eval", "scripts.evaluate", [
                        "--data", data, "--checkpoint", str(checkpoint), "--results-dir", str(results),
                        "--device", args.device, "--num-workers", str(args.num_workers),
                    ], logs):
                        failed.append(f"{name}_eval")

    if 3 in args.phases:
        run("summary", "scripts.summarize_runs", ["--results-dir", str(results)], logs)
        names = [n for n, *_ in CLASSICAL] + [n for n, _ in END_TO_END]
        existing = [str(results / f"{n}_test_preds.csv") for n in names
                    if wanted(n) and (results / f"{n}_test_preds.csv").exists()]
        if has_test and len(existing) >= 2:
            run("compare", "scripts.compare", [*existing, "--valence", "--out", str(results / "test_comparison.md")], logs)
        elif not has_test:
            print(f"\nNo test/ folder in {data}: skipped test evaluation and significance tests.")

    print("\nAll done." if not failed else f"\nFinished with failures: {failed} (see {logs})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
