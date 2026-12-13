"""Train a registered model and save its best validation checkpoint."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from data_loader import AUGMENTATION_MODES, create_dataloaders
from metrics import evaluate, plot_history, save_json
from models import MODEL_BUILDERS, build_model, count_parameters, parameter_groups, set_train_mode
from utils import get_device, set_seed


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Cat emotions classification training script")
    parser.add_argument("--data", type=str, default="./dataset", help="Dataset root directory")
    parser.add_argument(
        "--aug", type=str, default="strong", choices=AUGMENTATION_MODES,
        help="Training augmentation: strong enables the pipeline; none disables it (default: strong)",
    )
    parser.add_argument("--model", type=str, default="ViT", choices=MODEL_BUILDERS, help="Model to train (default: ViT)")
    parser.add_argument("--unfreeze", type=int, default=0,
                        help="0 = linear probe (frozen backbone). N = also fine-tune the last N ViT blocks / CNN stages")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate of the new classification head")
    parser.add_argument("--backbone-lr-mult", type=float, default=0.1,
                        help="Unfrozen backbone layers use lr * this value (only matters with --unfreeze > 0)")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="AdamW weight decay")
    parser.add_argument("--label-smoothing", type=float, default=0.0, help="Cross-entropy label smoothing")
    parser.add_argument("--class-weights", action="store_true",
                        help="Weight the loss by inverse class frequency (counters class imbalance)")
    parser.add_argument("--scheduler", type=str, default="none", choices=["none", "cosine"], help="Learning-rate schedule")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--img-size", type=int, default=224, help="Input image size")
    parser.add_argument("--num-workers", type=int, default=2, help="Number of DataLoader worker processes")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda or mps")
    parser.add_argument("--tag", type=str, default="", help="Suffix for the run name, e.g. ls01 or seed1")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"), help="Directory for the best validation checkpoint")
    parser.add_argument("--results-dir", type=Path, default=Path("results"), help="Directory for training curves and logs")
    parser.add_argument("--patience", type=int, default=0, help="Stop after N epochs without validation loss improvement (0 disables)")
    parser.add_argument("--head-dropout", type=float, default=0.0)
    args = parser.parse_args(argv)
    if args.patience < 0 or not 0 <= args.head_dropout < 1:
        parser.error("Invalid patience or head dropout")
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    return args


def run_name(args) -> str:
    name = args.model
    if args.unfreeze:
        name += f"_u{args.unfreeze}"
    if args.tag:
        name += f"_{args.tag}"
    return name


def run_training(args):
    set_seed(args.seed)
    device = get_device(args.device)
    name = run_name(args)
    print(f"Run: {name} | Device: {device} | Model: {args.model} | Unfreeze: {args.unfreeze} | Aug: {args.aug} | LR: {args.lr}")

    train_loader, val_loader, class_names = create_dataloaders(
        data_dir=args.data,
        aug_mode=args.aug,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
    )
    print(f"Classes ({len(class_names)}): {class_names}")
    print(f"Train images: {len(train_loader.dataset)} | Validation images: {len(val_loader.dataset)}")

    model = build_model(
        args.model, num_classes=len(class_names), img_size=args.img_size, unfreeze=args.unfreeze
    ).to(device)
    if args.head_dropout:
        # Preserve checkpoint keys and the optimizer's head parameter group.
        def drop_features(head, inputs):
            return nn.functional.dropout(inputs[0], p=args.head_dropout, training=head.training)

        model.get_submodule(model.head_path).register_forward_pre_hook(drop_features)
    trainable, total = count_parameters(model)
    print(f"Trainable parameters: {trainable:,} of {total:,}")

    weight = None
    if args.class_weights:
        counts = np.bincount(train_loader.dataset.targets, minlength=len(class_names)).astype(float)
        weight = torch.tensor(counts.sum() / (len(class_names) * np.maximum(counts, 1)), dtype=torch.float32, device=device)
        print("Class weights:", {n: round(w, 2) for n, w in zip(class_names, weight.tolist())})
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)
    # Validation loss stays unweighted so runs are comparable.
    eval_criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(parameter_groups(model, args.lr, args.backbone_lr_mult), weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs) if args.scheduler == "cosine" else None

    weights_dir = Path(args.weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = weights_dir / f"{name}_best.pth"
    best_val_acc = -1.0
    best_epoch = 0
    lowest_loss = float("inf")
    stale = 0
    history = []
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        # Frozen parts (including BatchNorm statistics) stay in eval mode.
        set_train_mode(model)
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += labels.size(0)

        if scheduler is not None:
            scheduler.step()

        avg_train_loss = train_loss / max(1, train_total)
        train_acc = train_correct / max(1, train_total)
        val_metrics = evaluate(model, val_loader, eval_criterion, device)
        val_loss, val_acc = val_metrics["loss"], val_metrics["accuracy"]
        history.append({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_balanced_acc": val_metrics["balanced_accuracy"],
        })

        if val_acc > best_val_acc:
            best_metrics = val_metrics
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "model_name": args.model,
                    "run_name": name,
                    "unfreeze": args.unfreeze,
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "img_size": args.img_size,
                    "aug_mode": args.aug,
                    "epoch": epoch,
                    "val_accuracy": val_acc,
                    "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                    "args": {k: str(v) for k, v in vars(args).items()},
                },
                checkpoint_path,
            )

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] "
            f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.1%} | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.1%}, Val Bal Acc: {val_metrics['balanced_accuracy']:.1%}"
        )

        if val_loss < lowest_loss:
            lowest_loss = val_loss
            stale = 0
        else:
            stale += 1
        if args.patience and stale >= args.patience:
            print(f"Early stopping at epoch {epoch}, lowest validation loss {lowest_loss:.4f}")
            break

    minutes = (time.time() - start) / 60
    print(f"Best validation accuracy: {best_val_acc:.1%} (epoch {best_epoch}) | Checkpoint: {checkpoint_path} | {minutes:.1f} min")

    results_dir = Path(args.results_dir)
    save_json(results_dir / f"{name}_history.json", {
        "run_name": name,
        "args": {k: str(v) for k, v in vars(args).items()},
        "trainable_parameters": trainable,
        "best_val_accuracy": best_val_acc,
        "best_epoch": best_epoch,
        "train_minutes": minutes,
        "history": history,
    })
    plot_history(history, f"{name}: training and validation", results_dir / f"{name}_training.png")
    return best_metrics


if __name__ == "__main__":
    args = parse_args()
    run_training(args)
