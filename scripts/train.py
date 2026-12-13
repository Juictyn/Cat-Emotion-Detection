"""Train a registered model and save its best validation checkpoint."""
import argparse
from pathlib import Path
import torch
import torch.nn as nn
from torch.optim import AdamW

from data_loader import AUGMENTATION_MODES, create_dataloaders
from metrics import evaluate
from models import MODEL_BUILDERS, build_model


def parse_args():
    parser = argparse.ArgumentParser(description="Cat emotions classification training script")
    parser.add_argument("--data", type=str, default="./dataset", help="Dataset root directory")
    parser.add_argument(
        "--aug", type=str, default="strong", choices=AUGMENTATION_MODES,
        help="Training augmentation: strong enables the pipeline; none disables it (default: strong)",
    )
    parser.add_argument("--model", type=str, default="ViT", choices=MODEL_BUILDERS, help="Model to train (default: ViT)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs")
    parser.add_argument("--img-size", type=int, default=224, help="Input image size")
    parser.add_argument("--num-workers", type=int, default=2, help="Number of DataLoader worker processes")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"), help="Directory for the best validation checkpoint")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    return args


def run_training(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | Model: {args.model} | Aug: {args.aug} | LR: {args.lr}")

    train_loader, val_loader, class_names = create_dataloaders(
        data_dir=args.data,
        aug_mode=args.aug,
        batch_size=args.batch_size,
        img_size=args.img_size,
        num_workers=args.num_workers,
    )
    print(f"Classes ({len(class_names)}): {class_names}")

    model = build_model(args.model, num_classes=len(class_names), img_size=args.img_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    weights_dir = Path(args.weights_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = weights_dir / f"{args.model}_best.pth"
    best_val_acc = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.model == "ViT":
            # Keep the frozen encoder in evaluation mode during linear probing.
            model.eval()
            model.heads.train()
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

        avg_train_loss = train_loss / max(1, train_total)
        train_acc = train_correct / max(1, train_total)
        val_metrics = evaluate(model, val_loader, criterion, device)
        val_loss, val_acc = val_metrics["loss"], val_metrics["accuracy"]

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "model_name": args.model,
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "img_size": args.img_size,
                    "aug_mode": args.aug,
                    "epoch": epoch,
                    "val_accuracy": val_acc,
                },
                checkpoint_path,
            )

        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] "
            f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_acc:.1%} | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.1%}"
        )

    print(f"Best validation accuracy: {best_val_acc:.1%} | Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    args = parse_args()
    run_training(args)
