"""Predict the emotion of one or more cat photos with a trained checkpoint (application demo).

Examples:
  python -m scripts.predict --checkpoint weights/ViT_u2_best.pth my_cat.jpg
  python -m scripts.predict --checkpoint weights/ViT_u2_best.pth photos/ --figure-dir results/demo
"""

import argparse
from pathlib import Path

import torch
from PIL import Image

from data_loader import get_transforms
from models import load_checkpoint
from utils import get_device

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    parser = argparse.ArgumentParser(description="Predict cat emotions for images")
    parser.add_argument("images", nargs="+", type=Path, help="Image files or folders")
    parser.add_argument("--checkpoint", type=Path, default=Path("weights/ViT_best.pth"))
    parser.add_argument("--top", type=int, default=3, help="How many classes to print per image")
    parser.add_argument("--figure-dir", type=Path, help="Save a picture + probability chart per image here")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def collect(paths):
    for path in paths:
        if path.is_dir():
            yield from sorted(p for p in path.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
        else:
            yield path


def save_figure(image, probabilities, class_names, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = sorted(range(len(class_names)), key=lambda i: probabilities[i])
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 1.2]})
    left.imshow(image)
    left.axis("off")
    best = order[-1]
    left.set_title(f"Prediction: {class_names[best]} ({probabilities[best]:.0%})")
    right.barh([class_names[i] for i in order], [probabilities[i] for i in order], color="#4C72B0")
    right.set_xlim(0, 1)
    right.set_xlabel("Probability")
    right.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


@torch.no_grad()
def main():
    args = parse_args()
    device = get_device(args.device)
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    class_names = checkpoint["class_names"]
    _, transform = get_transforms(aug_mode="none", img_size=checkpoint["img_size"])

    for path in collect(args.images):
        with Image.open(path) as raw:
            image = raw.convert("RGB")
        probabilities = model(transform(image).unsqueeze(0).to(device)).softmax(dim=1)[0].cpu().tolist()
        ranked = sorted(zip(class_names, probabilities), key=lambda item: item[1], reverse=True)
        print(f"{path}: " + ", ".join(f"{name} {p:.1%}" for name, p in ranked[: args.top]))
        if args.figure_dir:
            save_figure(image, probabilities, class_names, args.figure_dir / f"{path.stem}_prediction.png")


if __name__ == "__main__":
    main()
