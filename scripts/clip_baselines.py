"""Evaluate frozen CLIP with text and few-shot image prototypes."""

import argparse
from pathlib import Path
from statistics import mean, stdev

import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import CLIPModel, CLIPTokenizerFast

from data_loader import FixedClassImageFolder, relative_paths
from metrics import save_json, summarize
from scripts.train_clip import clip_preprocess, encode_images, read_guideline
from utils import get_device


def measure(scores, labels):
    prediction = scores.argmax(dim=1)
    return {
        "accuracy": (prediction == labels).double().mean().item(),
        "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
        "macro_f1": float(f1_score(labels, prediction, average="macro", zero_division=0)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("CatEmotions"))
    parser.add_argument("--test", type=Path, help="Independent test directory containing class folders")
    parser.add_argument("--guideline", type=Path, default=Path("guideline.txt"))
    parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--output", type=Path, default=Path("results/clip/reproduced_baselines.json"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    device = get_device(args.device)
    roots = {split: args.data / split for split in ("train", "valid")}
    if args.test is not None:
        roots["test"] = args.test
    classes = sorted(p.name for p in roots["train"].iterdir() if p.is_dir() and not p.name.startswith("."))
    prompts = {
        "names": [f"A photo of a {name.lower()} cat." for name in classes],
        "guideline": read_guideline(args.guideline, classes),
    }
    model = CLIPModel.from_pretrained(args.model).to(device).eval()
    tokenizer = CLIPTokenizerFast.from_pretrained(args.model)
    text = {}
    with torch.no_grad():
        for mode, descriptions in prompts.items():
            tokens = tokenizer(descriptions, padding=True, return_tensors="pt").to(device)
            if tokens.input_ids.shape[1] > model.config.text_config.max_position_embeddings:
                parser.error(f"A {mode} prompt exceeds the CLIP text context.")
            pooled = model.text_model(**tokens).pooler_output
            text[mode] = F.normalize(model.text_projection(pooled), dim=-1).cpu()

    encoded = {}
    for split, root in roots.items():
        dataset = FixedClassImageFolder(str(root), classes, transform=clip_preprocess())
        print(f"Encoding {split}: {len(dataset)} images", flush=True)
        encoded[split] = encode_images(model, DataLoader(dataset, batch_size=16), device).tensors
        if split == "train":
            paths = relative_paths(dataset)
    images, labels = encoded.pop("train")
    indices = [torch.where(labels == i)[0] for i in range(len(classes))]
    if min(map(len, indices)) < 10:
        parser.error("Few-shot evaluation needs at least 10 training images in each class.")

    zero_shot = {}
    for mode, vectors in text.items():
        zero_shot[mode] = {
            split: summarize(targets, (features @ vectors.T).argmax(dim=1), classes, f"{mode} {split}")
            for split, (features, targets) in encoded.items()
        }

    runs = []
    for seed in range(10):
        generator = torch.Generator().manual_seed(seed)
        sampled = [group[torch.randperm(len(group), generator=generator)[:10]] for group in indices]
        for shots in (1, 5, 10):
            selected = [group[:shots] for group in sampled]
            prototypes = F.normalize(torch.stack([images[group].mean(dim=0) for group in selected]), dim=-1)
            support = {label: [paths[i] for i in group.tolist()] for label, group in zip(classes, selected)}
            for mode in ("images", *text):
                metrics = {}
                for split, (features, targets) in encoded.items():
                    scores = features @ prototypes.T
                    if mode in text:
                        scores = 0.5 * scores + 0.5 * (features @ text[mode].T)
                    metrics[split] = measure(scores, targets)
                runs.append({"seed": seed, "shots": shots, "mode": mode, "support": support, "metrics": metrics})

    summary = []
    for shots in (1, 5, 10):
        for mode in ("images", *text):
            group = [r["metrics"] for r in runs if r["shots"] == shots and r["mode"] == mode]
            splits = {}
            for split in encoded:
                splits[split] = {}
                for key in group[0][split]:
                    values = [r[split][key] for r in group]
                    splits[split][key] = {"mean": mean(values), "sd": stdev(values)}
            summary.append({"shots": shots, "mode": mode, **splits})
    save_json(args.output, {
        "model": args.model, "classes": classes, "prompts": prompts,
        "image_text_weights": [0.5, 0.5], "zero_shot": zero_shot,
        "few_shot_summary": summary, "few_shot_runs": runs,
    })
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
