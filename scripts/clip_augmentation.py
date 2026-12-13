"""Compare CLIP training/support augmentation and zero-shot test-time flips."""

import argparse
import copy
import json
from pathlib import Path
from statistics import mean, stdev

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from transformers import CLIPModel, CLIPTokenizerFast

from data_loader import FixedClassImageFolder, relative_paths
from metrics import save_json
from scripts.clip_baselines import measure
from scripts.train_clip import ImageAdapter, clip_preprocess, encode_images, read_guideline
from utils import get_device, set_seed


def supervised(views, labels, splits, text, scale, classes):
    set_seed(42)
    adapter = ImageAdapter(text, scale)
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=1e-3)
    view_rng = torch.Generator().manual_seed(42)
    loader = DataLoader(TensorDataset(torch.arange(len(labels)), labels),
                        batch_size=16, shuffle=True)
    best_acc = -1.0
    history = []
    for epoch in range(1, 21):
        for indices, targets in loader:
            chosen = torch.randint(len(views), (len(indices),), generator=view_rng)
            optimizer.zero_grad()
            loss = F.cross_entropy(adapter(views[chosen, indices]), targets)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            features, targets = splits["valid"]
            valid = measure(adapter(features), targets)
            history.append(valid["accuracy"])
            if valid["accuracy"] > best_acc:
                best_acc, best_epoch = valid["accuracy"], epoch
                best_state = copy.deepcopy(adapter.state_dict())
    adapter.load_state_dict(best_state)
    with torch.no_grad():
        results = {}
        for split, (features, targets) in splits.items():
            scores = adapter(features)
            predicted = scores.argmax(dim=1)
            results[split] = measure(scores, targets)
            results[split]["confusion_matrix"] = [
                torch.bincount(predicted[targets == i], minlength=len(classes)).tolist()
                for i in range(len(classes))
            ]
    return {"best_epoch": best_epoch, "history": history, **results}, best_state


def few_shot(support_runs, indices, classes, views, splits, text):
    runs = []
    averaged = views.mean(dim=0)
    for run in support_runs:
        selected = [[indices[p] for p in run["support"][label]] for label in classes]
        prototypes = F.normalize(torch.stack([averaged[group].mean(dim=0) for group in selected]), dim=-1)
        for prompt in ("images", *text):
            scores = {}
            for split, (features, targets) in splits.items():
                similarity = features @ prototypes.T
                if prompt in text:
                    similarity = 0.5 * (similarity + features @ text[prompt].T)
                scores[split] = measure(similarity, targets)
            runs.append({"shots": run["shots"], "seed": run["seed"], "prompt": prompt, **scores})
    summary = []
    for shots in (1, 5, 10):
        for prompt in ("images", *text):
            group = [r for r in runs if r["shots"] == shots and r["prompt"] == prompt]
            splits_summary = {}
            for split in splits:
                splits_summary[split] = {}
                for key in group[0][split]:
                    values = [r[split][key] for r in group]
                    splits_summary[split][key] = {"mean": mean(values), "sd": stdev(values)}
            summary.append({"shots": shots, "prompt": prompt, **splits_summary})
    return {"summary": summary, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("CatEmotions"))
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--guideline", type=Path, default=Path("guideline.txt"))
    parser.add_argument("--support", type=Path, default=Path("results/clip/clip_fewshot_prototypes.json"))
    parser.add_argument("--output", type=Path, default=Path("results/clip/clip_augmentation.json"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--augmentation", choices=("mild", "strong"), default="mild")
    parser.add_argument("--supervised-only", action="store_true", help="Train the augmented adapters without baseline runs")
    args = parser.parse_args()

    set_seed(42)
    device = get_device(args.device)
    support = None if args.supervised_only else json.loads(args.support.read_text(encoding="utf-8"))
    if support is None:
        classes = sorted(p.name for p in (args.data / "train").iterdir()
                         if p.is_dir() and not p.name.startswith("."))
    else:
        classes = support.get("class_names") or sorted(support["runs"][0]["support"])
    prompts = {"names": [f"A photo of a {name.lower()} cat." for name in classes],
               "guideline": read_guideline(args.guideline, classes)}
    clip = CLIPModel.from_pretrained(args.model).to(device).eval()
    tokenizer = CLIPTokenizerFast.from_pretrained(args.model)
    text = {}
    with torch.no_grad():
        for mode, descriptions in prompts.items():
            tokens = tokenizer(descriptions, padding=True, return_tensors="pt").to(device)
            if tokens.input_ids.shape[1] > clip.config.text_config.max_position_embeddings:
                parser.error(f"A {mode} description exceeds the CLIP text context.")
            pooled = clip.text_model(**tokens).pooler_output
            text[mode] = F.normalize(clip.text_projection(pooled), dim=-1).cpu()
        scale = clip.logit_scale.exp().cpu()

    preprocess = clip_preprocess()
    augmented = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.85, 1.0), interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10, interpolation=InterpolationMode.BILINEAR),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.12),
        *preprocess.transforms[-2:],
    ])

    if args.augmentation == "strong":
        # Match the published CLIP experiments after the shared ViT pipeline changed.
        augmented = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            *preprocess.transforms[-2:],
        ])

    def encode(root, transform):
        dataset = FixedClassImageFolder(str(root), classes, transform=transform)
        print(f"Encoding {root.name}: {len(dataset)} images", flush=True)
        features, labels = encode_images(clip, DataLoader(dataset, batch_size=16), device).tensors
        return features, labels, relative_paths(dataset)

    train, labels, paths = encode(args.data / "train", preprocess)
    views = [train]
    for _ in range(2):
        transformed, transformed_labels, transformed_paths = encode(args.data / "train", augmented)
        assert torch.equal(labels, transformed_labels) and paths == transformed_paths
        views.append(transformed)
    views = torch.stack(views)
    splits, flipped = {}, {}
    for split, root in {"valid": args.data / "valid", "test": args.test}.items():
        base, targets, ordered = encode(root, preprocess)
        splits[split] = (base, targets)
        if args.supervised_only:
            continue
        mirror, mirror_targets, mirror_order = encode(
            root, transforms.Compose([transforms.RandomHorizontalFlip(p=1), preprocess]))
        assert torch.equal(targets, mirror_targets) and ordered == mirror_order
        flipped[split] = mirror

    zero_shot = {}
    for mode, vectors in text.items() if not args.supervised_only else ():
        zero_shot[mode] = {
            split: {
                "original": measure(features @ vectors.T, targets),
                "flip_tta": measure(0.5 * ((features + flipped[split]) @ vectors.T), targets),
            }
            for split, (features, targets) in splits.items()
        }

    supervised_results = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for mode, vectors in text.items():
        supervised_results[mode] = {}
        if not args.supervised_only:
            control, _ = supervised(views[:1], labels, splits, vectors, scale, classes)
            supervised_results[mode]["original"] = control
        treatment, state = supervised(views, labels, splits, vectors, scale, classes)
        supervised_results[mode]["augmented"] = treatment
        print(f"{mode}: epoch {treatment['best_epoch']}, validation "
              f"{treatment['valid']['accuracy']:.1%}, test {treatment['test']['accuracy']:.1%}", flush=True)
        suffix = "augmented" if args.augmentation == "mild" else "strong"
        checkpoint = args.output.with_name(f"clip_{mode}_{suffix}_seed42.pth")
        torch.save({"adapter_state_dict": state, "model_id": args.model,
                    "class_names": classes, "best_epoch": treatment["best_epoch"],
                    "descriptions": prompts[mode]}, checkpoint)

    indices = {path: i for i, path in enumerate(paths)}
    save_json(args.output, {
        "model_id": args.model, "class_names": classes, "prompts": prompts,
        "augmentation": args.augmentation, "train_views": 3,
        "examples_per_split": {"train": len(labels), **{k: len(y) for k, (_, y) in splits.items()}},
        "supervised": supervised_results, "zero_shot": zero_shot,
        "few_shot": None if args.supervised_only else {
            "original": few_shot(support["runs"], indices, classes, views[:1], splits, text),
            "augmented": few_shot(support["runs"], indices, classes, views, splits, text),
        },
    })
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
