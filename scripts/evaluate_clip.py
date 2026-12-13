"""Evaluate a trained CLIP image adapter on an independent labeled folder."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from transformers import CLIPModel

from data_loader import FixedClassImageFolder, relative_paths
from metrics import evaluate, save_json, save_predictions, summarize
from scripts.train_clip import ImageAdapter, clip_preprocess, encode_images
from utils import get_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", help="Override the checkpoint's CLIP model ID or cache path")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args()

    device = get_device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    classes = checkpoint["class_names"]
    dataset = FixedClassImageFolder(str(args.test), classes, transform=clip_preprocess())
    model = CLIPModel.from_pretrained(args.model or checkpoint["model_id"]).to(device).eval()
    features = encode_images(model, DataLoader(dataset, batch_size=16), device)
    state = checkpoint["adapter_state_dict"]
    adapter = ImageAdapter(state["prototypes"], state["logit_scale"]).to(device)
    adapter.load_state_dict(state)
    result = evaluate(adapter, DataLoader(features, batch_size=16), nn.CrossEntropyLoss(), device)
    stats = summarize(result["labels"], result["predictions"], classes, "CLIP test")
    prefix = args.checkpoint.stem
    save_json(args.checkpoint.with_name(f"{prefix}_test_metrics.json"),
              {**stats, "checkpoint_epoch": checkpoint["best_epoch"]})
    if args.save_predictions:
        save_predictions(args.checkpoint.with_name(f"{prefix}_test_preds.csv"), relative_paths(dataset),
                         result["labels"], result["predictions"], classes, result["probabilities"])


if __name__ == "__main__":
    main()
