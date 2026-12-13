"""Fixed feature vectors for the classical classifiers (KNN, logistic regression).

- "pixels": the image resized to pixel_size x pixel_size RGB and flattened
- a model name from models.MODEL_BUILDERS: the frozen pretrained backbone's
  feature vector (the input of its ImageNet classifier)

Features are cached under cache_dir so that sweeps over classifier
hyperparameters do not re-run the backbone. The cache is rebuilt
automatically when the images in a split change.
"""

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets

from data_loader import FixedClassImageFolder, get_transforms, relative_paths
from models import build_feature_extractor


def train_class_names(data_dir: str) -> List[str]:
    return datasets.ImageFolder(str(Path(data_dir) / "train")).classes


def _split_dataset(data_dir: str, split: str, class_names: List[str], transform=None):
    return FixedClassImageFolder(str(Path(data_dir) / split), class_names, transform=transform)


def _pixel_features(dataset, pixel_size: int) -> np.ndarray:
    rows = []
    for path, _ in dataset.samples:
        with Image.open(path) as image:
            image = image.convert("RGB").resize((pixel_size, pixel_size), Image.BILINEAR)
            rows.append(np.asarray(image, dtype=np.float32).reshape(-1) / 255.0)
    return np.stack(rows)


@torch.no_grad()
def _deep_features(dataset, model_name: str, device, batch_size: int, num_workers: int) -> np.ndarray:
    extractor = build_feature_extractor(model_name).to(device)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    chunks = []
    for images, _ in loader:
        chunks.append(extractor(images.to(device)).flatten(1).cpu().numpy())
    return np.concatenate(chunks).astype(np.float32)


def feature_name(features: str, pixel_size: int) -> str:
    return f"pixels{pixel_size}" if features == "pixels" else features


def load_features(
    data_dir: str,
    split: str,
    class_names: List[str],
    features: str,
    cache_dir: Path,
    device,
    pixel_size: int = 32,
    batch_size: int = 32,
    num_workers: int = 2,
) -> Optional[Tuple[np.ndarray, np.ndarray, List[str]]]:
    """Return (X, y, relative image paths) for one split, or None if the split folder does not exist."""
    if not (Path(data_dir) / split).is_dir():
        return None

    transform = None
    if features != "pixels":
        _, transform = get_transforms(aug_mode="none", img_size=224)
    dataset = _split_dataset(data_dir, split, class_names, transform)
    paths = relative_paths(dataset)
    labels = np.asarray(dataset.targets, dtype=np.int64)
    if len(paths) == 0:
        return None

    cache_path = Path(cache_dir) / f"{feature_name(features, pixel_size)}_{split}.npz"
    if cache_path.exists():
        cached = np.load(cache_path, allow_pickle=False)
        if list(cached["paths"]) == paths and list(cached["class_names"]) == list(class_names):
            print(f"Loaded cached features: {cache_path}")
            return cached["X"], cached["y"], paths

    print(f"Extracting {feature_name(features, pixel_size)} features for {split} ({len(paths)} images)...")
    if features == "pixels":
        X = _pixel_features(dataset, pixel_size)
    else:
        X = _deep_features(dataset, features, device, batch_size, num_workers)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_path, X=X, y=labels, paths=np.asarray(paths), class_names=np.asarray(class_names))
    return X, labels, paths
