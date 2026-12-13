# data_loader.py
from pathlib import Path
from typing import Callable, List, Tuple

from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode


AUGMENTATION_MODES = ("none", "strong")


def get_transforms(
    aug_mode: str = "strong",
    img_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> Tuple[Callable, Callable]:
    """
    Apply fresh, expression-preserving augmentation to training images only.
    Validation and test images always use deterministic preprocessing.
    """
    mode = aug_mode.lower()
    if mode not in AUGMENTATION_MODES:
        raise ValueError(
            f"Unsupported aug_mode: '{aug_mode}'. Expected one of {AUGMENTATION_MODES}."
        )
    if img_size <= 0:
        raise ValueError("img_size must be positive")

    resize = transforms.Resize(
        (img_size, img_size),
        interpolation=InterpolationMode.BILINEAR,
        antialias=True,
    )
    eval_transform = transforms.Compose([
        resize,
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    if mode == "none":
        return eval_transform, eval_transform

    # Resize first so a narrow crop ratio cannot force a large center crop
    # on portrait/landscape originals. Keep most of the face and ears visible.
    # Mean-colored borders avoid introducing solid black rotation corners.
    fill = tuple(round(channel * 255) for channel in mean)
    train_transform = transforms.Compose([
        resize,
        transforms.RandomApply([
            transforms.RandomResizedCrop(
                img_size,
                scale=(0.90, 1.0),
                ratio=(0.95, 1.05),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            ),
        ], p=0.5),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(
            degrees=8,
            translate=(0.03, 0.03),
            interpolation=InterpolationMode.BILINEAR,
            fill=fill,
        ),
        transforms.RandomApply([
            transforms.ColorJitter(
                brightness=0.20,
                contrast=0.20,
                saturation=0.15,
                hue=0.02,
            ),
        ], p=0.8),
        transforms.RandomApply([
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.6)),
        ], p=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    return train_transform, eval_transform


def create_dataloaders(
    data_dir: str = "./dataset",
    aug_mode: str = "strong",
    batch_size: int = 16,
    img_size: int = 224,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader, List[str]]:
    """
    Build train_loader, val_loader, and class_names from <data_dir>/train and <data_dir>/valid.
    """
    root_path = Path(data_dir)
    train_root = root_path / "train"
    valid_root = root_path / "valid"

    if not train_root.exists():
        raise FileNotFoundError(f"train directory not found: {train_root}")
    if not valid_root.exists():
        raise FileNotFoundError(f"valid directory not found: {valid_root}")

    train_transform, eval_transform = get_transforms(
        aug_mode=aug_mode,
        img_size=img_size,
    )

    train_dataset = datasets.ImageFolder(root=str(train_root), transform=train_transform)
    val_dataset = datasets.ImageFolder(root=str(valid_root), transform=eval_transform)

    if train_dataset.class_to_idx != val_dataset.class_to_idx:
        raise ValueError(
            f"Mismatch between train and valid class mappings: "
            f"train={train_dataset.class_to_idx}, valid={val_dataset.class_to_idx}"
        )

    class_names = train_dataset.classes

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader, class_names


def create_test_dataloader(
    data_dir: str,
    class_names: List[str],
    batch_size: int = 16,
    img_size: int = 224,
    num_workers: int = 2,
) -> DataLoader:
    """Load <data_dir>/test with the class mapping saved during training."""
    test_root = Path(data_dir) / "test"
    if not test_root.is_dir():
        raise FileNotFoundError(f"test directory not found: {test_root}")

    _, test_transform = get_transforms(aug_mode="none", img_size=img_size)
    test_dataset = datasets.ImageFolder(root=str(test_root), transform=test_transform)
    expected_mapping = {name: index for index, name in enumerate(class_names)}
    if test_dataset.class_to_idx != expected_mapping:
        raise ValueError(
            f"Mismatch between checkpoint and test class mappings: "
            f"checkpoint={expected_mapping}, test={test_dataset.class_to_idx}"
        )

    return DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
