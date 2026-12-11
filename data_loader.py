# data_loader.py
from pathlib import Path
from typing import Callable, List, Tuple

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_transforms(
    aug_mode: str = "strong",
    img_size: int = 224,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> Tuple[Callable, Callable]:
    """
    Create train_transform and eval_transform based on aug_mode ('none' or 'strong').
    Reads raw JPEGs and applies transforms on the fly during training and evaluation.
    """
    mode = aug_mode.lower()

    eval_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    if mode == "none":
        train_transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    elif mode == "strong":
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    else:
        raise ValueError(f"Unsupported aug_mode: '{aug_mode}'. Expected 'none' or 'strong'.")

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
