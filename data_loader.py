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
    *,
    transform: Callable | None = None,
    shuffle_train: bool = True,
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

    if transform is None:
        train_transform, eval_transform = get_transforms(aug_mode=aug_mode, img_size=img_size)
    else:
        train_transform = eval_transform = transform

    train_dataset = datasets.ImageFolder(root=str(train_root), transform=train_transform)
    val_dataset = datasets.ImageFolder(root=str(valid_root), transform=eval_transform)

    if train_dataset.class_to_idx != val_dataset.class_to_idx:
        raise ValueError(
            f"Mismatch between train and valid class mappings: "
            f"train={train_dataset.class_to_idx}, valid={val_dataset.class_to_idx}"
        )

    class_names = train_dataset.classes

    # Keeping workers alive between epochs matters on Windows, where starting them is slow.
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )

    return train_loader, val_loader, class_names


class FixedClassImageFolder(datasets.ImageFolder):
    """ImageFolder that uses a given class list instead of the folders it finds.

    A class with no images (or no folder) in this split is allowed, so a small
    self-collected test set does not need every emotion to be present.
    """

    def __init__(self, root: str, class_names: List[str], **kwargs):
        self._fixed_classes = list(class_names)
        unknown = sorted(
            entry.name for entry in Path(root).iterdir()
            if entry.is_dir() and not entry.name.startswith(".")
            and entry.name not in self._fixed_classes
        )
        if unknown:
            raise ValueError(
                f"Folders in {root} that are not training classes: {unknown}. "
                f"Expected a subset of {self._fixed_classes} (names are case-sensitive)."
            )
        try:
            super().__init__(root, allow_empty=True, **kwargs)
        except TypeError:  # torchvision < 0.18 has no allow_empty
            super().__init__(root, **kwargs)

    def find_classes(self, directory):
        return self._fixed_classes, {name: index for index, name in enumerate(self._fixed_classes)}


def create_eval_dataloader(
    data_dir: str,
    class_names: List[str],
    split: str = "test",
    batch_size: int = 16,
    img_size: int = 224,
    num_workers: int = 2,
) -> DataLoader:
    """Load <data_dir>/<split> without augmentation, using the class mapping saved during training."""
    split_root = Path(data_dir) / split
    if not split_root.is_dir():
        raise FileNotFoundError(f"{split} directory not found: {split_root}")

    _, eval_transform = get_transforms(aug_mode="none", img_size=img_size)
    dataset = FixedClassImageFolder(str(split_root), class_names, transform=eval_transform)
    if len(dataset) == 0:
        raise ValueError(f"No images found under {split_root}")

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )


def create_test_dataloader(
    data_dir: str,
    class_names: List[str],
    batch_size: int = 16,
    img_size: int = 224,
    num_workers: int = 2,
) -> DataLoader:
    """Load <data_dir>/test with the class mapping saved during training."""
    return create_eval_dataloader(data_dir, class_names, "test", batch_size, img_size, num_workers)


def relative_paths(dataset) -> List[str]:
    """Image paths relative to the split folder, e.g. 'Angry/img_01.jpg', in loader order."""
    root = Path(dataset.root)
    return [Path(path).relative_to(root).as_posix() for path, _ in dataset.samples]
