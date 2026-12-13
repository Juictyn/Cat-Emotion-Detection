"""Model builders shared by the training, evaluation and feature scripts.

Every builder starts from ImageNet-pretrained weights, freezes the whole
backbone, replaces the final linear layer, and then optionally unfreezes the
last ``unfreeze`` stages/blocks for partial fine-tuning:

- ``unfreeze=0``  linear probing (only the new head is trained)
- ``unfreeze=N``  the head plus the last N encoder blocks (ViT) or stages (CNNs)
"""

from pathlib import Path

import torch
from torch import nn
from torchvision.models import (
    ConvNeXt_Tiny_Weights,
    ResNet50_Weights,
    ViT_B_16_Weights,
    convnext_tiny,
    resnet50,
    vit_b_16,
)


def _set_trainable(module: nn.Module, trainable: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad = trainable


def _set_submodule(model: nn.Module, path: str, new_module: nn.Module) -> None:
    parent_path, _, name = path.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    setattr(parent, name, new_module)


def _replace_head(model: nn.Module, head_path: str, num_classes: int) -> None:
    old_head = model.get_submodule(head_path)
    _set_submodule(model, head_path, nn.Linear(old_head.in_features, num_classes))
    # Plain string attribute: not part of the state dict.
    model.head_path = head_path


def _check_unfreeze(unfreeze: int, available: int, model_name: str) -> None:
    if not 0 <= unfreeze <= available:
        raise ValueError(f"{model_name}: --unfreeze must be between 0 and {available}, got {unfreeze}")


def build_vit(num_classes: int, img_size: int = 224, pretrained: bool = True, unfreeze: int = 0) -> nn.Module:
    """ViT-B/16. unfreeze=N also trains the last N of its 12 encoder blocks and the final LayerNorm."""
    if img_size != 224:
        raise ValueError("Pretrained ViT-B/16 requires --img-size 224")

    model = vit_b_16(weights=ViT_B_16_Weights.DEFAULT if pretrained else None)
    _set_trainable(model, False)
    blocks = list(model.encoder.layers)
    _check_unfreeze(unfreeze, len(blocks), "ViT")
    if unfreeze:
        for block in blocks[-unfreeze:]:
            _set_trainable(block, True)
        _set_trainable(model.encoder.ln, True)
    _replace_head(model, "heads.head", num_classes)
    return model


def build_resnet50(num_classes: int, img_size: int = 224, pretrained: bool = True, unfreeze: int = 0) -> nn.Module:
    """ResNet-50. unfreeze=N also trains the last N of its 4 residual stages."""
    model = resnet50(weights=ResNet50_Weights.DEFAULT if pretrained else None)
    _set_trainable(model, False)
    stages = [model.layer1, model.layer2, model.layer3, model.layer4]
    _check_unfreeze(unfreeze, len(stages), "ResNet50")
    for stage in stages[len(stages) - unfreeze:]:
        _set_trainable(stage, True)
    _replace_head(model, "fc", num_classes)
    return model


def build_convnext_tiny(num_classes: int, img_size: int = 224, pretrained: bool = True, unfreeze: int = 0) -> nn.Module:
    """ConvNeXt-Tiny. unfreeze=N also trains the last N of its 4 stages and the classifier LayerNorm."""
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
    _set_trainable(model, False)
    # features = [stem, stage1, down, stage2, down, stage3, down, stage4]
    stages = [model.features[i] for i in (1, 3, 5, 7)]
    downsamples = [None, model.features[2], model.features[4], model.features[6]]
    _check_unfreeze(unfreeze, len(stages), "ConvNeXt-T")
    for index in range(len(stages) - unfreeze, len(stages)):
        _set_trainable(stages[index], True)
        if downsamples[index] is not None:
            _set_trainable(downsamples[index], True)
    if unfreeze:
        _set_trainable(model.classifier[0], True)
    _replace_head(model, "classifier.2", num_classes)
    return model


# Each builder accepts num_classes, img_size, pretrained and unfreeze.
MODEL_BUILDERS = {
    "ViT": build_vit,
    "ResNet50": build_resnet50,
    "ConvNeXt-T": build_convnext_tiny,
}


def build_model(
    model_name: str,
    num_classes: int,
    img_size: int = 224,
    pretrained: bool = True,
    unfreeze: int = 0,
) -> nn.Module:
    try:
        builder = MODEL_BUILDERS[model_name]
    except KeyError:
        raise ValueError(
            f"Unsupported model name: {model_name}. "
            f"Choose from: {', '.join(MODEL_BUILDERS)}"
        ) from None
    return builder(num_classes=num_classes, img_size=img_size, pretrained=pretrained, unfreeze=unfreeze)


def build_feature_extractor(model_name: str, pretrained: bool = True) -> nn.Module:
    """Frozen pretrained backbone whose output is the feature vector fed to the original head."""
    model = build_model(model_name, num_classes=1, pretrained=pretrained)
    _set_submodule(model, model.head_path, nn.Identity())
    _set_trainable(model, False)
    return model.eval()


def set_train_mode(model: nn.Module) -> None:
    """model.train(), but keep fully frozen submodules in eval mode.

    Frozen BatchNorm layers would otherwise keep updating their running
    statistics, and frozen dropout / stochastic depth would stay active.
    """
    model.train()

    def visit(module: nn.Module) -> None:
        parameters = list(module.parameters())
        if parameters and not any(p.requires_grad for p in parameters):
            module.eval()
            return
        for child in module.children():
            visit(child)

    visit(model)


def parameter_groups(model: nn.Module, lr: float, backbone_lr_mult: float):
    """Optimizer groups: the new head at lr, unfrozen backbone layers at lr * backbone_lr_mult."""
    head_ids = {id(p) for p in model.get_submodule(model.head_path).parameters()}
    trainable = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for p in trainable if id(p) in head_ids], "lr": lr}]
    backbone = [p for p in trainable if id(p) not in head_ids]
    if backbone:
        groups.append({"params": backbone, "lr": lr * backbone_lr_mult})
    return groups


def count_parameters(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def load_checkpoint(path: Path, device: torch.device):
    """Rebuild a model saved by scripts.train. Returns (model, checkpoint dict)."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(
        checkpoint["model_name"],
        num_classes=len(checkpoint["class_names"]),
        img_size=checkpoint["img_size"],
        pretrained=False,
        unfreeze=checkpoint.get("unfreeze", 0),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint
