"""Model builders shared by the training scripts."""

from torch import nn
from torchvision.models import ViT_B_16_Weights, vit_b_16


def build_vit(num_classes: int, img_size: int = 224, pretrained: bool = True) -> nn.Module:
    """Build a pretrained ViT-B/16 with a trainable classification head."""
    if img_size != 224:
        raise ValueError("Pretrained ViT-B/16 requires --img-size 224")

    model = vit_b_16(weights=ViT_B_16_Weights.DEFAULT if pretrained else None)
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
    return model


# Each builder accepts num_classes, img_size, and pretrained.
MODEL_BUILDERS = {"ViT": build_vit}


def build_model(
    model_name: str, num_classes: int, img_size: int = 224, pretrained: bool = True
) -> nn.Module:
    try:
        builder = MODEL_BUILDERS[model_name]
    except KeyError:
        raise ValueError(
            f"Unsupported model name: {model_name}. "
            f"Choose from: {', '.join(MODEL_BUILDERS)}"
        ) from None
    return builder(num_classes=num_classes, img_size=img_size, pretrained=pretrained)
