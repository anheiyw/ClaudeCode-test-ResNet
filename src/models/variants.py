"""
ResNet Variant Factory Functions

Factory functions for creating different ResNet architectures:
- ResNet-18, ResNet-34 (with BasicBlock)
- ResNet-50, ResNet-101, ResNet-152 (with Bottleneck)

Supports loading pretrained weights from PyTorch official models.
"""

from typing import Optional

import torch
import torch.nn as nn

from .resnet import ResNet
from .blocks import BasicBlock, Bottleneck


# PyTorch official pretrained model URLs
PRETRAINED_URLS = {
    "resnet18": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
    "resnet34": "https://download.pytorch.org/models/resnet34-b627a593.pth",
    "resnet50": "https://download.pytorch.org/models/resnet50-0676ba61.pth",
    "resnet101": "https://download.pytorch.org/models/resnet101-63fe2227.pth",
    "resnet152": "https://download.pytorch.org/models/resnet152-394f9c45.pth",
}


def resnet18(
    pretrained: bool = False, num_classes: int = 1000, in_channels: int = 3
) -> ResNet:
    """
    ResNet-18 model.

    Args:
        pretrained: If True, loads ImageNet pretrained weights
        num_classes: Number of output classes (default: 1000 for ImageNet)
        in_channels: Number of input channels (default: 3 for RGB)

    Returns:
        ResNet-18 model
    """
    model = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, in_channels=in_channels)

    if pretrained:
        _load_pretrained_weights(model, "resnet18", num_classes)

    return model


def resnet34(
    pretrained: bool = False, num_classes: int = 1000, in_channels: int = 3
) -> ResNet:
    """
    ResNet-34 model.

    Args:
        pretrained: If True, loads ImageNet pretrained weights
        num_classes: Number of output classes (default: 1000 for ImageNet)
        in_channels: Number of input channels (default: 3 for RGB)

    Returns:
        ResNet-34 model
    """
    model = ResNet(BasicBlock, [3, 4, 6, 3], num_classes=num_classes, in_channels=in_channels)

    if pretrained:
        _load_pretrained_weights(model, "resnet34", num_classes)

    return model


def resnet50(
    pretrained: bool = False, num_classes: int = 1000, in_channels: int = 3
) -> ResNet:
    """
    ResNet-50 model.

    Args:
        pretrained: If True, loads ImageNet pretrained weights
        num_classes: Number of output classes (default: 1000 for ImageNet)
        in_channels: Number of input channels (default: 3 for RGB)

    Returns:
        ResNet-50 model
    """
    model = ResNet(
        Bottleneck, [3, 4, 6, 3], num_classes=num_classes, in_channels=in_channels
    )

    if pretrained:
        _load_pretrained_weights(model, "resnet50", num_classes)

    return model


def resnet101(
    pretrained: bool = False, num_classes: int = 1000, in_channels: int = 3
) -> ResNet:
    """
    ResNet-101 model.

    Args:
        pretrained: If True, loads ImageNet pretrained weights
        num_classes: Number of output classes (default: 1000 for ImageNet)
        in_channels: Number of input channels (default: 3 for RGB)

    Returns:
        ResNet-101 model
    """
    model = ResNet(
        Bottleneck, [3, 4, 23, 3], num_classes=num_classes, in_channels=in_channels
    )

    if pretrained:
        _load_pretrained_weights(model, "resnet101", num_classes)

    return model


def resnet152(
    pretrained: bool = False, num_classes: int = 1000, in_channels: int = 3
) -> ResNet:
    """
    ResNet-152 model.

    Args:
        pretrained: If True, loads ImageNet pretrained weights
        num_classes: Number of output classes (default: 1000 for ImageNet)
        in_channels: Number of input channels (default: 3 for RGB)

    Returns:
        ResNet-152 model
    """
    model = ResNet(
        Bottleneck, [3, 4, 36, 3], num_classes=num_classes, in_channels=in_channels
    )

    if pretrained:
        _load_pretrained_weights(model, "resnet152", num_classes)

    return model


def _load_pretrained_weights(
    model: ResNet, model_name: str, num_classes: int
) -> None:
    """
    Load pretrained weights from PyTorch official models.

    Automatically adapts the final fully connected layer if num_classes differs from 1000.

    Args:
        model: ResNet model instance
        model_name: Name of the model (e.g., 'resnet50')
        num_classes: Target number of classes
    """
    if model_name not in PRETRAINED_URLS:
        raise ValueError(f"No pretrained weights available for {model_name}")

    url = PRETRAINED_URLS[model_name]

    # Download weights
    print(f"Loading pretrained weights for {model_name} from {url}...")
    state_dict = torch.hub.load_state_dict_from_url(
        url, progress=True, map_location="cpu"
    )

    # Adapt the final FC layer if needed
    if num_classes != 1000:
        # Remove the final FC layer weights from pretrained state
        state_dict.pop("fc.weight", None)
        state_dict.pop("fc.bias", None)
        print(
            f"Pretrained weights loaded (FC layer randomly initialized for {num_classes} classes)"
        )
    else:
        print("Pretrained weights loaded (all layers)")

    # Load state dict
    model.load_state_dict(state_dict, strict=False)


def get_model(
    model_name: str,
    pretrained: bool = False,
    num_classes: int = 1000,
    in_channels: int = 3,
) -> ResNet:
    """
    Generic factory function to create a ResNet model by name.

    Args:
        model_name: Name of the model ('resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152')
        pretrained: If True, loads ImageNet pretrained weights
        num_classes: Number of output classes
        in_channels: Number of input channels

    Returns:
        ResNet model instance

    Raises:
        ValueError: If model_name is not recognized
    """
    model_name = model_name.lower()

    model_functions = {
        "resnet18": resnet18,
        "resnet34": resnet34,
        "resnet50": resnet50,
        "resnet101": resnet101,
        "resnet152": resnet152,
    }

    if model_name not in model_functions:
        raise ValueError(
            f"Unknown model: {model_name}. Available: {list(model_functions.keys())}"
        )

    return model_functions[model_name](
        pretrained=pretrained, num_classes=num_classes, in_channels=in_channels
    )


# Model info dictionary
MODEL_INFO = {
    "resnet18": {
        "params": "11.7M",
        "block": "BasicBlock",
        "layers": [2, 2, 2, 2],
        "imagenet_top1": "69.8%",
    },
    "resnet34": {
        "params": "21.8M",
        "block": "BasicBlock",
        "layers": [3, 4, 6, 3],
        "imagenet_top1": "73.3%",
    },
    "resnet50": {
        "params": "25.6M",
        "block": "Bottleneck",
        "layers": [3, 4, 6, 3],
        "imagenet_top1": "76.1%",
    },
    "resnet101": {
        "params": "44.5M",
        "block": "Bottleneck",
        "layers": [3, 4, 23, 3],
        "imagenet_top1": "77.4%",
    },
    "resnet152": {
        "params": "60.2M",
        "block": "Bottleneck",
        "layers": [3, 4, 36, 3],
        "imagenet_top1": "78.3%",
    },
}
