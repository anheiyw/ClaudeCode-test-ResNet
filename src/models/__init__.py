"""
ResNet Models Package

Exports ResNet architectures and building blocks.
"""

from .blocks import BasicBlock, Bottleneck
from .resnet import ResNet
from .variants import (
    resnet18,
    resnet34,
    resnet50,
    resnet101,
    resnet152,
    get_model,
    MODEL_INFO,
    PRETRAINED_URLS,
)

__all__ = [
    # Blocks
    "BasicBlock",
    "Bottleneck",
    # Main architecture
    "ResNet",
    # Variant factory functions
    "resnet18",
    "resnet34",
    "resnet50",
    "resnet101",
    "resnet152",
    "get_model",
    # Metadata
    "MODEL_INFO",
    "PRETRAINED_URLS",
]
