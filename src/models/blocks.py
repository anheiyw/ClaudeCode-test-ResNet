"""
ResNet Building Blocks

Implementation of BasicBlock and Bottleneck blocks for ResNet architectures.
Based on "Deep Residual Learning for Image Recognition" (He et al., 2015)
"""

import torch
import torch.nn as nn
from typing import Type, Union, Callable, Optional


class BasicBlock(nn.Module):
    """
    BasicBlock for ResNet-18 and ResNet-34.

    Structure:
        Input -> Conv3x3 -> BN -> ReLU -> Conv3x3 -> BN -> (+) -> ReLU -> Output
                                                      ↑
                                                 Shortcut Connection

    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        stride: Stride for the first convolution (1 or 2)
        downsample: Optional downsampling layer for the shortcut
    """

    expansion: int = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()

        # First 3x3 convolution
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,  # BN follows, so no bias needed
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        # Second 3x3 convolution
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut connection (identity or projection)
        self.downsample = downsample

        # ReLU activation (in-place for memory efficiency)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        # First conv block
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        # Second conv block
        out = self.conv2(out)
        out = self.bn2(out)

        # Shortcut connection
        if self.downsample is not None:
            identity = self.downsample(x)

        # Add residual and apply ReLU
        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Module):
    """
    Bottleneck block for ResNet-50, ResNet-101, and ResNet-152.

    Structure:
        Input -> Conv1x1(reduce) -> BN -> ReLU -> Conv3x3 -> BN -> ReLU ->
        Conv1x1(expand) -> BN -> (+) -> ReLU -> Output
                                    ↑
                          Shortcut Connection

    The 1x1 layers are for reducing and then restoring (expanding)
    the dimensions, leaving the 3x3 layer a bottleneck with smaller input/output dimensions.

    Args:
        in_channels: Number of input channels
        out_channels: Number of intermediate channels (before expansion)
        stride: Stride for the 3x3 convolution (1 or 2)
        downsample: Optional downsampling layer for the shortcut
    """

    expansion: int = 4  # Output channels = out_channels * 4

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        groups: int = 1,
        base_width: int = 64,
    ) -> None:
        super().__init__()

        width = int(out_channels * (base_width / 64.0)) * groups

        # 1x1 reduction convolution
        self.conv1 = nn.Conv2d(
            in_channels, width, kernel_size=1, stride=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(width)

        # 3x3 bottleneck convolution (with stride for downsampling)
        self.conv2 = nn.Conv2d(
            width,
            width,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=groups,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(width)

        # 1x1 expansion convolution
        self.conv3 = nn.Conv2d(
            width, out_channels * self.expansion, kernel_size=1, stride=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)

        # Shortcut connection
        self.downsample = downsample

        # ReLU activation
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        # 1x1 reduction
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        # 3x3 bottleneck
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        # 1x1 expansion
        out = self.conv3(out)
        out = self.bn3(out)

        # Shortcut connection
        if self.downsample is not None:
            identity = self.downsample(x)

        # Add residual and apply ReLU
        out += identity
        out = self.relu(out)

        return out





