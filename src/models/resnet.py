"""
ResNet Model Architecture

Main ResNet implementation that assembles residual blocks into a complete network.
Supports ResNet-18, ResNet-34 (with BasicBlock) and ResNet-50, ResNet-101, ResNet-152 (with Bottleneck).
"""

import torch
import torch.nn as nn
from typing import Type, Union, List, Optional, Callable

from .blocks import BasicBlock, Bottleneck


class ResNet(nn.Module):
    """
    ResNet architecture for image classification.

    Architecture:
        Input -> Conv7x7 -> BN -> ReLU -> MaxPool ->
        [Stage1] -> [Stage2] -> [Stage3] -> [Stage4] ->
        GlobalAvgPool -> Flatten -> FC -> Output

    Args:
        block: Block type (BasicBlock or Bottleneck)
        layers: Number of blocks in each stage [stage1, stage2, stage3, stage4]
        num_classes: Number of output classes
        in_channels: Number of input image channels (3 for RGB)
        zero_init_residual: Zero-initialize the last BN in each residual branch
        groups: Number of groups for Bottleneck (used for ResNeXt variants)
        width_per_group: Width per group for Bottleneck
    """

    def __init__(
        self,
        block: Type[Union[BasicBlock, Bottleneck]],
        layers: List[int],
        num_classes: int = 1000,
        in_channels: int = 3,
        zero_init_residual: bool = False,
        groups: int = 1,
        width_per_group: int = 64,
    ) -> None:
        super().__init__()

        self.in_channels = 64  # Initial channels after first conv
        self.groups = groups
        self.base_width = width_per_group

        # Initial convolution: 7x7, stride=2
        self.conv1 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Four stages of residual blocks
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # Classification head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Zero-initialize the last BN in each residual branch
        # This improves the model by 0.2~0.3% according to the paper
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(
        self,
        block: Type[Union[BasicBlock, Bottleneck]],
        out_channels: int,
        blocks: int,
        stride: int = 1,
    ) -> nn.Sequential:
        """
        Create a layer consisting of multiple residual blocks.

        Args:
            block: Block type (BasicBlock or Bottleneck)
            out_channels: Output channels for this stage
            blocks: Number of blocks in this stage
            stride: Stride for the first block (2 for downsampling)

        Returns:
            A sequential container of residual blocks
        """
        downsample = None

        # If stride > 1 or input channels != output channels * expansion,
        # we need to downsample the shortcut connection
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.in_channels, out_channels * block.expansion, stride),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []

        # First block (may have stride > 1)
        # BasicBlock doesn't use groups/base_width, Bottleneck does
        if block.expansion == 1:  # BasicBlock
            layers.append(
                block(
                    self.in_channels,
                    out_channels,
                    stride,
                    downsample,
                )
            )
        else:  # Bottleneck
            layers.append(
                block(
                    self.in_channels,
                    out_channels,
                    stride,
                    downsample,
                    self.groups,
                    self.base_width,
                )
            )

        # Remaining blocks (stride = 1)
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            if block.expansion == 1:  # BasicBlock
                layers.append(
                    block(
                        self.in_channels,
                        out_channels,
                    )
                )
            else:  # Bottleneck
                layers.append(
                    block(
                        self.in_channels,
                        out_channels,
                        groups=self.groups,
                        base_width=self.base_width,
                    )
                )

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (batch_size, channels, height, width)

        Returns:
            Output tensor of shape (batch_size, num_classes)
        """
        # Initial convolution and pooling
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Four stages of residual blocks
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Global average pooling and classification
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass returning the feature maps before the final FC layer.
        Useful for feature extraction and transfer learning.

        Args:
            x: Input tensor

        Returns:
            Feature tensor of shape (batch_size, 512 * expansion, 1, 1)
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        return x


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """1x1 convolution."""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    """3x3 convolution with padding."""
    return nn.Conv2d(
        in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False
    )
