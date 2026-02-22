"""
Data Transforms and Augmentation

Data augmentation pipelines for training and evaluation.
Includes presets for CIFAR-10, CIFAR-100, and ImageNet.
"""

from typing import Optional, Tuple, List

import torch
from torchvision import transforms


# Normalization constants
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_cifar10_transforms(
    img_size: int = 32,
    augmentation: bool = True,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Get data transforms for CIFAR-10.

    Args:
        img_size: Target image size (default: 32 for CIFAR-10)
        augmentation: If True, apply data augmentation for training

    Returns:
        Tuple of (train_transform, val_transform)
    """
    if augmentation:
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(img_size, padding=4),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
            ]
        )
    else:
        # No augmentation for training (useful for debugging)
        train_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
            ]
        )

    val_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    return train_transform, val_transform


def get_cifar100_transforms(
    img_size: int = 32,
    augmentation: bool = True,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Get data transforms for CIFAR-100.

    Args:
        img_size: Target image size (default: 32 for CIFAR-100)
        augmentation: If True, apply data augmentation for training

    Returns:
        Tuple of (train_transform, val_transform)
    """
    if augmentation:
        train_transform = transforms.Compose(
            [
                transforms.RandomCrop(img_size, padding=4),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
            ]
        )

    val_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR100_MEAN, CIFAR100_STD),
        ]
    )

    return train_transform, val_transform


def get_imagenet_transforms(
    img_size: int = 224,
    augmentation: bool = True,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Get data transforms for ImageNet.

    Args:
        img_size: Target image size (default: 224 for ImageNet)
        augmentation: If True, apply data augmentation for training

    Returns:
        Tuple of (train_transform, val_transform)
    """
    if augmentation:
        train_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    val_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    return train_transform, val_transform


def get_custom_transforms(
    mean: Tuple[float, float, float],
    std: Tuple[float, float, float],
    img_size: int = 224,
    augmentation: bool = True,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Get custom data transforms with user-provided normalization.

    Args:
        mean: Mean values for each channel
        std: Standard deviation values for each channel
        img_size: Target image size
        augmentation: If True, apply data augmentation for training

    Returns:
        Tuple of (train_transform, val_transform)
    """
    if augmentation:
        train_transform = transforms.Compose(
            [
                transforms.RandomResizedCrop(img_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    else:
        train_transform = transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    val_transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )

    return train_transform, val_transform


def get_transforms_by_dataset(
    dataset_name: str,
    img_size: Optional[int] = None,
    augmentation: bool = True,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Get data transforms by dataset name.

    Args:
        dataset_name: Name of the dataset ('cifar10', 'cifar100', 'imagenet')
        img_size: Target image size (auto-detected if None)
        augmentation: If True, apply data augmentation for training

    Returns:
        Tuple of (train_transform, val_transform)

    Raises:
        ValueError: If dataset_name is not recognized
    """
    dataset_name = dataset_name.lower()

    # Default image sizes
    default_sizes = {
        "cifar10": 32,
        "cifar100": 32,
        "imagenet": 224,
    }

    if img_size is None:
        img_size = default_sizes.get(dataset_name, 224)

    transform_getters = {
        "cifar10": get_cifar10_transforms,
        "cifar100": get_cifar100_transforms,
        "imagenet": get_imagenet_transforms,
    }

    if dataset_name not in transform_getters:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. Available: {list(transform_getters.keys())}"
        )

    return transform_getters[dataset_name](img_size, augmentation)


class Cutout:
    """
    Cutout data augmentation.

    Randomly masks out square regions of the input image.
    Reference: https://arxiv.org/abs/1708.04552

    Args:
        n_holes: Number of patches to cut out
        length: Length (in pixels) of each square patch
    """

    def __init__(self, n_holes: int = 1, length: int = 16) -> None:
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        """
        Args:
            img: Tensor image of size (C, H, W)

        Returns:
            Tensor image with n_holes of dimension length x length cut out
        """
        h = img.size(1)
        w = img.size(2)

        mask = torch.ones((h, w), dtype=torch.float32)

        for _ in range(self.n_holes):
            y = torch.randint(h, (1,)).item()
            x = torch.randint(w, (1,)).item()

            y1 = max(0, y - self.length // 2)
            y2 = min(h, y + self.length // 2)
            x1 = max(0, x - self.length // 2)
            x2 = min(w, x + self.length // 2)

            mask[y1:y2, x1:x2] = 0.0

        mask = mask.expand_as(img)
        img = img * mask

        return img


def get_cifar10_transforms_with_cutout(
    img_size: int = 32,
    cutout_n_holes: int = 1,
    cutout_length: int = 16,
) -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Get data transforms for CIFAR-10 with Cutout augmentation.

    Args:
        img_size: Target image size
        cutout_n_holes: Number of cutout holes
        cutout_length: Length of cutout squares

    Returns:
        Tuple of (train_transform, val_transform)
    """
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(img_size, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            Cutout(n_holes=cutout_n_holes, length=cutout_length),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    return train_transform, val_transform


def get_inference_transform(
    dataset_name: str = "imagenet",
    img_size: int = 224,
) -> transforms.Compose:
    """
    Get transform for inference/prediction.

    Args:
        dataset_name: Name of the dataset the model was trained on
        img_size: Target image size

    Returns:
        Transform pipeline for inference
    """
    dataset_name = dataset_name.lower()

    if dataset_name in ["cifar10", "cifar100"]:
        return transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.ToPILImage(),
                transforms.Resize(img_size),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
            ]
        )
    else:  # imagenet and custom datasets
        return transforms.Compose(
            [
                transforms.Resize(256),
                transforms.CenterCrop(img_size),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
