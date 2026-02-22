"""
Dataset Loaders

Provides data loaders for common datasets (CIFAR-10, CIFAR-100, ImageNet).
"""

import os
from typing import Tuple, Optional, Callable
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from .transforms import get_transforms_by_dataset


def get_cifar10_loaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
    pin_memory: bool = True,
    augmentation: bool = True,
    download: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Get CIFAR-10 train and validation data loaders.

    Args:
        data_dir: Directory to store/load data
        batch_size: Batch size for training
        num_workers: Number of workers for data loading
        pin_memory: If True, pin memory for faster GPU transfer
        augmentation: If True, apply data augmentation
        download: If True, download dataset if not found

    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Create data directory
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    # Get transforms
    train_transform, val_transform = get_transforms_by_dataset(
        "cifar10", augmentation=augmentation
    )

    # Load datasets
    train_dataset = datasets.CIFAR10(
        root=str(data_path / "raw"),
        train=True,
        download=download,
        transform=train_transform,
    )

    val_dataset = datasets.CIFAR10(
        root=str(data_path / "raw"),
        train=False,
        download=download,
        transform=val_transform,
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    print(f"CIFAR-10: Train={len(train_dataset)}, Val={len(val_dataset)}")

    return train_loader, val_loader


def get_cifar100_loaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
    pin_memory: bool = True,
    augmentation: bool = True,
    download: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Get CIFAR-100 train and validation data loaders.

    Args:
        data_dir: Directory to store/load data
        batch_size: Batch size for training
        num_workers: Number of workers for data loading
        pin_memory: If True, pin memory for faster GPU transfer
        augmentation: If True, apply data augmentation
        download: If True, download dataset if not found

    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Create data directory
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    # Get transforms
    train_transform, val_transform = get_transforms_by_dataset(
        "cifar100", augmentation=augmentation
    )

    # Load datasets
    train_dataset = datasets.CIFAR100(
        root=str(data_path / "raw"),
        train=True,
        download=download,
        transform=train_transform,
    )

    val_dataset = datasets.CIFAR100(
        root=str(data_path / "raw"),
        train=False,
        download=download,
        transform=val_transform,
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    print(f"CIFAR-100: Train={len(train_dataset)}, Val={len(val_dataset)}")

    return train_loader, val_loader


def get_imagenet_loaders(
    data_dir: str = "./data",
    batch_size: int = 256,
    num_workers: int = 8,
    pin_memory: bool = True,
    augmentation: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Get ImageNet train and validation data loaders.

    Note: ImageNet must be downloaded separately.
    Expected structure:
        data_dir/
            train/
                n01440764/
                    n01440764_10026.JPEG
                    ...
                ...
            val/
                n01440764/
                    ILSVRC2012_val_00000293.JPEG
                    ...
                ...

    Args:
        data_dir: Directory containing ImageNet data
        batch_size: Batch size for training
        num_workers: Number of workers for data loading
        pin_memory: If True, pin memory for faster GPU transfer
        augmentation: If True, apply data augmentation

    Returns:
        Tuple of (train_loader, val_loader)
    """
    # Get transforms
    train_transform, val_transform = get_transforms_by_dataset(
        "imagenet", augmentation=augmentation
    )

    # Check if data directory exists
    train_path = Path(data_dir) / "train"
    val_path = Path(data_dir) / "val"

    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(
            f"ImageNet data not found at {data_dir}. "
            f"Please download ImageNet and organize it as:\n"
            f"  {data_dir}/train/\n"
            f"  {data_dir}/val/"
        )

    # Load datasets
    train_dataset = datasets.ImageFolder(str(train_path), transform=train_transform)
    val_dataset = datasets.ImageFolder(str(val_path), transform=val_transform)

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    print(f"ImageNet: Train={len(train_dataset)}, Val={len(val_dataset)}")

    return train_loader, val_loader


def get_dataset_loaders(
    dataset_name: str,
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 4,
    pin_memory: bool = True,
    augmentation: bool = True,
    download: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Generic function to get data loaders by dataset name.

    Args:
        dataset_name: Name of the dataset ('cifar10', 'cifar100', 'imagenet')
        data_dir: Directory to store/load data
        batch_size: Batch size for training
        num_workers: Number of workers for data loading
        pin_memory: If True, pin memory for faster GPU transfer
        augmentation: If True, apply data augmentation
        download: If True, download dataset if not found (for CIFAR)

    Returns:
        Tuple of (train_loader, val_loader)

    Raises:
        ValueError: If dataset_name is not recognized
    """
    dataset_name = dataset_name.lower()

    loaders = {
        "cifar10": lambda: get_cifar10_loaders(
            data_dir, batch_size, num_workers, pin_memory, augmentation, download
        ),
        "cifar100": lambda: get_cifar100_loaders(
            data_dir, batch_size, num_workers, pin_memory, augmentation, download
        ),
        "imagenet": lambda: get_imagenet_loaders(
            data_dir, batch_size, num_workers, pin_memory, augmentation
        ),
    }

    if dataset_name not in loaders:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. Available: {list(loaders.keys())}"
        )

    return loaders[dataset_name]()


def get_custom_dataset_loaders(
    train_dir: str,
    val_dir: str,
    train_transform: Callable,
    val_transform: Callable,
    batch_size: int = 128,
    num_workers: int = 4,
    pin_memory: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    Get data loaders for custom image folders.

    Directory structure should be:
        train_dir/
            class1/
                img1.jpg
                ...
            class2/
                ...
        val_dir/
            class1/
                ...
            class2/
                ...

    Args:
        train_dir: Path to training data
        val_dir: Path to validation data
        train_transform: Transform for training
        val_transform: Transform for validation
        batch_size: Batch size
        num_workers: Number of workers
        pin_memory: If True, pin memory for GPU transfer

    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_dataset = datasets.ImageFolder(train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    print(
        f"Custom: Train={len(train_dataset)} ({len(train_dataset.classes)} classes), "
        f"Val={len(val_dataset)}"
    )

    return train_loader, val_loader


# Dataset metadata
DATASET_INFO = {
    "cifar10": {
        "num_classes": 10,
        "img_size": 32,
        "train_samples": 50000,
        "val_samples": 10000,
    },
    "cifar100": {
        "num_classes": 100,
        "img_size": 32,
        "train_samples": 50000,
        "val_samples": 10000,
    },
    "imagenet": {
        "num_classes": 1000,
        "img_size": 224,
        "train_samples": 1281167,
        "val_samples": 50000,
    },
}


def get_dataset_info(dataset_name: str) -> dict:
    """
    Get information about a dataset.

    Args:
        dataset_name: Name of the dataset

    Returns:
        Dictionary with dataset information

    Raises:
        ValueError: If dataset_name is not recognized
    """
    dataset_name = dataset_name.lower()

    if dataset_name not in DATASET_INFO:
        raise ValueError(
            f"Unknown dataset: {dataset_name}. Available: {list(DATASET_INFO.keys())}"
        )

    return DATASET_INFO[dataset_name]
