#!/usr/bin/env python
"""
Evaluation Script for ResNet Models.

Usage:
    python scripts/evaluate.py --checkpoint outputs/checkpoints/best_model.pth --dataset cifar10
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.models import get_model
from src.data import get_dataset_loaders, get_dataset_info, get_transforms_by_dataset
from src.utils.metrics import accuracy, confusion_matrix, class_accuracy


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate ResNet models")

    # Model/checkpoint arguments
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["resnet18", "resnet34", "resnet50", "resnet101", "resnet152"],
        help="Model architecture (detected from checkpoint if not specified)",
    )
    parser.add_argument("--num-classes", type=int, default=None, help="Number of classes")

    # Dataset arguments
    parser.add_argument(
        "--dataset",
        type=str,
        default="cifar10",
        choices=["cifar10", "cifar100", "imagenet"],
        help="Dataset to evaluate on",
    )
    parser.add_argument("--data-dir", type=str, default="./data", help="Data directory")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of data workers")

    # Device arguments
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu", "mps"],
        help="Device to use",
    )

    # Output arguments
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs/evaluation",
        help="Output directory for results",
    )

    return parser.parse_args()


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    num_classes: int,
) -> dict:
    """
    Evaluate model on dataset.

    Args:
        model: PyTorch model
        data_loader: Data loader
        device: Device to run on
        num_classes: Number of classes

    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()

    criterion = nn.CrossEntropyLoss()

    loss_sum = 0.0
    correct = 0
    total = 0

    all_preds = []
    all_targets = []

    print("Evaluating...")
    for images, targets in tqdm(data_loader, desc="Evaluation"):
        images = images.to(device)
        targets = targets.to(device)

        # Forward pass
        outputs = model(images)
        loss = criterion(outputs, targets)

        # Metrics
        loss_sum += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

        all_preds.append(outputs.cpu())
        all_targets.append(targets.cpu())

    # Concatenate all predictions and targets
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)

    # Compute metrics
    avg_loss = loss_sum / total
    avg_acc = 100.0 * correct / total

    # Top-5 accuracy (if applicable)
    topk = accuracy(all_preds, all_targets, topk=(1, 5))
    top1_acc = topk[0]
    top5_acc = topk[1] if num_classes >= 5 else None

    # Confusion matrix
    cm = confusion_matrix(all_preds, all_targets, num_classes)

    # Per-class accuracy
    per_class_acc = class_accuracy(all_preds, all_targets, num_classes)

    return {
        "loss": avg_loss,
        "accuracy": avg_acc,
        "top1_accuracy": top1_acc,
        "top5_accuracy": top5_acc,
        "confusion_matrix": cm,
        "per_class_accuracy": per_class_acc,
    }


def main():
    """Main evaluation function."""
    args = parse_args()

    # Get device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = "cpu"
    elif args.device == "mps" and not torch.backends.mps.is_available():
        print("MPS not available, using CPU")
        args.device = "cpu"
    device = torch.device(args.device)

    print("=" * 60)
    print("Evaluation Configuration")
    print("=" * 60)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Dataset:    {args.dataset}")
    print(f"Device:     {device}")
    print("=" * 60)

    # Load checkpoint
    print(f"\nLoading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")

    # Get model info from checkpoint if available
    if "model_state_dict" not in checkpoint:
        raise ValueError("Invalid checkpoint: missing model_state_dict")

    # Detect model architecture from state dict
    if args.model is None:
        # Try to infer from state dict keys
        state_dict = checkpoint["model_state_dict"]
        if "layer4.0.conv3.weight" in state_dict:
            args.model = "resnet50"  # Bottleneck
        elif "layer4.0.conv2.weight" in state_dict:
            args.model = "resnet18"  # BasicBlock
        else:
            raise ValueError("Could not detect model architecture from checkpoint")
        print(f"Detected model architecture: {args.model}")

    # Get dataset info
    dataset_info = get_dataset_info(args.dataset)
    num_classes = args.num_classes or dataset_info["num_classes"]

    # Detect num_classes from FC layer shape
    fc_weight = checkpoint["model_state_dict"].get("fc.weight")
    if fc_weight is not None and args.num_classes is None:
        num_classes = fc_weight.shape[0]
        print(f"Detected num_classes from checkpoint: {num_classes}")

    # Create model
    print(f"Creating {args.model} model with {num_classes} classes...")
    model = get_model(args.model, pretrained=False, num_classes=num_classes)

    # Load state dict
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    # Print checkpoint info
    if "epoch" in checkpoint:
        print(f"Checkpoint epoch: {checkpoint['epoch']}")
    if "metrics" in checkpoint:
        print(f"Checkpoint metrics: {checkpoint['metrics']}")

    # Create data loader
    print(f"\nLoading {args.dataset} dataset...")
    _, val_loader = get_dataset_loaders(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        augmentation=False,
    )

    # Evaluate
    results = evaluate(model, val_loader, device, num_classes)

    # Print results
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"Loss:           {results['loss']:.4f}")
    print(f"Accuracy:       {results['accuracy']:.2f}%")
    print(f"Top-1 Accuracy: {results['top1_accuracy']:.2f}%")
    if results["top5_accuracy"] is not None:
        print(f"Top-5 Accuracy: {results['top5_accuracy']:.2f}%")

    # Per-class accuracy
    print(f"\nPer-class Accuracy:")
    for i, acc in enumerate(results["per_class_accuracy"]):
        print(f"  Class {i:3d}: {acc:6.2f}%")

    print("=" * 60)


if __name__ == "__main__":
    main()

#python scripts/train.py --model resnet18 --dataset cifar10 --epochs 100
#python scripts/train.py --model resnet18 --dataset cifar10 --pretrained true --epochs 50