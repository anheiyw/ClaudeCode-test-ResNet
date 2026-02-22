#!/usr/bin/env python
"""
Training Script for ResNet Models.

Usage:
    python scripts/train.py --model resnet50 --dataset cifar10 --epochs 100
    python scripts/train.py --model resnet50 --pretrained true --dataset cifar10
"""

import argparse
import os
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from src.models import get_model
from src.data import get_dataset_loaders, get_dataset_info
from src.engine import Trainer, configure_optimizer_and_scheduler, get_default_training_config
from src.utils import TrainLogger, CheckpointManager


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train ResNet models")

    # Model arguments
    parser.add_argument(
        "--model",
        type=str,
        default="resnet18",
        choices=["resnet18", "resnet34", "resnet50", "resnet101", "resnet152"],
        help="Model architecture",
    )
    parser.add_argument(
        "--pretrained",
        type=str,
        default="false",
        choices=["true", "false"],
        help="Use pretrained weights",
    )
    parser.add_argument("--num-classes", type=int, default=None, help="Number of classes")

    # Dataset arguments
    parser.add_argument(
        "--dataset",
        type=str,
        default="cifar10",
        choices=["cifar10", "cifar100", "imagenet"],
        help="Dataset to train on",
    )
    parser.add_argument("--data-dir", type=str, default="./data", help="Data directory")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of data workers")

    # Training arguments
    parser.add_argument("--epochs", type=int, default=None, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate")
    parser.add_argument(
        "--optimizer",
        type=str,
        default="sgd",
        choices=["sgd", "adam", "adamw"],
        help="Optimizer",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=["step", "multistep", "cosine", "exponential", "onecycle"],
        help="LR scheduler",
    )
    parser.add_argument("--weight-decay", type=float, default=None, help="Weight decay")
    parser.add_argument("--momentum", type=float, default=0.9, help="Momentum (SGD)")

    # Checkpoint arguments
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="./outputs/checkpoints",
        help="Checkpoint directory",
    )
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=10,
        help="Save checkpoint every N epochs",
    )

    # Logging arguments
    parser.add_argument(
        "--log-dir", type=str, default="./outputs/logs", help="Log directory"
    )
    parser.add_argument("--experiment-name", type=str, default=None, help="Experiment name")

    # Hardware arguments
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu", "mps"],
        help="Device to use",
    )
    parser.add_argument(
        "--mixed-precision",
        action="store_true",
        help="Use automatic mixed precision",
    )

    # Other arguments
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--no-augmentation",
        action="store_true",
        help="Disable data augmentation",
    )

    return parser.parse_args()


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main():
    """Main training function."""
    args = parse_args()

    # Convert pretrained string to bool
    pretrained = args.pretrained.lower() == "true"

    # Set random seed
    set_seed(args.seed)

    # Get device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = "cpu"
    elif args.device == "mps" and not torch.backends.mps.is_available():
        print("MPS not available, using CPU")
        args.device = "cpu"
    device = torch.device(args.device)

    # Get dataset info and default config
    dataset_info = get_dataset_info(args.dataset)
    default_config = get_default_training_config(args.dataset)

    # Set defaults from config if not specified
    num_classes = args.num_classes or dataset_info["num_classes"]
    batch_size = args.batch_size or default_config["batch_size"]
    epochs = args.epochs or default_config["epochs"]
    lr = args.lr or default_config["lr"]
    weight_decay = args.weight_decay if args.weight_decay is not None else default_config.get("weight_decay", 1e-4)

    print("=" * 60)
    print(f"Training Configuration")
    print("=" * 60)
    print(f"Model:         {args.model}")
    print(f"Pretrained:    {pretrained}")
    print(f"Dataset:       {args.dataset}")
    print(f"Classes:       {num_classes}")
    print(f"Batch Size:    {batch_size}")
    print(f"Epochs:        {epochs}")
    print(f"Learning Rate: {lr}")
    print(f"Optimizer:     {args.optimizer}")
    print(f"Scheduler:     {args.scheduler}")
    print(f"Device:        {device}")
    print("=" * 60)

    # Create model
    print("Creating model...")
    model = get_model(args.model, pretrained=pretrained, num_classes=num_classes)

    # PyTorch 2.x optimization (not supported on Windows)
    if hasattr(torch, "compile") and device.type == "cuda":
        try:
            print("Using torch.compile() for optimization...")
            model = torch.compile(model)
        except RuntimeError as e:
            if "Windows not yet supported" in str(e):
                print("torch.compile() not supported on Windows, skipping...")
            else:
                raise

    model = model.to(device)

    # Create data loaders
    print(f"Loading {args.dataset} dataset...")
    train_loader, val_loader = get_dataset_loaders(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        batch_size=batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        augmentation=not args.no_augmentation,
    )

    # Create optimizer and scheduler
    steps_per_epoch = len(train_loader)
    optimizer, scheduler = configure_optimizer_and_scheduler(
        model,
        optimizer_name=args.optimizer,
        scheduler_name=args.scheduler,
        lr=lr,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        momentum=args.momentum,
        weight_decay=weight_decay,
    )

    # Loss function
    criterion = torch.nn.CrossEntropyLoss()

    # Create logger
    logger = TrainLogger(args.log_dir, args.experiment_name)

    # Create checkpoint manager
    checkpoint_manager = CheckpointManager(
        args.checkpoint_dir,
        max_to_keep=args.checkpoint_freq,
        metric_name="val_acc",
        mode="max",
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        logger=logger,
        scheduler=scheduler,
        checkpoint_manager=checkpoint_manager,
        mixed_precision=args.mixed_precision,
    )

    # Train
    print("Starting training...")
    print()

    try:
        trainer.train(num_epochs=epochs, resume_from=args.resume)
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    finally:
        logger.close()

    print("Training completed!")
    print(f"Best model saved to: {checkpoint_manager.checkpoint_dir}/best_model.pth")
    print(f"Logs saved to: {logger.log_dir}")


if __name__ == "__main__":
    main()
