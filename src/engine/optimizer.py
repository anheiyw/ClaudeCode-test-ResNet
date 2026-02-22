"""
Optimizer and Learning Rate Scheduler Configuration

Provides factory functions for creating optimizers and learning rate schedulers.
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from typing import Optional, Union, Tuple


def configure_optimizer(
    model: nn.Module,
    optimizer_name: str = "sgd",
    lr: float = 0.1,
    momentum: float = 0.9,
    weight_decay: float = 1e-4,
    nesterov: bool = True,
) -> Optimizer:
    """
    Configure an optimizer for training.

    Args:
        model: PyTorch model
        optimizer_name: Type of optimizer ('sgd', 'adam', 'adamw')
        lr: Learning rate
        momentum: Momentum factor (for SGD)
        weight_decay: L2 regularization
        nesterov: Whether to use Nesterov momentum (for SGD)

    Returns:
        Configured optimizer
    """
    optimizer_name = optimizer_name.lower()

    # Get parameters with weight decay only for weights (not biases/batch norm)
    # This is the recommended approach for training deep networks
    param_groups = [
        {"params": [], "weight_decay": weight_decay, "name": "decay"},
        {"params": [], "weight_decay": 0.0, "name": "no_decay"},
    ]

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # No weight decay for biases and batch norm parameters
        if "bias" in name or "bn" in name or "downsample.1" in name:
            param_groups[1]["params"].append(param)
        else:
            param_groups[0]["params"].append(param)

    # Create optimizer
    if optimizer_name == "sgd":
        optimizer = torch.optim.SGD(
            param_groups,
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )
    elif optimizer_name == "adam":
        optimizer = torch.optim.Adam(
            param_groups,
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
        )
    elif optimizer_name == "adamw":
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=lr,
            weight_decay=weight_decay,
            betas=(0.9, 0.999),
        )
    else:
        raise ValueError(
            f"Unknown optimizer: {optimizer_name}. Available: sgd, adam, adamw"
        )

    return optimizer


def configure_scheduler(
    optimizer: Optimizer,
    scheduler_name: str = "cosine",
    epochs: int = 100,
    steps_per_epoch: Optional[int] = None,
    warmup_epochs: int = 0,
    min_lr: float = 0.0,
    **kwargs,
) -> Optional[LRScheduler]:
    """
    Configure a learning rate scheduler.

    Args:
        optimizer: Optimizer to schedule
        scheduler_name: Type of scheduler ('step', 'multistep', 'cosine', 'exponential', 'plateau', 'onecycle')
        epochs: Total number of training epochs
        steps_per_epoch: Number of steps per epoch (required for OneCycleLR)
        warmup_epochs: Number of warmup epochs
        min_lr: Minimum learning rate (for cosine annealing)
        **kwargs: Additional scheduler-specific arguments

    Returns:
        Configured scheduler or None
    """
    scheduler_name = scheduler_name.lower()

    if scheduler_name == "none":
        return None

    elif scheduler_name == "step":
        # Decay LR by gamma every step_size epochs
        step_size = kwargs.get("step_size", 30)
        gamma = kwargs.get("gamma", 0.1)
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=step_size, gamma=gamma
        )

    elif scheduler_name == "multistep":
        # Decay LR by gamma at specified milestones
        milestones = kwargs.get("milestones", [30, 60, 90])
        gamma = kwargs.get("gamma", 0.1)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=milestones, gamma=gamma
        )

    elif scheduler_name == "cosine":
        # Cosine annealing
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs - warmup_epochs, eta_min=min_lr
        )

    elif scheduler_name == "exponential":
        # Exponential decay
        gamma = kwargs.get("gamma", 0.95)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)

    elif scheduler_name == "plateau":
        # Reduce on plateau
        patience = kwargs.get("patience", 10)
        factor = kwargs.get("factor", 0.1)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=factor, patience=patience
        )

    elif scheduler_name == "onecycle":
        # One cycle policy
        if steps_per_epoch is None:
            raise ValueError("steps_per_epoch is required for OneCycleLR")

        max_lr = kwargs.get("max_lr", 0.1)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=max_lr,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=0.3,  # 30% of training for increasing LR
        )

    elif scheduler_name == "polynomial":
        # Polynomial decay
        scheduler = torch.optim.lr_scheduler.PolynomialLR(
            optimizer, total_iters=epochs - warmup_epochs, power=2
        )

    else:
        raise ValueError(
            f"Unknown scheduler: {scheduler_name}. "
            "Available: step, multistep, cosine, exponential, plateau, onecycle, polynomial"
        )

    return scheduler


def configure_optimizer_and_scheduler(
    model: nn.Module,
    optimizer_name: str = "sgd",
    scheduler_name: str = "cosine",
    lr: float = 0.1,
    epochs: int = 100,
    steps_per_epoch: Optional[int] = None,
    **kwargs,
) -> Tuple[Optimizer, Optional[LRScheduler]]:
    """
    Convenience function to configure both optimizer and scheduler.

    Args:
        model: PyTorch model
        optimizer_name: Type of optimizer
        scheduler_name: Type of scheduler
        lr: Learning rate
        epochs: Total number of training epochs
        steps_per_epoch: Number of steps per epoch
        **kwargs: Additional arguments

    Returns:
        Tuple of (optimizer, scheduler)
    """
    optimizer = configure_optimizer(
        model,
        optimizer_name=optimizer_name,
        lr=lr,
        **{k: v for k, v in kwargs.items() if k in ["momentum", "weight_decay", "nesterov"]},
    )

    scheduler = configure_scheduler(
        optimizer,
        scheduler_name=scheduler_name,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        **{
            k: v
            for k, v in kwargs.items()
            if k in ["warmup_epochs", "min_lr", "step_size", "gamma", "milestones", "patience", "max_lr"]
        },
    )

    return optimizer, scheduler


class WarmupScheduler:
    """
    Learning rate warmup scheduler.

    Gradually increases learning rate from 0 to target_lr over warmup_epochs.
    """

    def __init__(
        self,
        optimizer: Optimizer,
        warmup_epochs: int,
        base_scheduler: Optional[LRScheduler] = None,
    ) -> None:
        """
        Initialize warmup scheduler.

        Args:
            optimizer: Optimizer to wrap
            warmup_epochs: Number of warmup epochs
            base_scheduler: Scheduler to use after warmup (optional)
        """
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.base_scheduler = base_scheduler
        self.current_epoch = 0
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]

    def step(self) -> None:
        """Update learning rate."""
        self.current_epoch += 1

        if self.current_epoch <= self.warmup_epochs:
            # Warmup phase
            scale = self.current_epoch / self.warmup_epochs
            for param_group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
                param_group["lr"] = base_lr * scale
        elif self.base_scheduler is not None:
            # After warmup, use base scheduler
            self.base_scheduler.step()

    def get_last_lr(self) -> list:
        """Get current learning rates."""
        return [group["lr"] for group in self.optimizer.param_groups]


def get_default_training_config(
    dataset_name: str = "cifar10",
) -> dict:
    """
    Get default training configuration for a dataset.

    Args:
        dataset_name: Name of the dataset

    Returns:
        Dictionary with default training parameters
    """
    dataset_name = dataset_name.lower()

    configs = {
        "cifar10": {
            "epochs": 100,
            "batch_size": 128,
            "optimizer": "sgd",
            "lr": 0.1,
            "momentum": 0.9,
            "weight_decay": 5e-4,
            "scheduler": "cosine",
            "warmup_epochs": 5,
        },
        "cifar100": {
            "epochs": 100,
            "batch_size": 128,
            "optimizer": "sgd",
            "lr": 0.1,
            "momentum": 0.9,
            "weight_decay": 5e-4,
            "scheduler": "cosine",
            "warmup_epochs": 5,
        },
        "imagenet": {
            "epochs": 90,
            "batch_size": 256,
            "optimizer": "sgd",
            "lr": 0.1,
            "momentum": 0.9,
            "weight_decay": 1e-4,
            "scheduler": "step",
            "step_size": 30,
            "gamma": 0.1,
        },
    }

    return configs.get(dataset_name, configs["cifar10"])


def adjust_learning_rate(
    optimizer: Optimizer,
    epoch: int,
    initial_lr: float,
    schedule: list = [30, 60, 90],
    gamma: float = 0.1,
) -> None:
    """
    Manually adjust learning rate at specified epochs.

    Args:
        optimizer: Optimizer to modify
        epoch: Current epoch
        initial_lr: Initial learning rate
        schedule: List of epochs to decay LR
        gamma: Decay factor
    """
    lr = initial_lr
    for milestone in schedule:
        if epoch >= milestone:
            lr *= gamma

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    return lr
