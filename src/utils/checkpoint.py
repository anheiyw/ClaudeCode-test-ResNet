"""
Model Checkpoint Management

Utilities for saving and loading model checkpoints during training.
"""

import os
import shutil
from pathlib import Path
from typing import Optional, Dict, Any
import json

import torch
import torch.nn as nn


class CheckpointManager:
    """
    Manages model checkpoints during training.

    Handles saving, loading, and keeping track of the best model.
    """

    def __init__(
        self,
        checkpoint_dir: str,
        max_to_keep: int = 5,
        metric_name: str = "val_acc",
        mode: str = "max",
    ) -> None:
        """
        Initialize checkpoint manager.

        Args:
            checkpoint_dir: Directory to save checkpoints
            max_to_keep: Maximum number of checkpoints to keep
            metric_name: Name of the metric to track for best model
            mode: 'max' or 'min' - whether higher or lower is better
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.max_to_keep = max_to_keep
        self.metric_name = metric_name
        self.mode = mode

        self.best_metric = float("-inf") if mode == "max" else float("inf")
        self.checkpoints: Dict[str, float] = {}

    def is_better(self, metric: float) -> bool:
        """Check if metric is better than current best."""
        if self.mode == "max":
            return metric > self.best_metric
        else:
            return metric < self.best_metric

    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        metrics: Dict[str, float],
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        extra_state: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Save a checkpoint.

        Args:
            model: Model to save
            optimizer: Optimizer state
            epoch: Current epoch
            metrics: Dictionary of metrics
            scheduler: Optional learning rate scheduler
            extra_state: Optional extra state to save

        Returns:
            Path to saved checkpoint, or None if not saved
        """
        metric_value = metrics.get(self.metric_name, 0.0)

        # Prepare checkpoint state
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
        }

        if scheduler is not None:
            state["scheduler_state_dict"] = scheduler.state_dict()

        if extra_state is not None:
            state["extra_state"] = extra_state

        # Save epoch checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pth"
        torch.save(state, checkpoint_path)
        self.checkpoints[str(checkpoint_path)] = metric_value

        # Keep only max_to_keep checkpoints
        self._cleanup_checkpoints()

        # Save best model if improved
        if self.is_better(metric_value):
            self.best_metric = metric_value
            best_path = self.checkpoint_dir / "best_model.pth"
            torch.save(state, best_path)

            # Save a copy with metric in filename
            metric_path = self.checkpoint_dir / f"best_{self.metric_name}_{metric_value:.4f}.pth"
            if metric_path.exists():
                metric_path.unlink()
            shutil.copy(best_path, metric_path)

            print(
                f"New best model: {self.metric_name}={metric_value:.4f} (epoch {epoch})"
            )

            return str(best_path)

        return None

    def _cleanup_checkpoints(self) -> None:
        """Remove old checkpoints keeping only max_to_keep."""
        if len(self.checkpoints) <= self.max_to_keep:
            return

        # Sort checkpoints by metric value
        if self.mode == "max":
            sorted_checkpoints = sorted(
                self.checkpoints.items(), key=lambda x: x[1], reverse=True
            )
        else:
            sorted_checkpoints = sorted(
                self.checkpoints.items(), key=lambda x: x[1], reverse=False
            )

        # Remove old checkpoints
        for path, _ in sorted_checkpoints[self.max_to_keep :]:
            path_obj = Path(path)
            if path_obj.exists() and "best_" not in path_obj.name:
                path_obj.unlink()
                del self.checkpoints[path]

    def load(
        self,
        checkpoint_path: str,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        strict: bool = True,
    ) -> Dict[str, Any]:
        """
        Load a checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file
            model: Model to load state into
            optimizer: Optional optimizer to load state into
            scheduler: Optional scheduler to load state into
            strict: Whether to strictly enforce state dict matching

        Returns:
            Dictionary with loaded state info (epoch, metrics, etc.)
        """
        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            # Try relative to checkpoint_dir
            checkpoint_path = self.checkpoint_dir / checkpoint_path

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        print(f"Loading checkpoint from {checkpoint_path}...")
        state = torch.load(checkpoint_path, map_location="cpu")

        # Load model state
        model.load_state_dict(state["model_state_dict"], strict=strict)

        # Load optimizer state
        if optimizer is not None and "optimizer_state_dict" in state:
            optimizer.load_state_dict(state["optimizer_state_dict"])

        # Load scheduler state
        if scheduler is not None and "scheduler_state_dict" in state:
            scheduler.load_state_dict(state["scheduler_state_dict"])

        print(
            f"Loaded checkpoint from epoch {state.get('epoch', 'unknown')} "
            f"with metrics: {state.get('metrics', {})}"
        )

        return state

    def load_best(
        self,
        model: nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        strict: bool = True,
    ) -> Dict[str, Any]:
        """
        Load the best checkpoint.

        Args:
            model: Model to load state into
            optimizer: Optional optimizer to load state into
            scheduler: Optional scheduler to load state into
            strict: Whether to strictly enforce state dict matching

        Returns:
            Dictionary with loaded state info
        """
        best_path = self.checkpoint_dir / "best_model.pth"

        if not best_path.exists():
            raise FileNotFoundError(f"No best checkpoint found at {best_path}")

        return self.load(best_path, model, optimizer, scheduler, strict)

    def get_best_metric(self) -> float:
        """Get the current best metric value."""
        return self.best_metric


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    metrics: Optional[Dict[str, float]] = None,
    **kwargs,
) -> None:
    """
    Simple checkpoint save function.

    Args:
        path: Path to save checkpoint
        model: Model to save
        optimizer: Optional optimizer to save
        epoch: Optional epoch number
        metrics: Optional metrics dictionary
        **kwargs: Additional items to save
    """
    state = {"model_state_dict": model.state_dict()}

    if optimizer is not None:
        state["optimizer_state_dict"] = optimizer.state_dict()

    if epoch is not None:
        state["epoch"] = epoch

    if metrics is not None:
        state["metrics"] = metrics

    state.update(kwargs)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(state, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """
    Simple checkpoint load function.

    Args:
        path: Path to checkpoint
        model: Model to load into
        optimizer: Optional optimizer to load into
        strict: Whether to strictly enforce state dict matching

    Returns:
        Dictionary with loaded state
    """
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state["model_state_dict"], strict=strict)

    if optimizer is not None and "optimizer_state_dict" in state:
        optimizer.load_state_dict(state["optimizer_state_dict"])

    return state


def save_model_for_inference(
    path: str,
    model: nn.Module,
    input_size: Optional[tuple] = None,
    class_names: Optional[list] = None,
) -> None:
    """
    Save model in a format suitable for inference (model state only).

    Args:
        path: Path to save model
        model: Model to save
        input_size: Optional input size tuple (C, H, W)
        class_names: Optional list of class names
    """
    state = {"model_state_dict": model.state_dict()}

    if input_size is not None:
        state["input_size"] = input_size

    if class_names is not None:
        state["class_names"] = class_names

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(state, path)
    print(f"Model saved for inference to {path}")
