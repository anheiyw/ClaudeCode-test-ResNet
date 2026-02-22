"""
Logging Utilities

Provides TensorBoard logging and console output utilities.
"""

import sys
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime

import torch
from torch.utils.tensorboard import SummaryWriter


class TrainLogger:
    """
    Combined logger for console output and TensorBoard.

    Handles logging during training with automatic epoch tracking.
    """

    def __init__(
        self,
        log_dir: str = "./outputs/logs",
        experiment_name: Optional[str] = None,
        console: bool = True,
    ) -> None:
        """
        Initialize logger.

        Args:
            log_dir: Base directory for logs
            experiment_name: Name for this experiment (auto-generated if None)
            console: Whether to enable console logging
        """
        # Create experiment directory
        if experiment_name is None:
            experiment_name = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.log_dir = Path(log_dir) / experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # TensorBoard writer
        self.writer = SummaryWriter(self.log_dir)

        self.console = console
        self.current_epoch = 0

        # Metrics history
        self.history: Dict[str, list] = {}

    def log_epoch(
        self,
        epoch: int,
        train_loss: float,
        train_acc: float,
        val_loss: float,
        val_acc: float,
        learning_rate: float,
    ) -> None:
        """
        Log metrics for an epoch.

        Args:
            epoch: Current epoch number
            train_loss: Training loss
            train_acc: Training accuracy
            val_loss: Validation loss
            val_acc: Validation accuracy
            learning_rate: Current learning rate
        """
        self.current_epoch = epoch

        # Log to TensorBoard
        self.writer.add_scalar("Loss/train", train_loss, epoch)
        self.writer.add_scalar("Loss/val", val_loss, epoch)
        self.writer.add_scalar("Accuracy/train", train_acc, epoch)
        self.writer.add_scalar("Accuracy/val", val_acc, epoch)
        self.writer.add_scalar("Learning_Rate", learning_rate, epoch)

        # Store in history
        for name, value in [
            ("train_loss", train_loss),
            ("train_acc", train_acc),
            ("val_loss", val_loss),
            ("val_acc", val_acc),
            ("lr", learning_rate),
        ]:
            if name not in self.history:
                self.history[name] = []
            self.history[name].append(value)

        # Console output
        if self.console:
            self._print_epoch_summary(
                epoch, train_loss, train_acc, val_loss, val_acc, learning_rate
            )

    def log_scalar(self, tag: str, value: float, step: Optional[int] = None) -> None:
        """
        Log a scalar value.

        Args:
            tag: Tag/label for the value
            value: Value to log
            step: Step number (uses current epoch if None)
        """
        if step is None:
            step = self.current_epoch

        self.writer.add_scalar(tag, value, step)

    def log_scalars(
        self, main_tag: str, tag_scalar_dict: Dict[str, float], step: Optional[int] = None
    ) -> None:
        """
        Log multiple scalar values.

        Args:
            main_tag: Main tag for grouping
            tag_scalar_dict: Dictionary of tag-value pairs
            step: Step number (uses current epoch if None)
        """
        if step is None:
            step = self.current_epoch

        self.writer.add_scalars(main_tag, tag_scalar_dict, step)

    def log_histogram(
        self, tag: str, values: torch.Tensor, step: Optional[int] = None
    ) -> None:
        """
        Log a histogram.

        Args:
            tag: Tag/label
            values: Tensor values to histogram
            step: Step number (uses current epoch if None)
        """
        if step is None:
            step = self.current_epoch

        self.writer.add_histogram(tag, values, step)

    def log_parameters(self, model: torch.nn.Module, step: Optional[int] = None) -> None:
        """
        Log model parameters (weights and gradients).

        Args:
            model: PyTorch model
            step: Step number (uses current epoch if None)
        """
        if step is None:
            step = self.current_epoch

        for name, param in model.named_parameters():
            if param.grad is not None:
                self.writer.add_histogram(f"parameters/{name}", param.data, step)
                self.writer.add_histogram(f"gradients/{name}", param.grad, step)

    def log_image(
        self, tag: str, image: torch.Tensor, step: Optional[int] = None
    ) -> None:
        """
        Log an image.

        Args:
            tag: Tag/label
            image: Image tensor (C, H, W) or (B, C, H, W)
            step: Step number (uses current epoch if None)
        """
        if step is None:
            step = self.current_epoch

        self.writer.add_image(tag, image, step)

    def log_images(
        self, tag: str, images: torch.Tensor, step: Optional[int] = None, max_images: int = 16
    ) -> None:
        """
        Log multiple images as a grid.

        Args:
            tag: Tag/label
            images: Image tensor (B, C, H, W)
            step: Step number (uses current epoch if None)
            max_images: Maximum number of images to display
        """
        if step is None:
            step = self.current_epoch

        images = images[:max_images]
        self.writer.add_images(tag, images, step)

    def log_text(self, tag: str, text: str, step: Optional[int] = None) -> None:
        """
        Log text.

        Args:
            tag: Tag/label
            text: Text content
            step: Step number (uses current epoch if None)
        """
        if step is None:
            step = self.current_epoch

        self.writer.add_text(tag, text, step)

    def _print_epoch_summary(
        self,
        epoch: int,
        train_loss: float,
        train_acc: float,
        val_loss: float,
        val_acc: float,
        learning_rate: float,
    ) -> None:
        """Print epoch summary to console."""
        print(
            f"Epoch {epoch:3d} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:6.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:6.2f}% | "
            f"LR: {learning_rate:.6f}"
        )

    def print(self, message: str) -> None:
        """
        Print a message to console.

        Args:
            message: Message to print
        """
        if self.console:
            print(message)

    def get_history(self) -> Dict[str, list]:
        """Get the full metrics history."""
        return self.history.copy()

    def close(self) -> None:
        """Close the logger and writer."""
        self.writer.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


class ProgressLogger:
    """
    Simple progress logger for training batches.
    """

    def __init__(self, total_batches: int, print_freq: int = 100) -> None:
        """
        Initialize progress logger.

        Args:
            total_batches: Total number of batches in an epoch
            print_freq: Print frequency (batches)
        """
        self.total_batches = total_batches
        self.print_freq = print_freq
        self.current_batch = 0

    def update(
        self,
        loss: float,
        batch_size: int,
        epoch: Optional[int] = None,
    ) -> None:
        """
        Update progress.

        Args:
            loss: Current batch loss
            batch_size: Batch size
            epoch: Current epoch (optional)
        """
        self.current_batch += 1

        if self.current_batch % self.print_freq == 0 or self.current_batch == self.total_batches:
            prefix = f"Epoch {epoch}: " if epoch is not None else ""
            print(
                f"{prefix}Batch [{self.current_batch:5d}/{self.total_batches}] "
                f"Loss: {loss:.4f}"
            )

    def reset(self) -> None:
        """Reset batch counter."""
        self.current_batch = 0


def setup_logger(
    log_dir: str = "./outputs/logs",
    experiment_name: Optional[str] = None,
    console: bool = True,
) -> TrainLogger:
    """
    Convenience function to create a logger.

    Args:
        log_dir: Base directory for logs
        experiment_name: Name for this experiment
        console: Whether to enable console logging

    Returns:
        TrainLogger instance
    """
    return TrainLogger(log_dir, experiment_name, console)
