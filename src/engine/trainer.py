"""
Training Engine

Core training loop with support for validation, checkpointing, and logging.
"""

import time
from pathlib import Path
from typing import Optional, Dict, Any, Callable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..utils.metrics import AverageMeter, accuracy
from ..utils.checkpoint import CheckpointManager
from ..utils.logger import TrainLogger, ProgressLogger


class Trainer:
    """
    Training engine for ResNet models.

    Handles training loop, validation, checkpointing, and logging.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: torch.device,
        logger: TrainLogger,
        scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
        checkpoint_manager: Optional[CheckpointManager] = None,
        mixed_precision: bool = False,
        grad_clip: Optional[float] = None,
        print_freq: int = 100,
    ) -> None:
        """
        Initialize trainer.

        Args:
            model: PyTorch model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            optimizer: Optimizer
            criterion: Loss function
            device: Device to train on
            logger: Logger instance
            scheduler: Optional learning rate scheduler
            checkpoint_manager: Optional checkpoint manager
            mixed_precision: Use automatic mixed precision (AMP)
            grad_clip: Optional gradient clipping value
            print_freq: Print frequency (batches)
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.logger = logger
        self.scheduler = scheduler
        self.checkpoint_manager = checkpoint_manager
        self.mixed_precision = mixed_precision
        self.grad_clip = grad_clip
        self.print_freq = print_freq

        # GradScaler for mixed precision
        self.scaler = torch.cuda.amp.GradScaler() if mixed_precision else None

        # Training state
        self.current_epoch = 0
        self.best_metric = 0.0

    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.

        Returns:
            Dictionary with epoch metrics
        """
        self.model.train()

        loss_meter = AverageMeter()
        acc_meter = AverageMeter()
        data_time = AverageMeter()
        batch_time = AverageMeter()

        progress = ProgressLogger(len(self.train_loader), self.print_freq)
        end = time.time()

        for batch_idx, (images, target) in enumerate(self.train_loader):
            # Measure data loading time
            data_time.update(time.time() - end)

            images = images.to(self.device)
            target = target.to(self.device)

            # Forward pass
            if self.mixed_precision:
                with torch.cuda.amp.autocast():
                    output = self.model(images)
                    loss = self.criterion(output, target)
            else:
                output = self.model(images)
                loss = self.criterion(output, target)

            # Backward pass
            self.optimizer.zero_grad()

            if self.mixed_precision:
                self.scaler.scale(loss).backward()
                if self.grad_clip is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                if self.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            # Measure accuracy
            acc = accuracy(output, target, topk=(1,))[0]

            # Update meters
            loss_meter.update(loss.item(), images.size(0))
            acc_meter.update(acc, images.size(0))

            # Measure elapsed time
            batch_time.update(time.time() - end)
            end = time.time()

            # Progress
            progress.update(loss.item(), images.size(0), self.current_epoch)

        return {"train_loss": loss_meter.avg, "train_acc": acc_meter.avg}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate the model.

        Returns:
            Dictionary with validation metrics
        """
        self.model.eval()

        loss_meter = AverageMeter()
        acc_meter = AverageMeter()

        for images, target in self.val_loader:
            images = images.to(self.device)
            target = target.to(self.device)

            # Forward pass
            if self.mixed_precision:
                with torch.cuda.amp.autocast():
                    output = self.model(images)
                    loss = self.criterion(output, target)
            else:
                output = self.model(images)
                loss = self.criterion(output, target)

            # Measure accuracy
            acc = accuracy(output, target, topk=(1,))[0]

            loss_meter.update(loss.item(), images.size(0))
            acc_meter.update(acc, images.size(0))

        return {"val_loss": loss_meter.avg, "val_acc": acc_meter.avg}

    def train(
        self,
        num_epochs: int,
        start_epoch: int = 1,
        resume_from: Optional[str] = None,
    ) -> None:
        """
        Main training loop.

        Args:
            num_epochs: Total number of epochs to train
            start_epoch: Starting epoch (default: 1)
            resume_from: Optional checkpoint path to resume from
        """
        if resume_from:
            self._resume(resume_from)

        for epoch in range(start_epoch, num_epochs + 1):
            self.current_epoch = epoch

            # Train
            train_metrics = self.train_epoch()

            # Validate
            val_metrics = self.validate()

            # Get learning rate
            current_lr = self.optimizer.param_groups[0]["lr"]

            # Log epoch
            self.logger.log_epoch(
                epoch=epoch,
                train_loss=train_metrics["train_loss"],
                train_acc=train_metrics["train_acc"],
                val_loss=val_metrics["val_loss"],
                val_acc=val_metrics["val_acc"],
                learning_rate=current_lr,
            )

            # Step scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics["val_acc"])
                else:
                    self.scheduler.step()

            # Save checkpoint every 10 epochs
            if self.checkpoint_manager is not None:
                metrics = {**train_metrics, **val_metrics}
                metric_value = metrics.get(self.checkpoint_manager.metric_name, 0.0)

                # Save epoch checkpoint every 10 epochs
                if epoch % 10 == 0:
                    self.checkpoint_manager.save(
                        model=self.model,
                        optimizer=self.optimizer,
                        epoch=epoch,
                        metrics=metrics,
                        scheduler=self.scheduler,
                    )

                # Always check and save best model if improved
                if self.checkpoint_manager.is_better(metric_value):
                    self.checkpoint_manager.best_metric = metric_value
                    state = {
                        "epoch": epoch,
                        "model_state_dict": self.model.state_dict(),
                        "optimizer_state_dict": self.optimizer.state_dict(),
                        "metrics": metrics,
                    }
                    if self.scheduler is not None:
                        state["scheduler_state_dict"] = self.scheduler.state_dict()

                    best_path = self.checkpoint_manager.checkpoint_dir / "best_model.pth"
                    torch.save(state, best_path)
                    print(f"New best model: {self.checkpoint_manager.metric_name}={metric_value:.4f} (epoch {epoch})")

        self.logger.close()
        print("Training completed!")

    def _resume(self, checkpoint_path: str) -> None:
        """Resume training from checkpoint."""
        if self.checkpoint_manager is not None:
            state = self.checkpoint_manager.load(
                checkpoint_path,
                self.model,
                self.optimizer,
                self.scheduler,
            )
            self.current_epoch = state.get("epoch", 0)
            print(f"Resumed from epoch {self.current_epoch}")


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int,
    lr: float = 0.1,
    device: str = "cuda",
    checkpoint_dir: str = "./outputs/checkpoints",
    log_dir: str = "./outputs/logs",
    mixed_precision: bool = False,
) -> None:
    """
    Convenience function to train a model with default settings.

    Args:
        model: PyTorch model
        train_loader: Training data loader
        val_loader: Validation data loader
        num_epochs: Number of epochs to train
        lr: Learning rate
        device: Device to train on
        checkpoint_dir: Checkpoint directory
        log_dir: Log directory
        mixed_precision: Use automatic mixed precision
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    # PyTorch 2.x compile optimization
    if hasattr(torch, "compile"):
        print("Using torch.compile() for optimization...")
        model = torch.compile(model)

    # Training components
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    logger = TrainLogger(log_dir)
    checkpoint_manager = CheckpointManager(checkpoint_dir)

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
        mixed_precision=mixed_precision,
    )

    # Train
    trainer.train(num_epochs)
