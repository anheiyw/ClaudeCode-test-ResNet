"""
Evaluation Metrics

Common metrics for classification tasks.
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Optional
import numpy as np


def accuracy(output: torch.Tensor, target: torch.Tensor, topk: Tuple[int, ...] = (1,)) -> list:
    """
    Compute the accuracy over the k top predictions.

    Args:
        output: Model output tensor of shape (batch_size, num_classes)
        target: Ground truth labels of shape (batch_size,)
        topk: Tuple of k values (e.g., (1, 5) for top-1 and top-5 accuracy)

    Returns:
        List of top-k accuracies
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size).item())
        return res


class AverageMeter:
    """
    Computes and stores the average and current value.

    Useful for tracking metrics during training.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """Reset all statistics."""
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        """
        Update statistics with new value.

        Args:
            val: New value to add
            n: Number of samples this value represents
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class MetricsTracker:
    """
    Track multiple metrics during training and validation.

    Automatically computes averages and provides convenient access.
    """

    def __init__(self) -> None:
        self.metrics: Dict[str, AverageMeter] = {}

    def update(self, name: str, val: float, n: int = 1) -> None:
        """
        Update a metric.

        Args:
            name: Metric name
            val: Value to add
            n: Number of samples
        """
        if name not in self.metrics:
            self.metrics[name] = AverageMeter()
        self.metrics[name].update(val, n)

    def get_average(self, name: str) -> float:
        """Get the average value of a metric."""
        if name not in self.metrics:
            return 0.0
        return self.metrics[name].avg

    def get_value(self, name: str) -> float:
        """Get the current value of a metric."""
        if name not in self.metrics:
            return 0.0
        return self.metrics[name].val

    def reset(self) -> None:
        """Reset all metrics."""
        for meter in self.metrics.values():
            meter.reset()

    def get_summary(self) -> Dict[str, float]:
        """Get summary of all metrics."""
        return {name: meter.avg for name, meter in self.metrics.items()}


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """
    Evaluate a model on a dataset.

    Args:
        model: Neural network model
        data_loader: Data loader for evaluation
        criterion: Loss function
        device: Device to run evaluation on

    Returns:
        Tuple of (loss, accuracy)
    """
    model.eval()

    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for images, target in data_loader:
        images = images.to(device)
        target = target.to(device)

        output = model(images)
        loss = criterion(output, target)

        acc = accuracy(output, target, topk=(1,))[0]

        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc, images.size(0))

    model.train()

    return loss_meter.avg, acc_meter.avg


def confusion_matrix(
    output: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
) -> np.ndarray:
    """
    Compute confusion matrix.

    Args:
        output: Model output of shape (batch_size, num_classes)
        target: Ground truth of shape (batch_size,)
        num_classes: Total number of classes

    Returns:
        Confusion matrix as numpy array
    """
    with torch.no_grad():
        pred = output.argmax(dim=1)
        matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)

        for t, p in zip(target, pred):
            matrix[t, p] += 1

    return matrix.cpu().numpy()


def class_accuracy(
    output: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
) -> np.ndarray:
    """
    Compute per-class accuracy.

    Args:
        output: Model output of shape (batch_size, num_classes)
        target: Ground truth of shape (batch_size,)
        num_classes: Total number of classes

    Returns:
        Array of per-class accuracies
    """
    with torch.no_grad():
        pred = output.argmax(dim=1)

        correct = torch.zeros(num_classes, dtype=torch.int64)
        total = torch.zeros(num_classes, dtype=torch.int64)

        for t, p in zip(target, pred):
            total[t] += 1
            if t == p:
                correct[t] += 1

    # Avoid division by zero
    acc = correct.float() / total.clamp(min=1).float()

    return acc.cpu().numpy()


def compute_f1_score(
    output: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    average: str = "macro",
) -> float:
    """
    Compute F1 score.

    Args:
        output: Model output of shape (batch_size, num_classes)
        target: Ground truth of shape (batch_size,)
        num_classes: Total number of classes
        average: Averaging method ('macro', 'micro', or 'weighted')

    Returns:
        F1 score
    """
    with torch.no_grad():
        pred = output.argmax(dim=1)

        # Convert to one-hot
        target_one_hot = torch.zeros(output.size(0), num_classes, device=output.device)
        target_one_hot.scatter_(1, target.unsqueeze(1), 1)

        pred_one_hot = torch.zeros(output.size(0), num_classes, device=output.device)
        pred_one_hot.scatter_(1, pred.unsqueeze(1), 1)

        # Compute TP, FP, FN for each class
        tp = (pred_one_hot * target_one_hot).sum(dim=0)
        fp = pred_one_hot.sum(dim=0) - tp
        fn = target_one_hot.sum(dim=0) - tp

        # Compute precision and recall
        precision = tp / (tp + fp + 1e-10)
        recall = tp / (tp + fn + 1e-10)

        # Compute F1
        f1 = 2 * precision * recall / (precision + recall + 1e-10)

        if average == "macro":
            return f1.mean().item()
        elif average == "micro":
            tp_total = tp.sum()
            fp_total = fp.sum()
            fn_total = fn.sum()
            precision = tp_total / (tp_total + fp_total + 1e-10)
            recall = tp_total / (tp_total + fn_total + 1e-10)
            return (2 * precision * recall / (precision + recall + 1e-10)).item()
        elif average == "weighted":
            support = target_one_hot.sum(dim=0)
            return ((f1 * support).sum() / support.sum()).item()
        else:
            raise ValueError(f"Unknown average method: {average}")
