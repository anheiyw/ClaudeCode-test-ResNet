"""
Pretrained Weights Management

Utilities for downloading and managing PyTorch pretrained weights.
"""

import os
import hashlib
from typing import Optional, Dict
from pathlib import Path

import torch
from tqdm import tqdm


# PyTorch official pretrained model URLs
PYTORCH_MODEL_URLS = {
    "resnet18": {
        "url": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
        "hash": "006392e5f7fd500075f34668e0b728ecd2f0f8fa9a7ecf9ee25f985b5bbe3b76",
    },
    "resnet34": {
        "url": "https://download.pytorch.org/models/resnet34-b627a593.pth",
        "hash": "7ce973a4ec05f8264940c7351e0c2221271f1afbccfa0196ba0bbab53c40fbd3",
    },
    "resnet50": {
        "url": "https://download.pytorch.org/models/resnet50-0676ba61.pth",
        "hash": "b5ee32e8ffcf4a41444fe97511e46eb0e3f6bcf9d50bcd67c002a62a695905e5",
    },
    "resnet101": {
        "url": "https://download.pytorch.org/models/resnet101-63fe2227.pth",
        "hash": "3a7f9a55159cc34cd385773c752a2164325a53a72750183c6481a88b359a4ec1",
    },
    "resnet152": {
        "url": "https://download.pytorch.org/models/resnet152-394f9c45.pth",
        "hash": "5ee32a7818a0d0193ff127f18674f0993284e8686df7881a805bac5ec73db0f7",
    },
}


def get_cache_dir() -> Path:
    """
    Get the default cache directory for storing pretrained weights.

    Returns:
        Path to cache directory
    """
    # Use torch.hub default cache location
    cache_dir = Path(torch.hub.get_dir()) / "checkpoints"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def get_weights_path(model_name: str, cache_dir: Optional[Path] = None) -> Path:
    """
    Get the expected file path for a model's pretrained weights.

    Args:
        model_name: Name of the model (e.g., 'resnet50')
        cache_dir: Optional custom cache directory

    Returns:
        Path to the weights file
    """
    if cache_dir is None:
        cache_dir = get_cache_dir()

    if model_name not in PYTORCH_MODEL_URLS:
        raise ValueError(f"Unknown model: {model_name}")

    # Extract filename from URL
    url = PYTORCH_MODEL_URLS[model_name]["url"]
    filename = url.split("/")[-1]
    return cache_dir / filename


def download_weights(
    model_name: str,
    cache_dir: Optional[Path] = None,
    force_download: bool = False,
    show_progress: bool = True,
) -> Path:
    """
    Download pretrained weights for a model.

    Args:
        model_name: Name of the model (e.g., 'resnet50')
        cache_dir: Optional custom cache directory
        force_download: If True, download even if file exists
        show_progress: If True, show download progress bar

    Returns:
        Path to the downloaded weights file
    """
    if model_name not in PYTORCH_MODEL_URLS:
        raise ValueError(
            f"Unknown model: {model_name}. Available: {list(PYTORCH_MODEL_URLS.keys())}"
        )

    model_info = PYTORCH_MODEL_URLS[model_name]
    url = model_info["url"]
    expected_hash = model_info["hash"]

    if cache_dir is None:
        cache_dir = get_cache_dir()

    cache_dir.mkdir(parents=True, exist_ok=True)
    filename = url.split("/")[-1]
    weights_path = cache_dir / filename

    # Check if file already exists
    if weights_path.exists() and not force_download:
        # Verify hash
        if verify_hash(weights_path, expected_hash):
            print(f"Using cached pretrained weights: {weights_path}")
            return weights_path
        else:
            print(f"Hash mismatch, re-downloading {model_name} weights...")

    # Download with progress bar
    print(f"Downloading pretrained weights for {model_name} from {url}...")

    if show_progress:
        # Stream download with progress bar
        import urllib.request

        def _download_with_progress(url: str, dest: Path) -> None:
            with urllib.request.urlopen(url) as response:
                total_size = int(response.getheader("Content-Length", 0))

                with dest.open("wb") as f:
                    downloaded = 0
                    chunk_size = 8192
                    with tqdm(
                        total=total_size,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=f"Downloading {model_name}",
                    ) as pbar:
                        while True:
                            chunk = response.read(chunk_size)
                            if not chunk:
                                break
                            f.write(chunk)
                            downloaded += len(chunk)
                            pbar.update(len(chunk))

        _download_with_progress(url, weights_path)
    else:
        # Simple download without progress
        weights_path = torch.hub.load_state_dict_from_url(
            url, model_dir=str(cache_dir), check_hash=True
        )

    # Verify downloaded file
    if not verify_hash(weights_path, expected_hash):
        weights_path.unlink()
        raise ValueError(f"Downloaded file hash mismatch for {model_name}")

    print(f"Successfully downloaded to: {weights_path}")
    return weights_path


def verify_hash(filepath: Path, expected_hash: str) -> bool:
    """
    Verify SHA256 hash of a file.

    Args:
        filepath: Path to the file
        expected_hash: Expected SHA256 hash

    Returns:
        True if hash matches, False otherwise
    """
    sha256 = hashlib.sha256()

    with filepath.open("rb") as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            sha256.update(chunk)

    actual_hash = sha256.hexdigest()
    return actual_hash == expected_hash


def load_pretrained_weights(
    model: torch.nn.Module,
    model_name: str,
    num_classes: int = 1000,
    cache_dir: Optional[Path] = None,
    strict: bool = False,
) -> None:
    """
    Load pretrained weights into a model.

    Automatically handles the case where num_classes differs from 1000
    (the original ImageNet classes).

    Args:
        model: ResNet model instance
        model_name: Name of the model (e.g., 'resnet50')
        num_classes: Number of classes in the target model
        cache_dir: Optional custom cache directory
        strict: If True, strictly load state dict (will fail on mismatch)
    """
    if model_name not in PYTORCH_MODEL_URLS:
        raise ValueError(f"Unknown model: {model_name}")

    # Download or get cached weights
    weights_path = download_weights(model_name, cache_dir)

    # Load state dict
    state_dict = torch.load(weights_path, map_location="cpu")

    # Handle different number of classes
    if num_classes != 1000:
        # Remove the FC layer weights if num_classes differs
        state_dict.pop("fc.weight", None)
        state_dict.pop("fc.bias", None)
        print(f"FC layer randomly initialized for {num_classes} classes")
    else:
        print("All layers loaded with pretrained weights")

    # Load into model
    model.load_state_dict(state_dict, strict=strict)


def list_available_models() -> Dict[str, Dict[str, str]]:
    """
    List all available pretrained models.

    Returns:
        Dictionary with model names and their info
    """
    return {
        name: {
            "url": info["url"],
            "hash": info["hash"][:16] + "...",  # Truncated for display
        }
        for name, info in PYTORCH_MODEL_URLS.items()
    }


def clear_cache(model_name: Optional[str] = None, cache_dir: Optional[Path] = None) -> None:
    """
    Clear cached pretrained weights.

    Args:
        model_name: Specific model to clear, or None for all
        cache_dir: Optional custom cache directory
    """
    if cache_dir is None:
        cache_dir = get_cache_dir()

    if model_name:
        if model_name not in PYTORCH_MODEL_URLS:
            raise ValueError(f"Unknown model: {model_name}")
        weights_path = get_weights_path(model_name, cache_dir)
        if weights_path.exists():
            weights_path.unlink()
            print(f"Cleared cached weights for {model_name}")
    else:
        # Clear all cached weights
        for file in cache_dir.glob("resnet*.pth"):
            file.unlink()
            print(f"Cleared: {file.name}")
