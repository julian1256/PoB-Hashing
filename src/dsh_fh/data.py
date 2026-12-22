from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class TensorFeatureDataset:
    name: str
    tensor: np.ndarray
    train_features: np.ndarray
    test_features: np.ndarray
    test_labels: np.ndarray


def load_tensor_feature_dataset(path: str | Path, train_per_identity: int = 6) -> TensorFeatureDataset:
    """Load a [num_identities, num_samples, feature_dim] torch tensor dataset."""
    path = Path(path)
    tensor = torch.load(path, map_location="cpu")
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{path} must contain a torch.Tensor, got {type(tensor)!r}")
    if tensor.ndim != 3:
        raise ValueError(f"{path} must have shape [identities, samples, dim], got {tuple(tensor.shape)}")
    if tensor.shape != (127, 12, 512):
        raise ValueError(f"{path} must have shape [127, 12, 512], got {tuple(tensor.shape)}")
    if train_per_identity <= 0 or train_per_identity >= tensor.shape[1]:
        raise ValueError("train_per_identity must split the per-identity samples into non-empty train/test sets")

    data = tensor.detach().cpu().float().numpy()
    if not np.isfinite(data).all():
        raise ValueError(f"{path} contains non-finite feature values")

    num_identities, num_samples, _ = data.shape
    test_per_identity = num_samples - train_per_identity
    labels = np.arange(num_identities, dtype=np.int64)

    train_features = data[:, :train_per_identity, :].reshape(-1, data.shape[-1]).astype(np.float32, copy=False)
    test_features = data[:, train_per_identity:, :].reshape(-1, data.shape[-1]).astype(np.float32, copy=False)
    test_labels = np.repeat(labels, test_per_identity)

    return TensorFeatureDataset(
        name=path.stem,
        tensor=data,
        train_features=train_features,
        test_features=test_features,
        test_labels=test_labels,
    )
