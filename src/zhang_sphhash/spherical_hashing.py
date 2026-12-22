from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SphericalHashingModel:
    pivots: np.ndarray
    radii: np.ndarray
    permutation: np.ndarray
    params: dict

    def encode(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float32)
        was_1d = x.ndim == 1
        if was_1d:
            x = x[None, :]
        if x.ndim != 2:
            raise ValueError(f"features must be 1D or 2D, got {x.shape}")
        if x.shape[1] != self.permutation.shape[0]:
            raise ValueError(f"features must have dim {self.permutation.shape[0]}, got {x.shape[1]}")
        permuted = x[:, self.permutation]
        distances = _squared_distances(permuted, self.pivots)
        codes = (distances <= (self.radii[None, :] ** 2)).astype(np.uint8)
        return codes[0] if was_1d else codes

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            pivots=self.pivots,
            radii=self.radii,
            permutation=self.permutation,
            params=np.array([self.params], dtype=object),
        )

    @classmethod
    def load(cls, path: str) -> "SphericalHashingModel":
        data = np.load(path, allow_pickle=True)
        return cls(
            pivots=data["pivots"].astype(np.float32, copy=False),
            radii=data["radii"].astype(np.float32, copy=False),
            permutation=data["permutation"].astype(np.int64, copy=False),
            params=dict(data["params"][0]),
        )


def _squared_distances(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    x_norm = np.sum(x * x, axis=1, keepdims=True)
    y_norm = np.sum(y * y, axis=1, keepdims=True).T
    distances = x_norm + y_norm - 2.0 * (x @ y.T)
    return np.maximum(distances, 0.0, out=distances)


def _choose_balanced_radii(features: np.ndarray, pivots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    distances = _squared_distances(features, pivots)
    radii_sq = np.median(distances, axis=0).astype(np.float32)
    codes = distances <= radii_sq[None, :]
    return np.sqrt(np.maximum(radii_sq, 0.0)).astype(np.float32), codes


def train_spherical_hashing(
    features: np.ndarray,
    code_length: int = 1024,
    sample_size: int | str = "all",
    epsilon_mean: float = 0.05,
    epsilon_std: float = 0.075,
    max_iter: int = 25,
    seed: int = 42,
    permutation_seed: int | None = None,
) -> SphericalHashingModel:
    """Train Zhang et al.'s spherical hashing pivots and radii."""

    x = np.asarray(features, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"features must be [N, D], got {x.shape}")
    if code_length <= 0:
        raise ValueError("code_length must be positive")
    if x.shape[0] < 2:
        raise ValueError("at least two training vectors are required")
    if max_iter < 0:
        raise ValueError("max_iter must be non-negative")

    rng = np.random.default_rng(seed)
    perm_rng = np.random.default_rng(seed if permutation_seed is None else permutation_seed)
    permutation = perm_rng.permutation(x.shape[1]).astype(np.int64)
    x = x[:, permutation]

    n_samples = x.shape[0]
    if sample_size == "all":
        s = n_samples
    else:
        s = int(sample_size)
    if s <= 0:
        raise ValueError("sample_size must be positive or 'all'")

    indices = rng.integers(0, n_samples, size=(code_length, s))
    pivots = x[indices].mean(axis=1).astype(np.float32)
    target = n_samples / 4.0
    radii, codes = _choose_balanced_radii(x, pivots)

    last_avg_error = float("inf")
    last_std_error = float("inf")
    for iteration in range(max_iter):
        overlaps = (codes.astype(np.float32).T @ codes.astype(np.float32)).astype(np.float32)
        off_diag = ~np.eye(code_length, dtype=bool)
        pair_values = overlaps[off_diag]
        last_avg_error = float(np.mean(np.abs(pair_values - target)))
        last_std_error = float(np.std(pair_values))
        if last_avg_error <= epsilon_mean * target and last_std_error <= epsilon_std * target:
            break

        coeff = 0.5 * ((overlaps - target) / target)
        np.fill_diagonal(coeff, 0.0)
        row_sums = coeff.sum(axis=1, dtype=np.float32)
        pivot_delta = (row_sums[:, None] * pivots - coeff @ pivots) / float(code_length)
        pivots = (pivots + pivot_delta).astype(np.float32, copy=False)
        radii, codes = _choose_balanced_radii(x, pivots)
    else:
        iteration = max_iter

    return SphericalHashingModel(
        pivots=pivots.astype(np.float32, copy=False),
        radii=radii.astype(np.float32, copy=False),
        permutation=permutation,
        params={
            "code_length": int(code_length),
            "sample_size": "all" if sample_size == "all" else int(s),
            "epsilon_mean": float(epsilon_mean),
            "epsilon_std": float(epsilon_std),
            "max_iter": int(max_iter),
            "iterations": int(iteration),
            "seed": int(seed),
            "permutation_seed": int(seed if permutation_seed is None else permutation_seed),
            "avg_overlap_error": float(last_avg_error),
            "std_overlap_error": float(last_std_error),
        },
    )
