from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hadamard import hadamard_matrix


def augment_features(features: np.ndarray) -> np.ndarray:
    """Concatenate each feature with its reversed copy as described by Zhang et al."""

    x = np.asarray(features, dtype=np.float32)
    was_1d = x.ndim == 1
    if was_1d:
        x = x[None, :]
    if x.ndim != 2:
        raise ValueError(f"features must be 1D or 2D, got {x.shape}")
    augmented = np.concatenate([x, x[:, ::-1]], axis=1)
    return augmented[0] if was_1d else augmented


def _connected_regions(binary: np.ndarray) -> int:
    """Count 4-connected regions in a square binary matrix."""

    grid = np.asarray(binary, dtype=np.uint8)
    visited = np.zeros(grid.shape, dtype=bool)
    regions = 0
    height, width = grid.shape
    for row in range(height):
        for col in range(width):
            if visited[row, col]:
                continue
            regions += 1
            value = grid[row, col]
            stack = [(row, col)]
            visited[row, col] = True
            while stack:
                r, c = stack.pop()
                for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
                    if 0 <= nr < height and 0 <= nc < width and not visited[nr, nc] and grid[nr, nc] == value:
                        visited[nr, nc] = True
                        stack.append((nr, nc))
    return regions


def cake_cutting_order(order: int) -> np.ndarray:
    """Order Hadamard rows by connected-region count after square reshaping."""

    if order <= 0 or order & (order - 1):
        raise ValueError("order must be a positive power of two")
    side = int(np.sqrt(order))
    if side * side != order:
        raise ValueError("order must be an even power of two so rows can form square matrices")

    h = hadamard_matrix(order, dtype=np.int8)
    counts = np.empty(order, dtype=np.int32)
    for idx, row in enumerate(h):
        counts[idx] = _connected_regions((row.reshape(side, side) > 0).astype(np.uint8))
    return np.lexsort((np.arange(order), counts)).astype(np.int64)


@dataclass
class PartialCakeCuttingTransform:
    input_dim: int = 512
    partial_dim: int = 512
    seed: int = 42
    column_indices: np.ndarray | None = None
    row_order: np.ndarray | None = None
    matrix: np.ndarray | None = None

    def __post_init__(self) -> None:
        augmented_dim = self.input_dim * 2
        if augmented_dim <= 0 or augmented_dim & (augmented_dim - 1):
            raise ValueError("2 * input_dim must be a positive power of two")
        side = int(np.sqrt(augmented_dim))
        if side * side != augmented_dim:
            raise ValueError("2 * input_dim must be an even power of two")
        if self.partial_dim <= 0 or self.partial_dim > augmented_dim:
            raise ValueError(f"partial_dim must be in [1, {augmented_dim}]")

        if self.row_order is None:
            self.row_order = cake_cutting_order(augmented_dim)
        else:
            self.row_order = np.asarray(self.row_order, dtype=np.int64)
            if self.row_order.shape != (augmented_dim,):
                raise ValueError(f"row_order must have shape ({augmented_dim},)")

        if self.column_indices is None:
            rng = np.random.default_rng(self.seed)
            self.column_indices = rng.choice(augmented_dim, size=self.partial_dim, replace=False).astype(np.int64)
        else:
            self.column_indices = np.asarray(self.column_indices, dtype=np.int64)
            if self.column_indices.shape != (self.partial_dim,):
                raise ValueError(f"column_indices must have shape ({self.partial_dim},)")
            if np.any(self.column_indices < 0) or np.any(self.column_indices >= augmented_dim):
                raise ValueError("column_indices contain values outside the augmented dimension")

        if self.matrix is None:
            h = hadamard_matrix(augmented_dim, normalize=True, dtype=np.float32)
            cake = h[self.row_order]
            self.matrix = cake[:, self.column_indices].astype(np.float32, copy=False)
        else:
            self.matrix = np.asarray(self.matrix, dtype=np.float32)
            if self.matrix.shape != (augmented_dim, self.partial_dim):
                raise ValueError(f"matrix must have shape ({augmented_dim}, {self.partial_dim})")

    def transform(self, features: np.ndarray) -> np.ndarray:
        augmented = augment_features(features)
        return (augmented @ self.matrix).astype(np.float32, copy=False)

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            input_dim=np.array(self.input_dim),
            partial_dim=np.array(self.partial_dim),
            seed=np.array(self.seed),
            column_indices=self.column_indices,
            row_order=self.row_order,
            matrix=self.matrix,
        )

    @classmethod
    def load(cls, path: str) -> "PartialCakeCuttingTransform":
        data = np.load(path)
        return cls(
            input_dim=int(data["input_dim"]),
            partial_dim=int(data["partial_dim"]),
            seed=int(data["seed"]),
            column_indices=data["column_indices"],
            row_order=data["row_order"],
            matrix=data["matrix"],
        )
