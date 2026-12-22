from dataclasses import dataclass

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances


@dataclass
class DSHModel:
    W: np.ndarray
    t: np.ndarray
    cluster_centers: np.ndarray
    cluster_weights: np.ndarray
    selected_scores: np.ndarray
    params: dict

    def encode(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float32)
        scores = features @ self.W.T
        return (scores > self.t[None, :]).astype(np.uint8)

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            W=self.W,
            t=self.t,
            cluster_centers=self.cluster_centers,
            cluster_weights=self.cluster_weights,
            selected_scores=self.selected_scores,
            params=np.array([self.params], dtype=object),
        )

    @classmethod
    def load(cls, path: str) -> "DSHModel":
        data = np.load(path, allow_pickle=True)
        return cls(
            W=data["W"],
            t=data["t"],
            cluster_centers=data["cluster_centers"],
            cluster_weights=data["cluster_weights"],
            selected_scores=data["selected_scores"],
            params=dict(data["params"][0]),
        )


def _candidate_pairs(centers: np.ndarray, r: int) -> list[tuple[int, int]]:
    distances = pairwise_distances(centers, metric="euclidean")
    np.fill_diagonal(distances, np.inf)
    pairs: set[tuple[int, int]] = set()
    for i in range(centers.shape[0]):
        neighbors = np.argpartition(distances[i], kth=min(r, centers.shape[0] - 2))[:r]
        for j in neighbors:
            a, b = sorted((int(i), int(j)))
            if a != b:
                pairs.add((a, b))
    return sorted(pairs)


def _balance_scores(W: np.ndarray, t: np.ndarray, centers: np.ndarray, weights: np.ndarray, chunk_size: int = 512):
    scores = np.empty(W.shape[0], dtype=np.float32)
    for start in range(0, W.shape[0], chunk_size):
        end = min(start + chunk_size, W.shape[0])
        side0 = centers @ W[start:end].T > t[start:end][None, :]
        p0 = side0.astype(np.float32).T @ weights.astype(np.float32)
        p1 = 1.0 - p0
        denom = np.maximum(p0, p1)
        scores[start:end] = np.divide(np.minimum(p0, p1), denom, out=np.zeros_like(p0), where=denom > 0)
    return scores


def train_dsh(
    features: np.ndarray,
    code_length: int = 1024,
    kmeans_iter: int = 5,
    adjacent_groups: int = 3,
    num_clusters: int | None = None,
    seed: int = 42,
) -> DSHModel:
    """Train density-sensitive hash projections from feature vectors."""
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2:
        raise ValueError(f"features must be [N, D], got {features.shape}")
    if code_length <= 0:
        raise ValueError("code_length must be positive")
    if adjacent_groups <= 0:
        raise ValueError("adjacent_groups must be positive")

    n_samples = features.shape[0]
    if num_clusters is None:
        num_clusters = min(n_samples, code_length)
    if not 2 <= num_clusters <= n_samples:
        raise ValueError(f"num_clusters must be in [2, {n_samples}], got {num_clusters}")

    kmeans = KMeans(
        n_clusters=num_clusters,
        max_iter=kmeans_iter,
        n_init=1,
        random_state=seed,
        algorithm="lloyd",
    )
    cluster_ids = kmeans.fit_predict(features)
    centers = kmeans.cluster_centers_.astype(np.float32, copy=False)
    counts = np.bincount(cluster_ids, minlength=num_clusters).astype(np.float32)
    weights = counts / counts.sum()

    pairs = _candidate_pairs(centers, adjacent_groups)
    if len(pairs) < code_length:
        raise ValueError(
            f"not enough DSH candidate projections ({len(pairs)}) for code_length={code_length}; "
            "increase adjacent_groups or reduce code_length"
        )

    W = np.empty((len(pairs), features.shape[1]), dtype=np.float32)
    t = np.empty(len(pairs), dtype=np.float32)
    for idx, (i, j) in enumerate(pairs):
        w = centers[i] - centers[j]
        midpoint = (centers[i] + centers[j]) * 0.5
        W[idx] = w
        t[idx] = float(midpoint @ w)

    balance = _balance_scores(W, t, centers, weights)
    selected = np.argsort(balance)[::-1][:code_length]

    return DSHModel(
        W=W[selected].astype(np.float32, copy=False),
        t=t[selected].astype(np.float32, copy=False),
        cluster_centers=centers,
        cluster_weights=weights,
        selected_scores=balance[selected].astype(np.float32, copy=False),
        params={
            "code_length": int(code_length),
            "kmeans_iter": int(kmeans_iter),
            "adjacent_groups": int(adjacent_groups),
            "num_clusters": int(num_clusters),
            "seed": int(seed),
        },
    )
