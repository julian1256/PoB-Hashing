from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


@dataclass
class VerificationResult:
    eer: float
    eer_threshold: float
    gar_at_far: dict
    thresholds: np.ndarray
    fars: np.ndarray
    gars: np.ndarray
    genuine_scores: np.ndarray
    imposter_scores: np.ndarray


def jaccard_xnor_similarity(template1: np.ndarray, template2: np.ndarray) -> np.ndarray:
    """Paper-style Jaccard similarity using XNOR matches as the intersection."""
    a = np.asarray(template1, dtype=np.uint8)
    b = np.asarray(template2, dtype=np.uint8)
    matches = (a == b).sum(axis=-1).astype(np.float32)
    length = a.shape[-1]
    return matches / (2 * length - matches)


def pairwise_protocol_masks(
    query_labels: np.ndarray,
    enroll_labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return genuine within-identity masks and first-sample cross-identity imposters."""
    if len(query_labels) != len(enroll_labels):
        raise ValueError("pairwise protocol requires query and enrollment sets with matching order")
    query_labels = np.asarray(query_labels)
    enroll_labels = np.asarray(enroll_labels)
    if not np.array_equal(query_labels, enroll_labels):
        raise ValueError("pairwise protocol requires query/enrollment labels in the same order")

    same_label = query_labels[:, None] == enroll_labels[None, :]
    upper = np.triu(np.ones_like(same_label, dtype=bool), k=1)
    _, first_indices = np.unique(query_labels, return_index=True)
    first_indices = np.sort(first_indices)
    first_sample = np.zeros_like(query_labels, dtype=bool)
    first_sample[first_indices] = True
    first_pair = first_sample[:, None] & first_sample[None, :]
    return same_label & upper, (~same_label) & upper & first_pair


def plot_roc(metrics: VerificationResult, path: str | Path, title: str) -> None:
    plt.figure(figsize=(6, 5))
    plt.plot(metrics.fars, metrics.gars)
    plt.xscale("symlog", linthresh=1e-4)
    plt.xlabel("FAR")
    plt.ylabel("GAR")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def evaluate_performance(
    genuine_scores,
    imposter_scores,
    far_targets=(0.01, 0.001, 0.0001, 0),
) -> VerificationResult:
    """Sweep all candidate thresholds and return EER plus GAR at each FAR target.

    Acceptance rule is score >= threshold, so higher scores mean genuine.
    """

    genuine_scores = np.asarray(genuine_scores, dtype=np.float32)
    imposter_scores = np.asarray(imposter_scores, dtype=np.float32)
    if genuine_scores.size == 0 or imposter_scores.size == 0:
        raise ValueError("genuine_scores and imposter_scores must be non-empty")

    all_scores = np.unique(np.concatenate([genuine_scores, imposter_scores]))
    thresholds = np.r_[np.inf, all_scores[::-1], -np.inf].astype(np.float32)
    genuine_sorted = np.sort(genuine_scores)
    imposter_sorted = np.sort(imposter_scores)
    genuine_accepts = genuine_scores.size - np.searchsorted(genuine_sorted, thresholds, side="left")
    imposter_accepts = imposter_scores.size - np.searchsorted(imposter_sorted, thresholds, side="left")
    gars = (genuine_accepts / genuine_scores.size).astype(np.float32)
    fars = (imposter_accepts / imposter_scores.size).astype(np.float32)
    frrs = 1.0 - gars

    eer_idx = int(np.argmin(np.abs(fars - frrs)))
    eer = float((fars[eer_idx] + frrs[eer_idx]) * 0.5)
    gar_at_far = {}
    for target in far_targets:
        valid = np.where(fars <= target)[0]
        gar_at_far[float(target)] = float(gars[valid].max()) if valid.size else 0.0

    return VerificationResult(
        eer=eer,
        eer_threshold=float(thresholds[eer_idx]),
        gar_at_far=gar_at_far,
        thresholds=thresholds,
        fars=fars,
        gars=gars,
        genuine_scores=genuine_scores,
        imposter_scores=imposter_scores,
    )


if __name__ == "__main__":
    import argparse
    import sys

    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from experiments.matching import perform_match
    from src.pob_hashing import encode as pob_encode, match as pob_match

    parser = argparse.ArgumentParser(description="Quick verification check on a (N_id, N_sample, D) .pt tensor.")
    parser.add_argument("--data-path", type=str, required=True, help="Path to a .pt feature tensor of shape (N_id, N_sample, D).")
    args = parser.parse_args()

    data = torch.load(args.data_path, map_location="cpu", weights_only=True).float()
    pob_codes = pob_encode(data, seed=101, beta=0.78, L=2048)
    scores = perform_match(pob_codes, similarity_func=pob_match)
    result = evaluate_performance(scores["genuine"].numpy(), scores["imposter"].numpy())
    print("PoB (Plain Hamming)")
    print(f"EER: {result.eer:.4f} (threshold {result.eer_threshold:.4f})")
    for far, gar in result.gar_at_far.items():
        print(f"GAR@FAR={far}: {gar:.4f}")
