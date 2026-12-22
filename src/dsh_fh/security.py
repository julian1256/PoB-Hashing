import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from evaluation import jaccard_xnor_similarity

from .experiment import DSHFHRunResult


def unlinkability_dsys(mated_scores: np.ndarray, non_mated_scores: np.ndarray, omega: float = 1.0, n_bins: int = 100):
    mated_scores = np.asarray(mated_scores, dtype=np.float32)
    non_mated_scores = np.asarray(non_mated_scores, dtype=np.float32)
    edges = np.linspace(
        min(float(mated_scores.min()), float(non_mated_scores.min())),
        max(float(mated_scores.max()), float(non_mated_scores.max())),
        num=n_bins + 1,
    )
    centers = (edges[1:] + edges[:-1]) / 2
    y1 = np.histogram(mated_scores, bins=edges, density=True)[0]
    y2 = np.histogram(non_mated_scores, bins=edges, density=True)[0]
    lr = np.divide(y1, y2, out=np.ones_like(y1), where=y2 != 0)
    d = 2 * (omega * lr / (1 + omega * lr)) - 1
    d[omega * lr <= 1] = 0
    return float(np.trapezoid(x=centers, y=d * y1)), centers, d


def plot_score_distributions(groups: dict[str, np.ndarray], path: str | Path, title: str) -> None:
    plt.figure(figsize=(7, 5))
    for label, scores in groups.items():
        plt.hist(scores, bins=80, density=True, histtype="step", linewidth=1.8, label=label)
    plt.xlabel("Score")
    plt.ylabel("Density")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _first_sample_per_identity(result: DSHFHRunResult):
    labels = result.query_labels
    selected = []
    for label in np.unique(labels):
        selected.append(int(np.where(labels == label)[0][0]))
    return np.array(selected, dtype=np.int64)


def revocability_scores(result: DSHFHRunResult, num_keys: int = 100):
    indices = _first_sample_per_identity(result)
    labels = result.query_labels[indices]
    seeds = result.query_seeds[indices]

    all_templates = []
    for i in range(num_keys):
        keys = result.hasher.generate_keys(len(indices), seed=result.seed + 200_000 + i)
        all_templates.append(result.hasher.make_templates(keys, seeds))
    all_templates = np.stack(all_templates, axis=1)

    mated = []
    for identity_idx in range(all_templates.shape[0]):
        base = all_templates[identity_idx, 0]
        mated.extend(jaccard_xnor_similarity(base[None, :], all_templates[identity_idx, 1:]).tolist())
    mated = np.asarray(mated, dtype=np.float32)

    first_issue = all_templates[:, 0, :]
    same = labels[:, None] == labels[None, :]
    pair_scores = jaccard_xnor_similarity(first_issue[:, None, :], first_issue[None, :, :])
    imposter = pair_scores[~same].astype(np.float32)

    # Same key, different sample within identity where available.
    genuine = result.metrics.genuine_scores[result.metrics.genuine_scores < 1.0]
    if genuine.size == 0:
        genuine = result.metrics.genuine_scores
    return {"mated_imposter": mated, "imposter": imposter, "genuine": genuine.astype(np.float32)}


def unlinkability_scores(result: DSHFHRunResult, num_keys: int = 2):
    rev = revocability_scores(result, num_keys=max(num_keys, 2))
    return rev["mated_imposter"], rev["imposter"]


def brute_force_scores(result: DSHFHRunResult, attempts_per_template: int = 500, chunk_templates: int = 64):
    rng = np.random.default_rng(result.seed + 300_000)
    templates = result.enrollment.templates
    chunks = []
    for start in range(0, templates.shape[0], chunk_templates):
        end = min(start + chunk_templates, templates.shape[0])
        attack = rng.integers(
            0,
            2,
            size=((end - start) * attempts_per_template, templates.shape[1]),
            dtype=np.uint8,
        )
        enrolled = np.repeat(templates[start:end], attempts_per_template, axis=0)
        chunks.append(jaccard_xnor_similarity(enrolled, attack).astype(np.float32))
    return np.concatenate(chunks)


def false_accept_complexity(result: DSHFHRunResult) -> dict:
    tau = float(result.metrics.eer_threshold)
    exponent = int(round(tau * result.enrollment.templates.shape[1]))
    return {
        "tau": tau,
        "code_length": int(result.enrollment.templates.shape[1]),
        "tau_times_l": exponent,
        "minimum_attack_complexity": f"2^{exponent}",
    }


def save_security_report(result: DSHFHRunResult, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rev = revocability_scores(result)
    plot_score_distributions(rev, out / "revocability.png", f"{result.dataset} revocability")

    mated, non_mated = unlinkability_scores(result)
    dsys, centers, d = unlinkability_dsys(mated, non_mated)
    np.savez_compressed(out / "unlinkability.npz", mated=mated, non_mated=non_mated, centers=centers, d=d)
    plot_score_distributions({"mated": mated, "non_mated": non_mated}, out / "unlinkability.png", f"{result.dataset} unlinkability")

    brute = brute_force_scores(result)
    np.savez_compressed(out / "brute_force.npz", brute_force=brute, imposter=result.metrics.imposter_scores)
    plot_score_distributions(
        {"brute_force": brute, "imposter": result.metrics.imposter_scores, "genuine": result.metrics.genuine_scores},
        out / "brute_force.png",
        f"{result.dataset} brute-force",
    )

    false_accept = false_accept_complexity(result)
    report = {
        "dataset": result.dataset,
        "unlinkability_dsys": dsys,
        "false_accept": false_accept,
        "revocability_counts": {k: int(v.size) for k, v in rev.items()},
        "brute_force_count": int(brute.size),
    }
    with open(out / "security.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return report
