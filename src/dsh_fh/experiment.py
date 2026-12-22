import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from experiments.evaluatePerformance import (
    VerificationResult,
    evaluate_performance,
    jaccard_xnor_similarity,
    pairwise_protocol_masks,
    plot_roc,
)

from .data import TensorFeatureDataset, load_tensor_feature_dataset
from .dsh import DSHModel, train_dsh
from .feature_hashing import EnrollmentTemplates, FeatureHasher


DATASET_FILES = ("LFW.pt", "FEI.pt", "CASIA-WebFace.pt", "ColorFeret.pt")


@dataclass(frozen=True)
class ExperimentConfig:
    code_length: int = 1024
    q: int = 2
    kmeans_iter: int = 5
    adjacent_groups: int = 3
    train_per_identity: int = 6
    repetitions: int = 5
    seed: int = 42
    num_clusters: int | None = None
    max_identities: int | None = None


@dataclass
class DSHFHRunResult:
    dataset: str
    repetition: int
    seed: int
    metrics: VerificationResult
    train_seconds: float
    enroll_seconds_per_template: float
    verify_seconds_per_pair: float
    num_enroll: int
    num_query: int
    num_genuine_pairs: int
    num_imposter_pairs: int
    dsh_model: DSHModel
    hasher: FeatureHasher
    enrollment: EnrollmentTemplates
    query_codes: np.ndarray
    query_seeds: np.ndarray
    query_labels: np.ndarray


def subset_dataset(dataset: TensorFeatureDataset, max_identities: int | None) -> TensorFeatureDataset:
    if max_identities is None:
        return dataset
    if max_identities <= 1 or max_identities > dataset.tensor.shape[0]:
        raise ValueError(f"max_identities must be in [2, {dataset.tensor.shape[0]}], got {max_identities}")
    tensor = dataset.tensor[:max_identities]
    train_per_identity = dataset.train_features.shape[0] // dataset.tensor.shape[0]
    labels = np.arange(max_identities, dtype=np.int64)
    return TensorFeatureDataset(
        name=f"{dataset.name}_n{max_identities}",
        tensor=tensor,
        train_features=tensor[:, :train_per_identity, :].reshape(-1, tensor.shape[-1]).astype(np.float32),
        test_features=tensor[:, train_per_identity:, :].reshape(-1, tensor.shape[-1]).astype(np.float32),
        test_labels=np.repeat(labels, tensor.shape[1] - train_per_identity),
    )


def dataset_paths(data_root: str | Path, selected: list[str] | None = None) -> list[Path]:
    root = Path(data_root)
    names = selected or list(DATASET_FILES)
    paths = []
    for name in names:
        path = root / name
        if not path.exists():
            if selected:
                raise FileNotFoundError(path)
            continue
        paths.append(path)
    if not paths:
        raise FileNotFoundError(f"no dataset files found in {root}")
    return paths


def run_dsh_fh_once(
    dataset: TensorFeatureDataset,
    config: ExperimentConfig,
    repetition: int = 0,
    dsh_model: DSHModel | None = None,
    hasher: FeatureHasher | None = None,
) -> DSHFHRunResult:
    seed = config.seed + repetition
    if (dsh_model is None) != (hasher is None):
        raise ValueError("dsh_model and hasher must be provided together")
    start = time.perf_counter()
    if dsh_model is None:
        dsh_model = train_dsh(
            dataset.train_features,
            code_length=config.code_length,
            kmeans_iter=config.kmeans_iter,
            adjacent_groups=config.adjacent_groups,
            num_clusters=config.num_clusters,
            seed=seed,
        )
        hasher = FeatureHasher(
            feature_dim=dataset.train_features.shape[1],
            code_length=config.code_length,
            q=config.q,
            seed=seed,
        )
    train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    test_codes = dsh_model.encode(dataset.test_features)
    enrollment = hasher.enroll(
        dataset.test_features,
        test_codes,
        dataset.test_labels,
        key_seed=seed + 100_000,
    )
    query_seeds = hasher.permutation_seeds(dataset.test_features)
    enroll_seconds_per_template = (time.perf_counter() - start) / dataset.test_features.shape[0]

    scores = np.empty((dataset.test_features.shape[0], enrollment.templates.shape[0]), dtype=np.float32)
    start = time.perf_counter()
    for query_idx, (query_code, query_seed) in enumerate(zip(test_codes, query_seeds)):
        query_templates = hasher.query_templates_for_enrollment(query_code, query_seed, enrollment.encoded_keys)
        scores[query_idx] = jaccard_xnor_similarity(enrollment.templates, query_templates)
    verify_seconds_per_pair = (time.perf_counter() - start) / scores.size

    genuine_mask, imposter_mask = pairwise_protocol_masks(dataset.test_labels, enrollment.labels)
    genuine_scores = scores[genuine_mask]
    imposter_scores = scores[imposter_mask]
    metrics = evaluate_performance(genuine_scores, imposter_scores)

    return DSHFHRunResult(
        dataset=dataset.name,
        repetition=repetition,
        seed=seed,
        metrics=metrics,
        train_seconds=train_seconds,
        enroll_seconds_per_template=enroll_seconds_per_template,
        verify_seconds_per_pair=verify_seconds_per_pair,
        num_enroll=int(enrollment.templates.shape[0]),
        num_query=int(dataset.test_features.shape[0]),
        num_genuine_pairs=int(genuine_scores.size),
        num_imposter_pairs=int(imposter_scores.size),
        dsh_model=dsh_model,
        hasher=hasher,
        enrollment=enrollment,
        query_codes=test_codes,
        query_seeds=query_seeds,
        query_labels=dataset.test_labels,
    )


def raw_feature_baseline(dataset: TensorFeatureDataset) -> VerificationResult:
    """Evaluate unprotected feature matching with cosine similarity."""
    features = dataset.test_features.astype(np.float32, copy=False)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    normalized = np.divide(features, norms, out=np.zeros_like(features), where=norms > 0)
    scores = normalized @ normalized.T
    genuine_mask, imposter_mask = pairwise_protocol_masks(dataset.test_labels, dataset.test_labels)
    return evaluate_performance(scores[genuine_mask], scores[imposter_mask])


def _json_metrics(result: DSHFHRunResult, config: ExperimentConfig) -> dict:
    return {
        "dataset": result.dataset,
        "repetition": result.repetition,
        "seed": result.seed,
        "protocol": (
            "127 identities x 12 samples x 512 features; first 6 train DSH; "
            "last 6 use C(6,2) genuine pairs and all cross-identity imposter pairs"
        ),
        "config": asdict(config),
        "eer": result.metrics.eer,
        "eer_threshold": result.metrics.eer_threshold,
        "gar_at_far": {str(k): v for k, v in result.metrics.gar_at_far.items()},
        "train_seconds": result.train_seconds,
        "enroll_seconds_per_template": result.enroll_seconds_per_template,
        "verify_seconds_per_pair": result.verify_seconds_per_pair,
        "num_enroll": result.num_enroll,
        "num_query": result.num_query,
        "num_genuine_pairs": result.num_genuine_pairs,
        "num_imposter_pairs": result.num_imposter_pairs,
        "template_bytes": int(result.enrollment.templates.shape[1] / 8 + result.enrollment.encoded_keys.shape[1] / 8),
    }


def run_result_metrics(result: DSHFHRunResult, config: ExperimentConfig) -> dict:
    return _json_metrics(result, config)


def save_run_result(result: DSHFHRunResult, config: ExperimentConfig, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result.dsh_model.save(str(out / "dsh_model.npz"))
    result.hasher.save(str(out / "feature_hasher.npz"))
    np.savez_compressed(
        out / "scores.npz",
        genuine_scores=result.metrics.genuine_scores,
        imposter_scores=result.metrics.imposter_scores,
        thresholds=result.metrics.thresholds,
        fars=result.metrics.fars,
        gars=result.metrics.gars,
    )
    np.savetxt(
        out / "roc.csv",
        np.column_stack([result.metrics.thresholds, result.metrics.fars, result.metrics.gars]),
        delimiter=",",
        header="threshold,far,gar",
        comments="",
    )
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(run_result_metrics(result, config), f, indent=2, ensure_ascii=False)
    plot_roc(result.metrics, out / "roc.png", title=f"{result.dataset} repetition {result.repetition}")


def baseline_metrics_dict(metrics: VerificationResult) -> dict:
    return {
        "baseline_eer": metrics.eer,
        "baseline_eer_threshold": metrics.eer_threshold,
        "baseline_gar_at_far": {str(k): v for k, v in metrics.gar_at_far.items()},
        "baseline_protocol": (
            "cosine similarity on unprotected test features; genuine uses C(6,2) per identity; "
            "imposter uses all cross-identity test feature pairs"
        ),
    }


def save_baseline_result(dataset: TensorFeatureDataset, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics = raw_feature_baseline(dataset)
    np.savez_compressed(
        out / "raw_feature_baseline_scores.npz",
        genuine_scores=metrics.genuine_scores,
        imposter_scores=metrics.imposter_scores,
        thresholds=metrics.thresholds,
        fars=metrics.fars,
        gars=metrics.gars,
    )
    np.savetxt(
        out / "raw_feature_baseline_roc.csv",
        np.column_stack([metrics.thresholds, metrics.fars, metrics.gars]),
        delimiter=",",
        header="threshold,far,gar",
        comments="",
    )
    plot_roc(metrics, out / "raw_feature_baseline_roc.png", title=f"{dataset.name} raw feature baseline")
    result = baseline_metrics_dict(metrics)
    with open(out / "raw_feature_baseline.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result


def load_config_from_args(args) -> ExperimentConfig:
    return ExperimentConfig(
        code_length=args.code_length,
        q=args.q,
        kmeans_iter=args.kmeans_iter,
        adjacent_groups=args.adjacent_groups,
        train_per_identity=args.train_per_identity,
        repetitions=args.repetitions,
        seed=args.seed,
        num_clusters=args.num_clusters,
        max_identities=args.max_identities,
    )


def load_dataset_for_path(path: Path, config: ExperimentConfig) -> TensorFeatureDataset:
    dataset = load_tensor_feature_dataset(path, train_per_identity=config.train_per_identity)
    return subset_dataset(dataset, config.max_identities)
