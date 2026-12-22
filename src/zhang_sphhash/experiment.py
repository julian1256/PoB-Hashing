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

from dsh_fh.data import TensorFeatureDataset, load_tensor_feature_dataset
from dsh_fh.experiment import DATASET_FILES, baseline_metrics_dict, raw_feature_baseline, subset_dataset

from .cake_cutting import PartialCakeCuttingTransform
from .spherical_hashing import SphericalHashingModel, train_spherical_hashing


@dataclass(frozen=True)
class ExperimentConfig:
    code_length: int = 1024
    partial_dim: int = 512
    sample_size: str = "all"
    epsilon_mean: float = 0.05
    epsilon_std: float = 0.075
    max_iter: int = 25
    train_per_identity: int = 6
    repetitions: int = 5
    seed: int = 42
    max_identities: int | None = None


@dataclass
class ZhangSphHashRunResult:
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
    cake_transform: PartialCakeCuttingTransform
    sph_model: SphericalHashingModel
    enrollment_codes: np.ndarray
    query_codes: np.ndarray
    query_labels: np.ndarray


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


def load_dataset_for_path(path: Path, config: ExperimentConfig) -> TensorFeatureDataset:
    dataset = load_tensor_feature_dataset(path, train_per_identity=config.train_per_identity)
    return subset_dataset(dataset, config.max_identities)


def run_zhang_sphhash_once(
    dataset: TensorFeatureDataset,
    config: ExperimentConfig,
    repetition: int = 0,
    cake_transform: PartialCakeCuttingTransform | None = None,
    sph_model: SphericalHashingModel | None = None,
) -> ZhangSphHashRunResult:
    seed = config.seed + repetition
    if (cake_transform is None) != (sph_model is None):
        raise ValueError("cake_transform and sph_model must be provided together")
    start = time.perf_counter()
    if sph_model is None:
        cake_transform = PartialCakeCuttingTransform(
            input_dim=dataset.train_features.shape[1],
            partial_dim=config.partial_dim,
            seed=seed,
        )
        transformed_train = cake_transform.transform(dataset.train_features)
        sph_model = train_spherical_hashing(
            transformed_train,
            code_length=config.code_length,
            sample_size=config.sample_size,
            epsilon_mean=config.epsilon_mean,
            epsilon_std=config.epsilon_std,
            max_iter=config.max_iter,
            seed=seed,
            permutation_seed=seed + 100_000,
        )
    train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    transformed_test = cake_transform.transform(dataset.test_features)
    enrollment_codes = sph_model.encode(transformed_test)
    query_codes = sph_model.encode(transformed_test)
    enroll_seconds_per_template = (time.perf_counter() - start) / dataset.test_features.shape[0]

    start = time.perf_counter()
    scores = jaccard_xnor_similarity(query_codes[:, None, :], enrollment_codes[None, :, :])
    verify_seconds_per_pair = (time.perf_counter() - start) / scores.size

    genuine_mask, imposter_mask = pairwise_protocol_masks(dataset.test_labels, dataset.test_labels)
    genuine_scores = scores[genuine_mask]
    imposter_scores = scores[imposter_mask]
    metrics = evaluate_performance(genuine_scores, imposter_scores)

    return ZhangSphHashRunResult(
        dataset=dataset.name,
        repetition=repetition,
        seed=seed,
        metrics=metrics,
        train_seconds=train_seconds,
        enroll_seconds_per_template=enroll_seconds_per_template,
        verify_seconds_per_pair=verify_seconds_per_pair,
        num_enroll=int(enrollment_codes.shape[0]),
        num_query=int(query_codes.shape[0]),
        num_genuine_pairs=int(genuine_scores.size),
        num_imposter_pairs=int(imposter_scores.size),
        cake_transform=cake_transform,
        sph_model=sph_model,
        enrollment_codes=enrollment_codes,
        query_codes=query_codes,
        query_labels=dataset.test_labels,
    )


def run_result_metrics(result: ZhangSphHashRunResult, config: ExperimentConfig) -> dict:
    return {
        "dataset": result.dataset,
        "repetition": result.repetition,
        "seed": result.seed,
        "protocol": (
            "Zhang et al. Sphhash reproduction on tensor face features; first train_per_identity samples "
            "train spherical hashing, remaining samples use C(n,2) genuine pairs and all cross-identity imposter pairs"
        ),
        "config": asdict(config),
        "spherical_hashing": result.sph_model.params,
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
        "template_bytes": int(np.ceil(config.code_length / 8)),
    }


def save_run_result(result: ZhangSphHashRunResult, config: ExperimentConfig, out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result.cake_transform.save(str(out / "partial_cake_cutting.npz"))
    result.sph_model.save(str(out / "spherical_hashing.npz"))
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
    plot_roc(result.metrics, out / "roc.png", title=f"{result.dataset} Zhang Sphhash repetition {result.repetition}")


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
    plot_roc(metrics, out / "raw_feature_baseline_roc.png", title=f"{dataset.name} raw feature baseline")
    result = baseline_metrics_dict(metrics)
    with open(out / "raw_feature_baseline.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result
