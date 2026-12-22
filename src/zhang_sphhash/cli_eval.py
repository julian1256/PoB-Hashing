import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from evaluation import summarize_repetitions, write_dataset_summary

from .experiment import (
    ExperimentConfig,
    baseline_metrics_dict,
    dataset_paths,
    load_dataset_for_path,
    raw_feature_baseline,
    run_result_metrics,
    run_zhang_sphhash_once,
    save_baseline_result,
    save_run_result,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Zhang et al. Sphhash reproduction protocol.")
    parser.add_argument("--data-root", default="datasets/tensor_data_127_12_512")
    parser.add_argument("--dataset", action="append", help="Dataset file name, e.g. LFW.pt. Repeatable.")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--code-length", type=int, default=1024)
    parser.add_argument("--partial-dim", type=int, default=512)
    parser.add_argument("--sample-size", default="all", help="'all' or a positive integer.")
    parser.add_argument("--epsilon-mean", type=float, default=0.05)
    parser.add_argument("--epsilon-std", type=float, default=0.075)
    parser.add_argument("--max-iter", type=int, default=25)
    parser.add_argument("--train-per-identity", type=int, default=6)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-identities", type=int, default=None)
    parser.add_argument("--debug", action="store_true", help="Run evaluation without creating output files.")
    return parser.parse_args()


def _timestamp() -> str:
    return datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")


def _config_from_args(args) -> ExperimentConfig:
    return ExperimentConfig(
        code_length=args.code_length,
        partial_dim=args.partial_dim,
        sample_size=args.sample_size,
        epsilon_mean=args.epsilon_mean,
        epsilon_std=args.epsilon_std,
        max_iter=args.max_iter,
        train_per_identity=args.train_per_identity,
        repetitions=args.repetitions,
        seed=args.seed,
        max_identities=args.max_identities,
    )


def main():
    args = parse_args()
    config = _config_from_args(args)
    out_root = None
    if args.debug:
        print("Debug mode: evaluation results will not be written to disk.")
    else:
        out_root = Path(args.out_dir or f"checkpoints/zhang_sphhash_run_{_timestamp()}")
        out_root.mkdir(parents=True, exist_ok=True)

    all_summaries = []
    summary_rows = []
    paths = dataset_paths(args.data_root, args.dataset)
    if args.dataset is None:
        print(f"Available datasets: {', '.join(path.name for path in paths)}")
    for path in paths:
        dataset = load_dataset_for_path(path, config)
        dataset_dir = None if out_root is None else out_root / dataset.name
        if dataset_dir is not None:
            dataset_dir.mkdir(parents=True, exist_ok=True)
        print(f"Running {dataset.name}: train={dataset.train_features.shape}, test={dataset.test_features.shape}")
        if args.debug:
            baseline = baseline_metrics_dict(raw_feature_baseline(dataset))
        else:
            baseline = save_baseline_result(dataset, dataset_dir)
        print(
            f"  raw baseline: EER={baseline['baseline_eer']*100:.4f}% "
            f"GAR@0.01%={baseline['baseline_gar_at_far']['0.0001']*100:.4f}%"
        )

        metrics = []
        for rep in range(config.repetitions):
            result = run_zhang_sphhash_once(dataset, config, repetition=rep)
            if args.debug:
                metric = run_result_metrics(result, config)
            else:
                rep_dir = dataset_dir / f"rep_{rep:02d}"
                save_run_result(result, config, rep_dir)
                metric = json.loads((rep_dir / "metrics.json").read_text(encoding="utf-8"))
            metrics.append(metric)
            print(
                f"  rep {rep}: EER={metric['eer']*100:.4f}% "
                f"GAR@0.01%={metric['gar_at_far']['0.0001']*100:.4f}% "
                f"enroll={metric['enroll_seconds_per_template']*1000:.4f}ms"
            )

        if args.debug:
            summary = {"dataset": dataset.name, "repetitions": len(metrics), **summarize_repetitions(metrics)}
            summary.update(
                {
                    "baseline_eer": baseline["baseline_eer"],
                    "baseline_gar_at_far_0.0001": baseline["baseline_gar_at_far"]["0.0001"],
                }
            )
        else:
            summary = write_dataset_summary(dataset.name, metrics, dataset_dir, baseline=baseline)
        all_summaries.append(summary)
        summary_rows.append(summary)
        print(
            f"Summary {dataset.name}: EER={summary['eer_mean']*100:.4f}% +/- {summary['eer_std']*100:.4f}% "
            f"GAR@0.01%={summary['gar_at_far_0.0001_mean']*100:.4f}% "
            f"| raw EER={summary['baseline_eer']*100:.4f}% "
            f"raw GAR@0.01%={summary['baseline_gar_at_far_0.0001']*100:.4f}%"
        )

    if args.debug:
        print("Debug mode complete: no files or folders were created.")
    else:
        with open(out_root / "summary.json", "w", encoding="utf-8") as f:
            json.dump(all_summaries, f, indent=2, ensure_ascii=False)
        with open(out_root / "summary.csv", "w", newline="", encoding="utf-8") as f:
            fieldnames = sorted({key for row in summary_rows for key in row})
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Saved run: {out_root}")


if __name__ == "__main__":
    main()
