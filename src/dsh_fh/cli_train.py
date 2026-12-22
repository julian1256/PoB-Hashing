import argparse
import json
from datetime import datetime
from pathlib import Path

from .experiment import dataset_paths, load_config_from_args, load_dataset_for_path
from .feature_hashing import FeatureHasher
from .dsh import train_dsh


def parse_args():
    parser = argparse.ArgumentParser(description="Train DSH projections for DSH-FH.")
    parser.add_argument("--data-root", default="datasets/tensor_data_127_12_512")
    parser.add_argument("--dataset", action="append", help="Dataset file name, e.g. LFW.pt. Repeatable.")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--code-length", type=int, default=1024)
    parser.add_argument("--q", type=int, default=2)
    parser.add_argument("--kmeans-iter", type=int, default=5)
    parser.add_argument("--adjacent-groups", type=int, default=3)
    parser.add_argument("--train-per-identity", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-clusters", type=int, default=None)
    parser.add_argument("--max-identities", type=int, default=None)
    parser.add_argument("--repetitions", type=int, default=1)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config_from_args(args)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_dir or f"checkpoints/dsh_fh_train_{timestamp}")
    out_root.mkdir(parents=True, exist_ok=True)

    for path in dataset_paths(args.data_root, args.dataset):
        dataset = load_dataset_for_path(path, config)
        dataset_dir = out_root / dataset.name
        dataset_dir.mkdir(parents=True, exist_ok=True)
        dsh_model = train_dsh(
            dataset.train_features,
            code_length=config.code_length,
            kmeans_iter=config.kmeans_iter,
            adjacent_groups=config.adjacent_groups,
            num_clusters=config.num_clusters,
            seed=config.seed,
        )
        hasher = FeatureHasher(
            feature_dim=dataset.train_features.shape[1],
            code_length=config.code_length,
            q=config.q,
            seed=config.seed,
        )
        dsh_model.save(str(dataset_dir / "dsh_model.npz"))
        hasher.save(str(dataset_dir / "feature_hasher.npz"))
        with open(dataset_dir / "params.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dataset": dataset.name,
                    "protocol": "first 6 samples per identity train DSH; last 6 samples used by eval",
                    "config": config.__dict__,
                    "dsh_params": dsh_model.params,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(f"Saved {dataset.name}: {dataset_dir}")


if __name__ == "__main__":
    main()
