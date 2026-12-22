import argparse
import json
from datetime import datetime
from pathlib import Path

from .experiment import dataset_paths, load_config_from_args, load_dataset_for_path, run_dsh_fh_once
from .security import save_security_report


def parse_args():
    parser = argparse.ArgumentParser(description="Run DSH-FH security and privacy analyses.")
    parser.add_argument("--data-root", default="datasets/tensor_data_127_12_512")
    parser.add_argument("--dataset", action="append", help="Dataset file name, e.g. LFW.pt. Repeatable.")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--code-length", type=int, default=1024)
    parser.add_argument("--q", type=int, default=2)
    parser.add_argument("--kmeans-iter", type=int, default=5)
    parser.add_argument("--adjacent-groups", type=int, default=3)
    parser.add_argument("--train-per-identity", type=int, default=6)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-clusters", type=int, default=None)
    parser.add_argument("--max-identities", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config_from_args(args)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_dir or f"checkpoints/dsh_fh_security_{timestamp}")
    out_root.mkdir(parents=True, exist_ok=True)

    reports = []
    for path in dataset_paths(args.data_root, args.dataset):
        dataset = load_dataset_for_path(path, config)
        print(f"Security analysis {dataset.name}")
        result = run_dsh_fh_once(dataset, config, repetition=0)
        report = save_security_report(result, out_root / dataset.name)
        reports.append(report)
        print(
            f"  Dsys={report['unlinkability_dsys']:.6f}, "
            f"false accept={report['false_accept']['minimum_attack_complexity']}"
        )

    with open(out_root / "security_summary.json", "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2, ensure_ascii=False)
    print(f"Saved security run: {out_root}")


if __name__ == "__main__":
    main()
