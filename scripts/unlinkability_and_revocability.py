# Unlinkability (D_sys) and revocability (100 renewed seeds) evaluation (Sec. V-B, V-C & Fig. 6).
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.evaluateUnlinkability import evaluateUnlinkability
from experiments.evaluateRevocability import evaluateRevocability
from src.pob_hashing import encode as pob_encode, query_weights as pob_query_weights

# Configuration
DATA_DIR = Path(os.environ.get("POB_DATA_DIR", "data"))
OUT_DIR = Path(os.environ.get("POB_OUT_DIR", "outputs"))
DATASETS = (
    tuple(os.environ["POB_DATASETS"].split(","))
    if "POB_DATASETS" in os.environ
    else ("LFW",)  # full four datasets: ("LFW", "CASIA-WebFace", "ColorFeret", "FEI")
)
SEEDS = (101, 102, 103, 104, 105)
BETA = 0.78
L = 2048
R0 = 0.65
N_RENEWALS = 100
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    t0 = time.perf_counter()
    res_dir = OUT_DIR / "results"
    fig_dir = OUT_DIR / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for ds in DATASETS:
        d = torch.load(DATA_DIR / f"{ds}.pt", map_location="cpu", weights_only=True).float()
        ni, ns, dim = d.shape
        mask_g = ~np.eye(ns, dtype=bool)
        mask_i = ~np.eye(ni, dtype=bool)
        flat = d.reshape(-1, dim).to(DEVICE)
        first_imgs = d[:, 0, :].to(DEVICE)

        dsys_w_list, dsys_h_list = [], []
        stats_first = None
        ii, jj = np.triu_indices(ni, k=1)

        for s in SEEDS:
            seed_a, seed_b = s, s + 10_000
            c_a = pob_encode(flat, beta=BETA, L=L, seed=seed_a).float()
            w_a, cbar_a = pob_query_weights(flat, beta=BETA, L=L, seed=seed_a, r0=R0)
            c_b = pob_encode(flat, beta=BETA, L=L, seed=seed_b).float()
            w_b, cbar_b = pob_query_weights(flat, beta=BETA, L=L, seed=seed_b, r0=R0)

            mated_w = (0.5 + ((c_a - cbar_b[None, :]) * w_b).sum(dim=-1)).cpu().numpy()
            c_a0 = c_a.reshape(ni, ns, -1)[:, 0, :]
            w_b0 = w_b.reshape(ni, ns, -1)[:, 0, :]
            nonmated_w = (0.5 + (c_a0 - cbar_b[None, :]) @ w_b0.T).cpu().numpy()[ii, jj]

            mated_h = (c_a == c_b).float().mean(dim=-1).cpu().numpy()
            c_b0 = c_b.reshape(ni, ns, -1)[:, 0, :]
            cross_h = (((c_a0 * 2.0 - 1.0) @ (c_b0 * 2.0 - 1.0).T + float(L)) / (2.0 * float(L))).cpu().numpy()
            nonmated_h = cross_h[ii, jj]

            ds_label = "Color FERET" if ds == "ColorFeret" else ds
            fig_u_w = str(fig_dir / f"unlink_weighted_{ds}.png") if s == SEEDS[0] else None
            fig_u_h = str(fig_dir / f"unlink_hamming_{ds}.png") if s == SEEDS[0] else None
            dsys_w_list.append(evaluateUnlinkability(mated_w, nonmated_w, figureTitle=f"{ds_label} (PoB Weighted)", figureFile=fig_u_w))
            dsys_h_list.append(evaluateUnlinkability(mated_h, nonmated_h, figureTitle=f"{ds_label} (PoB)", figureFile=fig_u_h))

            if s == SEEDS[0]:
                S_a = (0.5 + (c_a - cbar_a[None, :]) @ w_a.T).cpu().numpy().reshape(ni, ns, ni, ns)
                gen_w = S_a[np.arange(ni), :, np.arange(ni), :][:, mask_g].reshape(-1)
                imp_w = S_a.transpose(0, 2, 1, 3)[mask_i].reshape(-1)

                c_base = pob_encode(first_imgs, beta=BETA, L=L, seed=seed_a).float()
                revoc_w_list, revoc_h_list = [], []
                for k in range(N_RENEWALS):
                    rseed = seed_a + 20_000 + k
                    c_new = pob_encode(first_imgs, beta=BETA, L=L, seed=rseed).float()
                    w_new, cbar_new = pob_query_weights(first_imgs, beta=BETA, L=L, seed=rseed, r0=R0)
                    revoc_w_list.append((0.5 + ((c_base - cbar_new[None, :]) * w_new).sum(dim=-1)).cpu().numpy())
                    revoc_h_list.append((c_base == c_new).float().mean(dim=-1).cpu().numpy())
                revoc_w = np.concatenate(revoc_w_list)
                revoc_h = np.concatenate(revoc_h_list)
                evaluateRevocability(
                    revoc_w, imp_w, gen_w,
                    figureTitle=f"{ds_label} Revocability (PoB)",
                    figureFile=str(fig_dir / f"revoc_weighted_{ds}.png"),
                )
                stats_first = {
                    "mated_w_mean": float(mated_w.mean()), "mated_w_std": float(mated_w.std()),
                    "nonmated_w_mean": float(nonmated_w.mean()), "nonmated_w_std": float(nonmated_w.std()),
                    "revoc_w_mean": float(revoc_w.mean()), "revoc_w_std": float(revoc_w.std()),
                    "gen_w_mean": float(gen_w.mean()), "gen_w_std": float(gen_w.std()),
                    "imp_w_mean": float(imp_w.mean()), "imp_w_std": float(imp_w.std()),
                    "mated_h_mean": float(mated_h.mean()), "nonmated_h_mean": float(nonmated_h.mean()),
                    "revoc_h_mean": float(revoc_h.mean()),
                }

        results[ds] = {
            "dsys_weighted_mean": float(np.mean(dsys_w_list)),
            "dsys_weighted_std": float(np.std(dsys_w_list)),
            "dsys_weighted_per_seed": dsys_w_list,
            "dsys_hamming_mean": float(np.mean(dsys_h_list)),
            "dsys_hamming_std": float(np.std(dsys_h_list)),
            "dsys_hamming_per_seed": dsys_h_list,
            "first_seed_distributions": stats_first,
        }
        print(
            f"{ds:14s} | D_sys(Weighted)={np.mean(dsys_w_list):.4f}+/-{np.std(dsys_w_list):.4f} "
            f"| D_sys(Binary)={np.mean(dsys_h_list):.4f}+/-{np.std(dsys_h_list):.4f} "
            f"| Revoc={stats_first['revoc_w_mean']:.4f} vs Imp={stats_first['imp_w_mean']:.4f} vs Gen={stats_first['gen_w_mean']:.4f}"
        )

    out_path = res_dir / "unlinkability_and_revocability.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path} & figures in {fig_dir} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
