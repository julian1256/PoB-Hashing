# Faceless forgery attack and prior-centering ablation (Sec. V-F).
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

from experiments.evaluatePerformance import evaluate_performance
from src.pob_hashing import encode as pob_encode, query_weights as pob_query_weights, _project as pob_project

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
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    t0 = time.perf_counter()
    res_dir = OUT_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    for ds in DATASETS:
        d = torch.load(DATA_DIR / f"{ds}.pt", map_location="cpu", weights_only=True).float()
        ni, ns, dim = d.shape
        mask_g = ~np.eye(ns, dtype=bool)
        mask_i = ~np.eye(ni, dtype=bool)
        ii, jj = np.triu_indices(ni, k=1)
        flat = d.reshape(-1, dim).to(DEVICE)

        rows = []
        for s in SEEDS:
            c_e = pob_encode(flat, beta=BETA, L=L, seed=s).float()
            w_q, c_bar = pob_query_weights(flat, beta=BETA, L=L, seed=s, r0=R0)
            _, rho = pob_project(flat[:1], beta=BETA, L=L, seed=s, layers=3)

            # Plain Hamming empirical zero-FAR threshold (gamma_{0%}^H)
            b = c_e * 2.0 - 1.0
            S_h = ((b @ b.T + L) / (2.0 * L)).cpu().numpy().reshape(ni, ns, ni, ns)
            imp_h = S_h[ii, :, jj, :].reshape(-1)
            thr_h_0 = float(imp_h.max())

            # Prior-centered weighted matcher empirical zero-FAR threshold (gamma_{0%})
            S_cent = (0.5 + (c_e - c_bar[None, :]) @ w_q.T).cpu().numpy().reshape(ni, ns, ni, ns)
            gen_c = S_cent[np.arange(ni), :, np.arange(ni), :][:, mask_g].reshape(-1)
            imp_c = S_cent.transpose(0, 2, 1, 3)[mask_i].reshape(-1)
            res_c = evaluate_performance(gen_c, imp_c)
            thr_eer = res_c.eer_threshold
            thr_01 = float(np.quantile(imp_c, 0.999))
            thr_0 = float(imp_c.max())

            # Uncentered ablation (without c_bar subtraction)
            S_unc = (0.5 + (c_e - 0.5) @ w_q.T).cpu().numpy().reshape(ni, ns, ni, ns)
            gen_u = S_unc[np.arange(ni), :, np.arange(ni), :][:, mask_g].reshape(-1)
            imp_u = S_unc.transpose(0, 2, 1, 3)[mask_i].reshape(-1)
            res_u = evaluate_performance(gen_u, imp_u)
            thr_u_0 = float(imp_u.max())

            # Seed-only forged templates: C^0 = floor(rho) % 2, C^opt = I[c_bar >= 0.5]
            c0 = torch.floor(rho).remainder(2).float()
            c_opt = (c_bar >= 0.5).float()

            # Plain Hamming matching against genuine enrolled templates
            sc_c0_ham = (c_e == c0[None, :]).float().mean(dim=-1).cpu().numpy()
            sc_copt_ham = (c_e == c_opt[None, :]).float().mean(dim=-1).cpu().numpy()

            # Query-side injection into reliability-weighted matcher: w_i^{(q)} = (2*c_i - 1) / L
            w_c0 = (2.0 * c0 - 1.0) / L
            w_copt = (2.0 * c_opt - 1.0) / L
            sc_c0_q_c = (0.5 + ((c_e - c_bar[None, :]) @ w_c0)).cpu().numpy()
            sc_copt_q_c = (0.5 + ((c_e - c_bar[None, :]) @ w_copt)).cpu().numpy()
            sc_copt_q_u = (0.5 + ((c_e - 0.5) @ w_copt)).cpu().numpy()

            # Seed-only bias weight attack w*(c_bar) and zero-feature query z_q = 0
            d_bias = c_bar - 0.5
            w_bias = d_bias / d_bias.abs().sum().clamp_min(1e-12)
            sc_wbias_c = (0.5 + ((c_e - c_bar[None, :]) @ w_bias)).cpu().numpy()
            sc_wbias_u = (0.5 + ((c_e - 0.5) @ w_bias)).cpu().numpy()
            w_z0, _ = pob_query_weights(torch.zeros((1, dim), device=DEVICE), beta=BETA, L=L, seed=s, r0=R0)
            sc_z0_c = (0.5 + ((c_e - c_bar[None, :]) @ w_z0[0])).cpu().numpy()

            rows.append({
                "seed": s,
                "eer_cent": res_c.eer * 100.0,
                "eer_uncent": res_u.eer * 100.0,
                "thr_h_0": thr_h_0,
                "thr_0": thr_0,
                "thr_01": thr_01,
                "thr_eer": thr_eer,
                "c0_ham_mean": float(sc_c0_ham.mean()),
                "c0_ham_asr0": float((sc_c0_ham > thr_h_0).mean() * 100.0),
                "copt_ham_mean": float(sc_copt_ham.mean()),
                "copt_ham_asr0": float((sc_copt_ham > thr_h_0).mean() * 100.0),
                "c0_weighted_mean": float(sc_c0_q_c.mean()),
                "c0_weighted_asr0": float((sc_c0_q_c > thr_0).mean() * 100.0),
                "copt_weighted_mean": float(sc_copt_q_c.mean()),
                "copt_weighted_asr0": float((sc_copt_q_c > thr_0).mean() * 100.0),
                "copt_uncent_asr0": float((sc_copt_q_u > thr_u_0).mean() * 100.0),
                "wbias_cent_mean": float(sc_wbias_c.mean()),
                "wbias_cent_asr0": float((sc_wbias_c > thr_0).mean() * 100.0),
                "wbias_uncent_asr0": float((sc_wbias_u > thr_u_0).mean() * 100.0),
                "z0_cent_asr0": float((sc_z0_c > thr_0).mean() * 100.0),
            })

        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "seed"}
        agg_std = {f"{k}_std": float(np.std([r[k] for r in rows])) for k in ("eer_cent", "eer_uncent", "copt_ham_asr0")}
        results[ds] = {**agg, **agg_std, "per_seed": rows}
        print(
            f"{ds:14s} | gamma_0^H={agg['thr_h_0']:.4f} | C^0 PlainHam={agg['c0_ham_mean']:.4f} (ASR={agg['c0_ham_asr0']:.2f}%) "
            f"| C^opt PlainHam={agg['copt_ham_mean']:.4f} (ASR={agg['copt_ham_asr0']:.2f}%) "
            f"| Weighted @gamma_0={agg['thr_0']:.4f}: C^opt={agg['copt_weighted_asr0']:.2f}% "
            f"(uncent={agg['copt_uncent_asr0']:.2f}%), w*={agg['wbias_cent_asr0']:.2f}% (uncent={agg['wbias_uncent_asr0']:.2f}%)"
        )

    out_path = res_dir / "faceless_forgery_attack.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
