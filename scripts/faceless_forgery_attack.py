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
    else ("LFW", "CASIA-WebFace", "ColorFeret", "FEI")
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
        flat = d.reshape(-1, dim).to(DEVICE)

        rows = []
        for s in SEEDS:
            c_e = pob_encode(flat, beta=BETA, L=L, seed=s).float()
            w_q, c_bar = pob_query_weights(flat, beta=BETA, L=L, seed=s, r0=R0)
            _, rho = pob_project(flat[:1], beta=BETA, L=L, seed=s, layers=3)

            # Prior-centered weighted matcher
            S_cent = (0.5 + (c_e - c_bar[None, :]) @ w_q.T).cpu().numpy().reshape(ni, ns, ni, ns)
            gen_c = S_cent[np.arange(ni), :, np.arange(ni), :][:, mask_g].reshape(-1)
            imp_c = S_cent.transpose(0, 2, 1, 3)[mask_i].reshape(-1)
            res_c = evaluate_performance(gen_c, imp_c)
            thr_eer = res_c.eer_threshold
            thr_01 = float(np.quantile(imp_c, 0.999))
            thr_001 = float(np.quantile(imp_c, 0.9999))
            thr_0 = float(imp_c.max()) + 1e-7

            # Uncentered ablation (without c_bar subtraction)
            S_unc = (0.5 + (c_e - 0.5) @ w_q.T).cpu().numpy().reshape(ni, ns, ni, ns)
            gen_u = S_unc[np.arange(ni), :, np.arange(ni), :][:, mask_g].reshape(-1)
            imp_u = S_unc.transpose(0, 2, 1, 3)[mask_i].reshape(-1)
            res_u = evaluate_performance(gen_u, imp_u)
            thr_u_01 = float(np.quantile(imp_u, 0.999))

            # (i) Seed-only bias weight attack w*(c_bar)
            d_bias = c_bar - 0.5
            w_bias = d_bias / d_bias.abs().sum().clamp_min(1e-12)
            sc_wbias_c = (0.5 + ((c_e - c_bar[None, :]) @ w_bias)).cpu().numpy()
            sc_wbias_u = (0.5 + ((c_e - 0.5) @ w_bias)).cpu().numpy()

            # (ii) Zero-feature query z_q = 0
            w_z0, _ = pob_query_weights(torch.zeros((1, dim), device=DEVICE), beta=BETA, L=L, seed=s, r0=R0)
            sc_z0_c = (0.5 + ((c_e - c_bar[None, :]) @ w_z0[0])).cpu().numpy()

            # (iii) Forged c_0 = floor(rho) % 2
            c0 = torch.floor(rho).remainder(2).float()
            sc_c0_c = (0.5 + ((c0 - c_bar)[None, :] * w_q).sum(dim=-1)).cpu().numpy()
            sc_c0_ham = (c_e == c0[None, :]).float().mean(dim=-1).cpu().numpy()

            # (iv) Forged c^opt = (c_bar >= 0.5)
            c_opt = (c_bar >= 0.5).float()
            sc_copt_c = (0.5 + ((c_opt - c_bar)[None, :] * w_q).sum(dim=-1)).cpu().numpy()
            sc_copt_u = (0.5 + ((c_opt - 0.5)[None, :] * w_q).sum(dim=-1)).cpu().numpy()
            sc_copt_ham = (c_e == c_opt[None, :]).float().mean(dim=-1).cpu().numpy()

            rows.append({
                "seed": s,
                "eer_cent": res_c.eer * 100.0,
                "eer_uncent": res_u.eer * 100.0,
                "gen_mean": float(gen_c.mean()), "gen_std": float(gen_c.std()),
                "imp_mean": float(imp_c.mean()), "imp_std": float(imp_c.std()),
                "thr_eer": thr_eer, "thr_01": thr_01, "thr_001": thr_001, "thr_0": thr_0,
                "wbias_cent_mean": float(sc_wbias_c.mean()),
                "wbias_cent_asr01": float((sc_wbias_c >= thr_01).mean() * 100.0),
                "wbias_uncent_asr01": float((sc_wbias_u >= thr_u_01).mean() * 100.0),
                "z0_cent_asr01": float((sc_z0_c >= thr_01).mean() * 100.0),
                "c0_ham_mean": float(sc_c0_ham.mean()),
                "c0_cent_asr01": float((sc_c0_c >= thr_01).mean() * 100.0),
                "copt_ham_mean": float(sc_copt_ham.mean()),
                "copt_cent_asr01": float((sc_copt_c >= thr_01).mean() * 100.0),
                "copt_uncent_asr01": float((sc_copt_u >= thr_u_01).mean() * 100.0),
            })

        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "seed"}
        agg_std = {f"{k}_std": float(np.std([r[k] for r in rows])) for k in ("eer_cent", "eer_uncent", "wbias_cent_asr01")}
        results[ds] = {**agg, **agg_std, "per_seed": rows}
        print(
            f"{ds:14s} | EER(cent/uncent)={agg['eer_cent']:.3f}% / {agg['eer_uncent']:.3f}% "
            f"| c_opt PlainHam={agg['copt_ham_mean']:.4f} | Weighted ASR@0.1%: "
            f"c0={agg['c0_cent_asr01']:.2f}% c_opt={agg['copt_cent_asr01']:.2f}% "
            f"w*(c_bar)={agg['wbias_cent_asr01']:.2f}% (uncent={agg['wbias_uncent_asr01']:.2f}%)"
        )

    out_path = res_dir / "faceless_forgery_attack.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
