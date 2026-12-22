# Bit uniformity, analytical FAA complexity, and 1.524M-attempt brute-force simulation (Sec. V-D, V-E, Table VII & Fig. 7).
import json
import math
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binom
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.evaluatePerformance import evaluate_performance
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
N_RANDOM = 1000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def binary_entropy(p):
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def exact_binom_log2_sf(k, n_bits):
    sf = binom.sf(k - 1, n_bits, 0.5)
    if sf > 0:
        return float(math.log2(sf))
    ks = np.arange(k, n_bits + 1)
    lpmf = binom.logpmf(ks, n_bits, 0.5)
    m = float(lpmf.max())
    return float((m + math.log(float(np.exp(lpmf - m).sum()))) / math.log(2.0))


def main():
    t0 = time.perf_counter()
    res_dir = OUT_DIR / "results"
    fig_dir = OUT_DIR / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    results, pob_probs, bfa_plot_data = {}, {}, {}

    for ds_idx, ds in enumerate(DATASETS):
        d = torch.load(DATA_DIR / f"{ds}.pt", map_location="cpu", weights_only=True).float()
        d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        ni, ns, dim = d.shape
        mask_g = ~np.eye(ns, dtype=bool)
        mask_i = ~np.eye(ni, dtype=bool)
        iu, ju = np.triu_indices(ns, k=1)
        ii, jj = np.triu_indices(ni, k=1)
        flat = d.reshape(-1, dim).to(DEVICE)

        # Bit distribution: stolen-token (shared seed) vs. independent per-user seeds
        p_stolen = pob_encode(flat, beta=BETA, L=L, seed=SEEDS[0]).float().cpu().numpy().mean(axis=0)
        c_indep = torch.cat(
            [pob_encode(d[u].to(DEVICE), beta=BETA, L=L, seed=SEEDS[0] + u).float() for u in range(ni)],
            dim=0,
        )
        p_indep = c_indep.cpu().numpy().mean(axis=0)
        pob_probs[ds] = (p_stolen, p_indep)

        w_rows, h_rows = [], []
        bfa_stats = None
        for s in SEEDS:
            c_e = pob_encode(flat, beta=BETA, L=L, seed=s).float()
            w_q, c_bar = pob_query_weights(flat, beta=BETA, L=L, seed=s, r0=R0)

            S_w = (0.5 + (c_e - c_bar[None, :]) @ w_q.T).cpu().numpy().reshape(ni, ns, ni, ns)
            gen_w = S_w[np.arange(ni), :, np.arange(ni), :][:, mask_g].reshape(-1)
            imp_w = S_w.transpose(0, 2, 1, 3)[mask_i].reshape(-1)
            t_w_eer = evaluate_performance(gen_w, imp_w).eer_threshold
            t_w_01 = float(np.quantile(imp_w, 0.999))
            t_w_001 = float(np.quantile(imp_w, 0.9999))
            t_w_0 = float(imp_w.max())

            w_l2_sq = float((w_q ** 2).sum(dim=-1).mean().item())
            sigma_rand = 0.5 * math.sqrt(w_l2_sq)
            L_eff = 1.0 / w_l2_sq

            def gauss_log2_sf(thr):
                z = (thr - 0.5) / sigma_rand
                val = 0.5 * math.erfc(z / math.sqrt(2.0))
                if val > 1e-300:
                    return math.log2(val)
                return -(z * z) / (2.0 * math.log(2.0)) - math.log2(z * math.sqrt(2.0 * math.pi))

            def hoeffding_log2(thr):
                delta = max(thr - 0.5, 0.0)
                return -(2.0 * delta * delta / w_l2_sq) / math.log(2.0)

            w_rows.append({
                "seed": s, "L_eff": L_eff, "sigma_rand": sigma_rand,
                "thr_eer": t_w_eer, "thr_01": t_w_01, "thr_001": t_w_001, "thr_0": t_w_0,
                "gauss_log2_eer": gauss_log2_sf(t_w_eer),
                "gauss_log2_01": gauss_log2_sf(t_w_01),
                "gauss_log2_001": gauss_log2_sf(t_w_001),
                "gauss_log2_0": gauss_log2_sf(t_w_0),
                "hoeffding_log2_eer": hoeffding_log2(t_w_eer),
                "hoeffding_log2_01": hoeffding_log2(t_w_01),
                "hoeffding_log2_001": hoeffding_log2(t_w_001),
                "hoeffding_log2_0": hoeffding_log2(t_w_0),
            })

            b = c_e * 2.0 - 1.0
            S_h = ((b @ b.T + L) / (2.0 * L)).cpu().numpy().reshape(ni, ns, ni, ns)
            gen_h = S_h[np.arange(ni)[:, None], iu[None, :], np.arange(ni)[:, None], ju[None, :]].reshape(-1)
            imp_h = S_h[ii, :, jj, :].reshape(-1)
            t_h_eer = evaluate_performance(gen_h, imp_h).eer_threshold
            t_h_01 = float(np.quantile(imp_h, 0.999))
            t_h_001 = float(np.quantile(imp_h, 0.9999))
            t_h_0 = float(imp_h.max())
            h_rec = {"seed": s, "thr_eer": t_h_eer, "thr_01": t_h_01, "thr_001": t_h_001, "thr_0": t_h_0}
            for tag, thr in (("eer", t_h_eer), ("01", t_h_01), ("001", t_h_001), ("0", t_h_0)):
                k = int(math.floor(thr * L + 1e-9)) + 1
                h_rec[f"k_{tag}"] = k
                h_rec[f"binom_log2_{tag}"] = exact_binom_log2_sf(k, L)
                h_rec[f"entropy_log2_{tag}"] = -L * (1.0 - binary_entropy(k / L))
            h_rows.append(h_rec)

            if s == SEEDS[0]:
                # Weighted Hamming brute-force: 1,000 random unit-norm query features per enrolled template
                c_cent = c_e - c_bar[None, :]
                g_bf = torch.Generator(device=DEVICE).manual_seed(202600 + ds_idx * 100 + 1)
                bf_chunks = []
                batch_t = 12
                for start in range(0, ni * ns, batch_t):
                    end = min(start + batch_t, ni * ns)
                    bsz = end - start
                    rx = torch.randn((bsz * N_RANDOM, dim), generator=g_bf, device=DEVICE, dtype=torch.float32)
                    rx = rx / rx.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    rw_q, _ = pob_query_weights(rx, beta=BETA, L=L, seed=s, r0=R0)
                    rw_q = rw_q.view(bsz, N_RANDOM, L)
                    scores = 0.5 + torch.einsum("bl,bnl->bn", c_cent[start:end], rw_q)
                    bf_chunks.append(scores.reshape(-1).cpu().numpy())
                bf_w = np.concatenate(bf_chunks)

                # Plain Hamming brute-force: 1,000 random binary templates vs. all enrolled templates
                g_h = torch.Generator(device=DEVICE).manual_seed(202600 + ds_idx * 100 + 2)
                rand_c = torch.randint(0, 2, (N_RANDOM, L), generator=g_h, device=DEVICE, dtype=torch.float32)
                bf_h = (((rand_c * 2.0 - 1.0) @ b.T + L) / (2.0 * L)).reshape(-1).cpu().numpy()

                bfa_stats = {
                    "n_attempts": int(bf_w.size),
                    "weighted": {
                        "bf_mean": float(bf_w.mean()), "bf_std": float(bf_w.std()), "bf_max": float(bf_w.max()),
                        "imp_mean": float(imp_w.mean()), "imp_std": float(imp_w.std()),
                        "hits_eer": int((bf_w > t_w_eer).sum()),
                        "hits_01": int((bf_w > t_w_01).sum()),
                        "hits_001": int((bf_w > t_w_001).sum()),
                        "hits_0": int((bf_w > t_w_0).sum()),
                        "thr_eer": t_w_eer, "thr_01": t_w_01, "thr_001": t_w_001, "thr_0": t_w_0,
                    },
                    "hamming": {
                        "bf_mean": float(bf_h.mean()), "bf_std": float(bf_h.std()), "bf_max": float(bf_h.max()),
                        "imp_mean": float(imp_h.mean()), "imp_std": float(imp_h.std()),
                        "hits_eer": int((bf_h > t_h_eer).sum()),
                        "hits_01": int((bf_h > t_h_01).sum()),
                        "hits_001": int((bf_h > t_h_001).sum()),
                        "hits_0": int((bf_h > t_h_0).sum()),
                        "thr_eer": t_h_eer, "thr_01": t_h_01, "thr_001": t_h_001, "thr_0": t_h_0,
                    },
                }
                bfa_plot_data[ds] = (bf_w, imp_w, gen_w, t_w_0)

        w_avg = {k: float(np.mean([r[k] for r in w_rows])) for k in w_rows[0] if k != "seed"}
        h_avg = {k: float(np.mean([r[k] for r in h_rows])) for k in h_rows[0] if k != "seed"}
        t_faa_avg = int(math.floor(h_avg["thr_0"] * L + 1e-9)) + 1
        faa_log2_comp = -exact_binom_log2_sf(t_faa_avg, L)
        h_avg["t_avg_0"] = t_faa_avg
        h_avg["faa_log2_complexity"] = faa_log2_comp

        results[ds] = {
            "uniformity_stolen_token": {"mean": float(p_stolen.mean()), "std": float(p_stolen.std()), "min": float(p_stolen.min()), "max": float(p_stolen.max())},
            "uniformity_per_user_seed": {"mean": float(p_indep.mean()), "std": float(p_indep.std()), "min": float(p_indep.min()), "max": float(p_indep.max())},
            "weighted_faa_avg": w_avg,
            "hamming_faa_avg": h_avg,
            "bfa_simulation": bfa_stats,
        }
        print(
            f"{ds:14s} | Bit unif stolen={p_stolen.mean():.3f}+/-{p_stolen.std():.3f}, per-user={p_indep.mean():.3f}+/-{p_indep.std():.3f} "
            f"| FAA gamma_0^H={h_avg['thr_0']:.4f} t={t_faa_avg} (2^{faa_log2_comp:.1f}) "
            f"| BFA max={bfa_stats['weighted']['bf_max']:.3f} vs gamma_0={bfa_stats['weighted']['thr_0']:.3f} "
            f"(hits={bfa_stats['weighted']['hits_0']})"
        )

    out_path = res_dir / "brute_force_and_faa.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Bit uniformity histogram
    n_ds = len(DATASETS)
    pretty = {"LFW": "LFW", "CASIA-WebFace": "CASIA-WebFace", "ColorFeret": "Color FERET", "FEI": "FEI"}
    fig, axes = plt.subplots(1, n_ds, figsize=(3.5 * n_ds, 3.2), dpi=300, sharey=True)
    axes = [axes] if n_ds == 1 else list(axes)
    for ax, ds in zip(axes, DATASETS):
        p_stolen, p_indep = pob_probs[ds]
        ax.hist(p_stolen, bins=40, range=(0, 1), alpha=0.55, color="#1f77b4", density=True, label="Shared seed")
        ax.hist(p_indep, bins=40, range=(0, 1), alpha=0.70, color="#2ca02c", density=True, label="Per-user seed")
        ax.axvline(0.5, color="black", ls="--", lw=1.0)
        ax.set_title(pretty.get(ds, ds), fontsize=10.5)
        ax.set_xlabel(r"Empirical $\Pr(c_i = 1)$", fontsize=9.5)
        ax.grid(True, ls=":", alpha=0.35)
    axes[0].set_ylabel("Density", fontsize=10)
    axes[0].legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_bit_uniformity.png", dpi=300, bbox_inches="tight")
    plt.savefig(fig_dir / "fig_bit_uniformity.pdf", bbox_inches="tight")
    plt.close()

    # Brute-force vs. impostor vs. genuine distributions (Fig. 7)
    ncols = min(2, n_ds)
    nrows = math.ceil(n_ds / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 3.8 * nrows), dpi=300)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, ds in zip(axes_flat, DATASETS):
        bf_w, imp_w, gen_w, t_0 = bfa_plot_data[ds]
        ax.hist(bf_w, bins=80, density=True, alpha=0.50, color="#1f77b4", label=f"Brute-force ({bf_w.size:,})")
        ax.hist(imp_w, bins=80, density=True, alpha=0.50, color="#ff7f0e", label="Impostor (all-pairs)")
        ax.hist(gen_w, bins=80, density=True, alpha=0.45, color="#2ca02c", label="Genuine")
        ax.axvline(t_0, color="black", ls=":", lw=1.8, label=f"$\\gamma_{{0\\%}}={t_0:.3f}$")
        ax.set_title(pretty.get(ds, ds), fontsize=11)
        ax.set_xlabel("Reliability-Weighted Hamming Score $S$", fontsize=9.5)
        ax.set_ylabel("Density", fontsize=9.5)
        ax.set_xlim(0.42, 0.85)
        ax.grid(True, ls=":", alpha=0.35)
        ax.legend(loc="upper right", fontsize=8.5)
    for ax in axes_flat[len(DATASETS):]:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_bfa_impostor.png", dpi=300, bbox_inches="tight")
    plt.savefig(fig_dir / "fig_bfa_impostor.pdf", bbox_inches="tight")
    plt.close()

    print(f"\nSaved -> {out_path} & figures in {fig_dir} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
