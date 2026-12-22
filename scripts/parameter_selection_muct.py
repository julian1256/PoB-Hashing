# Held-out parameter selection on MUCT: sweeps over beta, r0, and L (Sec. IV-C & Fig. 4).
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
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from experiments.evaluatePerformance import evaluate_performance
from src.numpy_impl import pob_encode_np, pob_query_weights_np
from src.pob_hashing import _project as pob_project

# Configuration
HELDOUT_PT = Path(os.environ.get("POB_HELDOUT_PT", "data/muct_heldout_127_12_512.pt"))
OUT_DIR = Path(os.environ.get("POB_OUT_DIR", "outputs"))
SEEDS = (101, 102, 103, 104, 105)
N_VICTIMS = 30
LABEL = "MUCT"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def eval_heldout_eer(feat_np, beta, L, r0, protocol="fvc"):
    ni, ns, dim = feat_np.shape
    flat = feat_np.reshape(-1, dim)
    iu, ju = np.triu_indices(ns, k=1)
    ii, jj = np.triu_indices(ni, k=1)
    mask_g = ~np.eye(ns, dtype=bool)
    mask_i = ~np.eye(ni, dtype=bool)
    eers = []
    for s in SEEDS:
        c_e = pob_encode_np(flat, beta=beta, L=L, seed=s).astype(np.float32)
        w_q, c_bar = pob_query_weights_np(flat, beta=beta, L=L, seed=s, r0=r0)
        S4 = (0.5 + (c_e - c_bar[None, :]) @ w_q.T).reshape(ni, ns, ni, ns)
        if protocol == "fvc":
            gen = S4[np.arange(ni)[:, None], iu[None, :], np.arange(ni)[:, None], ju[None, :]].reshape(-1)
            pick = np.random.default_rng(s + 999).integers(0, ns, size=ni)
            imp = S4[ii, pick[ii], jj, pick[jj]].reshape(-1)
        else:
            gen = S4[np.arange(ni), :, np.arange(ni), :][:, mask_g].reshape(-1)
            imp = S4.transpose(0, 2, 1, 3)[mask_i].reshape(-1)
        eers.append(evaluate_performance(gen, imp).eer * 100.0)
    return float(np.mean(eers)), float(np.std(eers))


def sorf3_matrix_and_rho(dim, beta, L, seed):
    I = torch.eye(dim, device=DEVICE, dtype=torch.float32)
    Z, rho = pob_project(I, beta=beta, L=L, seed=seed, layers=3)
    return Z.T.contiguous(), rho


def run_linear_inversion(victims_e, victims_p, A, rho, beta, thr_01):
    L = A.shape[0]
    k_min = math.floor(-1.0 / beta) - 1
    if k_min % 2 == 0:
        k_min -= 1
    k_max = math.ceil(1.0 / beta) + 2
    odd_ks = torch.arange(k_min, k_max + 1, 2, device=DEVICE, dtype=torch.float32)
    a_u = (beta * (odd_ks[:, None] - rho[None, :])).clamp(-1.0, 1.0)
    b_u = (beta * (odd_ks[:, None] + 1.0 - rho[None, :])).clamp(-1.0, 1.0)
    c_bar = (0.5 * (b_u - a_u).clamp_min(0.0)).sum(dim=0)

    g_mc = torch.Generator(device=DEVICE).manual_seed(777)
    z_mc = torch.randn(20000, L, generator=g_mc, device=DEVICE)
    u_mc = torch.erf(z_mc / math.sqrt(2.0))
    c_mc = torch.floor(u_mc / beta + rho[None, :]).remainder(2) - c_bar[None, :]
    g1 = (z_mc * c_mc).mean(dim=0)

    u_v = torch.erf((victims_e @ A.T) / math.sqrt(2.0))
    c_v = torch.floor(u_v / beta + rho[None, :]).remainder(2) - c_bar[None, :]
    x_lin = (c_v * g1[None, :]) @ A
    x_lin = x_lin / x_lin.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cos_t1 = (x_lin * victims_e).sum(dim=-1).cpu().numpy()
    cos_t2 = (x_lin * victims_p).sum(dim=-1).cpu().numpy()
    return {
        "lin_cos_t1": float(cos_t1.mean()),
        "lin_cos_t2": float(cos_t2.mean()),
        "lin_asr_t1": float((cos_t1 >= thr_01).mean() * 100.0),
        "lin_asr_t2": float((cos_t2 >= thr_01).mean() * 100.0),
    }


def run_interval_adam(victims_e, victims_p, A, rho, beta, thr_01):
    V, dim = victims_e.shape
    with torch.no_grad():
        u_t = torch.erf((victims_e @ A.T) / math.sqrt(2.0))
        s_t = 1.0 - 2.0 * torch.floor(u_t / beta + rho[None, :]).remainder(2)

    torch.manual_seed(2026)
    x_opt = torch.randn(V, dim, device=DEVICE, requires_grad=True)
    opt = torch.optim.Adam([x_opt], lr=0.05)
    for _ in range(400):
        opt.zero_grad()
        xn = x_opt / x_opt.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        u = torch.erf((xn @ A.T) / math.sqrt(2.0))
        phase = math.pi * (u / beta + rho[None, :])
        loss = torch.relu(0.1 - s_t * torch.sin(phase)).mean()
        loss.backward()
        opt.step()

    with torch.no_grad():
        xn = x_opt / x_opt.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        cos_t1 = (xn * victims_e).sum(dim=-1).cpu().numpy()
        cos_t2 = (xn * victims_p).sum(dim=-1).cpu().numpy()
    return {
        "adam_cos_t1": float(cos_t1.mean()),
        "adam_cos_t2": float(cos_t2.mean()),
        "adam_asr_t1": float((cos_t1 >= thr_01).mean() * 100.0),
        "adam_asr_t2": float((cos_t2 >= thr_01).mean() * 100.0),
    }


@torch.no_grad()
def run_ga_preimage(victims_e, victims_p, A, rho, beta, thr_01, r0=0.65):
    V, dim = victims_e.shape
    pop_size, gens, pc, pm, elite = 100, 1000, 0.7, 0.01, 20
    n_child = pop_size - elite
    n_pairs = n_child // 2
    sqrt2 = math.sqrt(2.0)
    inv_sqrt2 = 1.0 / sqrt2

    k_min = math.floor(-1.0 / beta) - 1
    if k_min % 2 == 0:
        k_min -= 1
    k_max = math.ceil(1.0 / beta) + 2
    odd_ks = torch.arange(k_min, k_max + 1, 2, device=DEVICE, dtype=torch.float32)
    a_u = (beta * (odd_ks[:, None] - rho[None, :])).clamp(-1.0, 1.0)
    b_u = (beta * (odd_ks[:, None] + 1.0 - rho[None, :])).clamp(-1.0, 1.0)
    valid = b_u > a_u
    c_bar = (0.5 * (b_u - a_u).clamp_min(0.0)).sum(dim=0)

    eps = 1e-6
    z_lo = torch.where(a_u <= -1.0 + eps, -12.0, sqrt2 * torch.erfinv(a_u.clamp(-1.0 + eps, 1.0 - eps)))
    z_hi = torch.where(b_u >= 1.0 - eps, +12.0, sqrt2 * torch.erfinv(b_u.clamp(-1.0 + eps, 1.0 - eps)))
    inv_std = 1.0 / (math.sqrt(max(1.0 - r0 * r0, 1e-8)) * sqrt2)

    A_T = A.T.contiguous()
    u_t = torch.erf((victims_e @ A_T) * inv_sqrt2)
    c_e = torch.floor(u_t / beta + rho[None, :]).remainder(2)
    c_cent = (c_e - c_bar[None, :])[:, None, :]

    g = torch.Generator(device=DEVICE).manual_seed(2026)
    pop = torch.randn(V, pop_size, dim, device=DEVICE, generator=g)
    pop = pop / pop.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    def eval_fit(p):
        z = torch.matmul(p, A_T)
        mean = r0 * z
        prob = torch.zeros_like(z)
        for b_idx in range(valid.shape[0]):
            v_mask = valid[b_idx]
            if not v_mask.any():
                continue
            hi_cdf = 0.5 * (1.0 + torch.erf((z_hi[b_idx] - mean) * inv_std))
            lo_cdf = 0.5 * (1.0 + torch.erf((z_lo[b_idx] - mean) * inv_std))
            prob = prob + torch.where(v_mask, (hi_cdf - lo_cdf).clamp_min(0.0), 0.0)
        diff = prob - c_bar[None, None, :]
        w_q = diff / diff.abs().sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return 0.5 + (c_cent * w_q).sum(dim=-1)

    fit = eval_fit(pop)
    v_idx = torch.arange(V, device=DEVICE)[:, None]

    for _ in range(gens):
        _, top_idx = torch.topk(fit, k=elite, dim=1)
        elites = pop[v_idx, top_idx]

        cand1 = torch.randint(0, pop_size, (V, n_child, 3), device=DEVICE, generator=g)
        win_pos = fit[v_idx[:, :, None], cand1].argmax(dim=-1)
        parents = pop[v_idx, cand1.gather(2, win_pos.unsqueeze(-1)).squeeze(-1)]

        p1, p2 = parents[:, 0::2, :], parents[:, 1::2, :]
        do_cross = torch.rand(V, n_pairs, 1, device=DEVICE, generator=g) < pc
        mask = (torch.rand(V, n_pairs, dim, device=DEVICE, generator=g) < 0.5) & do_cross
        children = torch.cat([torch.where(mask, p2, p1), torch.where(mask, p1, p2)], dim=1)

        mut_mask = torch.rand(V, n_child, dim, device=DEVICE, generator=g) < pm
        noise = torch.randn(V, n_child, dim, device=DEVICE, generator=g) * 0.25
        children = children + mut_mask.float() * noise
        children = children / children.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        pop = torch.cat([elites, children], dim=1)
        fit = eval_fit(pop)

    best_x = pop[torch.arange(V, device=DEVICE), fit.argmax(dim=1)]
    cos_t1 = (best_x * victims_e).sum(dim=-1).cpu().numpy()
    cos_t2 = (best_x * victims_p).sum(dim=-1).cpu().numpy()
    return {
        "ga_best_sim": float(fit.max(dim=1).values.mean().item()),
        "ga_cos_t1": float(cos_t1.mean()),
        "ga_cos_t2": float(cos_t2.mean()),
        "ga_asr_t1": float((cos_t1 >= thr_01).mean() * 100.0),
        "ga_asr_t2": float((cos_t2 >= thr_01).mean() * 100.0),
    }


def main():
    t0 = time.perf_counter()
    res_dir = OUT_DIR / "results"
    fig_dir = OUT_DIR / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    feat_pt = torch.load(HELDOUT_PT, map_location="cpu", weights_only=True).float()
    feat_np = feat_pt.numpy()
    ni, ns, dim = feat_np.shape

    flat = feat_pt.reshape(-1, dim).to(DEVICE)
    flat = flat / flat.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    S_raw = (flat @ flat.T).cpu().numpy().reshape(ni, ns, ni, ns)
    iu, ju = np.triu_indices(ns, k=1)
    ii, jj = np.triu_indices(ni, k=1)
    gen_fvc = S_raw[np.arange(ni)[:, None], iu[None, :], np.arange(ni)[:, None], ju[None, :]].reshape(-1)
    imp_fvc = S_raw[ii, 0, jj, 0].reshape(-1)
    imp_all = S_raw[ii, :, jj, :].reshape(-1)
    res_raw_fvc = evaluate_performance(gen_fvc, imp_fvc)
    res_raw_all = evaluate_performance(gen_fvc, imp_all)
    thr_01 = float(np.quantile(imp_all, 0.999))
    print(f"{LABEL} Unprotected EER: FVC={res_raw_fvc.eer*100:.2f}%, All-pairs={res_raw_all.eer*100:.2f}%, thr@0.1%={thr_01:.4f}")

    n_victims = min(N_VICTIMS, ni)
    victims_e = flat.reshape(ni, ns, dim)[:n_victims, 0, :]
    victims_p = flat.reshape(ni, ns, dim)[:n_victims, 1, :]

    # Sweep beta
    betas = [0.30, 0.40, 0.50, 0.60, 0.65, 0.70, 0.72, 0.74, 0.76, 0.78, 0.80, 0.82, 0.85, 0.90, 1.00, 1.20]
    beta_rows = []
    print(f"\nBeta sweep ({n_victims} victims):")
    for b in betas:
        tb = time.perf_counter()
        eer_fvc, std_fvc = eval_heldout_eer(feat_np, beta=b, L=2048, r0=0.65, protocol="fvc")
        eer_all, std_all = eval_heldout_eer(feat_np, beta=b, L=2048, r0=0.65, protocol="allpairs")
        A, rho = sorf3_matrix_and_rho(dim, b, 2048, seed=SEEDS[0])
        lin = run_linear_inversion(victims_e, victims_p, A, rho, b, thr_01)
        ad = run_interval_adam(victims_e, victims_p, A, rho, b, thr_01)
        ga = run_ga_preimage(victims_e, victims_p, A, rho, b, thr_01)
        beta_rows.append({
            "beta": b,
            "eer_fvc_mean": eer_fvc, "eer_fvc_std": std_fvc,
            "eer_all_mean": eer_all, "eer_all_std": std_all,
            **lin, **ad, **ga,
        })
        print(
            f"  beta={b:4.2f} | EER(FVC/All)={eer_fvc:5.2f}/{eer_all:5.2f}% "
            f"| Lin T1/T2={lin['lin_asr_t1']:5.1f}/{lin['lin_asr_t2']:5.1f}% (cos={lin['lin_cos_t1']:.3f}) "
            f"| Adam T1/T2={ad['adam_asr_t1']:5.1f}/{ad['adam_asr_t2']:5.1f}% "
            f"| GA T1/T2={ga['ga_asr_t1']:5.1f}/{ga['ga_asr_t2']:5.1f}% [{time.perf_counter()-tb:.1f}s]"
        )

    # Sweep r0
    r0s = [0.35, 0.45, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
    r0_rows = []
    print("\nr0 sweep (beta=0.78, L=2048):")
    for r0 in r0s:
        ef, sf = eval_heldout_eer(feat_np, beta=0.78, L=2048, r0=r0, protocol="fvc")
        ea, sa = eval_heldout_eer(feat_np, beta=0.78, L=2048, r0=r0, protocol="allpairs")
        r0_rows.append({"r0": r0, "eer_fvc_mean": ef, "eer_fvc_std": sf, "eer_all_mean": ea, "eer_all_std": sa})
        print(f"  r0={r0:4.2f} | EER FVC={ef:.2f}+/-{sf:.2f}% | All={ea:.2f}+/-{sa:.2f}%")

    # Sweep L
    Ls = [256, 512, 1024, 2048, 4096]
    L_rows = []
    print("\nL sweep (beta=0.78, r0=0.65):")
    for Lv in Ls:
        ef, sf = eval_heldout_eer(feat_np, beta=0.78, L=Lv, r0=0.65, protocol="fvc")
        ea, sa = eval_heldout_eer(feat_np, beta=0.78, L=Lv, r0=0.65, protocol="allpairs")
        L_rows.append({"L": Lv, "eer_fvc_mean": ef, "eer_fvc_std": sf, "eer_all_mean": ea, "eer_all_std": sa})
        print(f"  L={Lv:4d} | EER FVC={ef:.2f}+/-{sf:.2f}% | All={ea:.2f}+/-{sa:.2f}%")

    out = {
        "dataset": LABEL,
        "unprotected_eer_fvc": res_raw_fvc.eer * 100.0,
        "unprotected_eer_all": res_raw_all.eer * 100.0,
        "arcface_thr01": thr_01,
        "n_victims": n_victims,
        "beta_sweep": beta_rows,
        "r0_sweep": r0_rows,
        "L_sweep": L_rows,
    }
    out_path = res_dir / "parameter_selection_muct.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Plot 3-panel parameter selection figure (Fig. 4)
    for proto_key, suffix in (("fvc", "fvc"), ("all", "allpairs")):
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=300)
        bs = np.array([r["beta"] for r in beta_rows])
        bm = np.array([r[f"eer_{proto_key}_mean"] for r in beta_rows])
        bsd = np.array([r[f"eer_{proto_key}_std"] for r in beta_rows])

        ax1 = axes[0]
        ax1.axvspan(0.70, 0.82, color="#2ca02c", alpha=0.14)
        ax1.fill_between(bs, bm - bsd, bm + bsd, color="#1f77b4", alpha=0.22, lw=0)
        l1, = ax1.plot(bs, bm, "o-", color="#1f77b4", lw=2.0, ms=4, label=f"{LABEL} EER (%)")
        ax1.axvline(0.78, color="#2ca02c", ls="--", lw=1.3)
        ax1.set_xlabel(r"Band width $\beta$", fontsize=10)
        ax1.set_ylabel(f"Held-Out {LABEL} EER (%)", color="#1f77b4", fontsize=10)
        ax1.tick_params(axis="y", labelcolor="#1f77b4")
        ax1.set_title(r"(a) Band Width $\beta$", fontsize=10.5)
        ax1.grid(True, ls=":", alpha=0.4)

        ax1r = ax1.twinx()
        l2, = ax1r.plot(bs, [r["lin_asr_t2"] for r in beta_rows], "s--", color="#d62728", lw=1.7, ms=4, label="Linear inversion ASR (%)")
        l3, = ax1r.plot(bs, [r["adam_asr_t2"] for r in beta_rows], "^--", color="#ff7f0e", lw=1.6, ms=4.5, label="Gradient (Adam) ASR (%)")
        l4, = ax1r.plot(bs, [r["ga_asr_t2"] for r in beta_rows], "d:", color="#9467bd", lw=1.6, ms=4, label="GA pre-image ASR (%)")
        ax1r.set_ylabel("Cross-Image ASR @ FAR=0.1% (%)", color="#d62728", fontsize=9.5)
        ax1r.tick_params(axis="y", labelcolor="#d62728")
        ax1r.set_ylim(-5, 145)
        ax1r.set_yticks([0, 20, 40, 60, 80, 100])
        leg = ax1r.legend(
            [l1, l2, l3, l4],
            [h.get_label() for h in (l1, l2, l3, l4)],
            loc="upper left",
            fontsize=7.6,
            frameon=True,
            framealpha=0.95,
        )
        leg.set_zorder(10)

        ax2 = axes[1]
        ax2.errorbar(
            [r["r0"] for r in r0_rows],
            [r[f"eer_{proto_key}_mean"] for r in r0_rows],
            yerr=[r[f"eer_{proto_key}_std"] for r in r0_rows],
            fmt="o-", color="#1f77b4", lw=2, capsize=3,
        )
        ax2.axvline(0.65, color="#2ca02c", ls="--", lw=1.3, label=r"Selected $r_0=0.65$")
        ax2.set_xlabel(r"Nominal genuine correlation $r_0$", fontsize=10)
        ax2.set_ylabel(f"Held-Out {LABEL} EER (%)", fontsize=10)
        ax2.set_title(r"(b) Nominal Correlation $r_0$", fontsize=10.5)
        ax2.grid(True, ls=":", alpha=0.4)
        ax2.legend(loc="upper right", fontsize=8.5)

        ax3 = axes[2]
        L_x = [r["L"] for r in L_rows]
        ax3.errorbar(
            L_x,
            [r[f"eer_{proto_key}_mean"] for r in L_rows],
            yerr=[r[f"eer_{proto_key}_std"] for r in L_rows],
            fmt="o-", color="#9467bd", lw=2, capsize=3,
        )
        ax3.axvline(2048, color="#2ca02c", ls="--", lw=1.3, label="Selected $L=2048$")
        ax3.set_xscale("log", base=2)
        ax3.set_xticks(L_x)
        ax3.set_xticklabels([str(v) for v in L_x])
        ax3.set_xlabel("Code length $L$ (bits)", fontsize=10)
        ax3.set_ylabel(f"Held-Out {LABEL} EER (%)", fontsize=10)
        ax3.set_title("(c) Code Length $L$", fontsize=10.5)
        ax3.grid(True, ls=":", alpha=0.4)
        ax3.legend(loc="upper right", fontsize=8.5)

        plt.tight_layout()
        plt.savefig(fig_dir / f"fig_parameter_selection_{suffix}.pdf", bbox_inches="tight")
        plt.savefig(fig_dir / f"fig_parameter_selection_{suffix}.png", dpi=300, bbox_inches="tight")
        plt.close()

    print(f"\nSaved -> {out_path} & figures in {fig_dir} ({time.perf_counter()-t0:.1f}s)")


if __name__ == "__main__":
    main()
