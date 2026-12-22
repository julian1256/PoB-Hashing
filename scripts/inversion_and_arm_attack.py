# Non-invertibility and multi-record ARM attacks: linear, spectral, and Adam (Sec. V-A, V-H, Tables V, VI & IX).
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

from src.pob_hashing import _project as pob_project

# Configuration
DATA_DIR = Path(os.environ.get("POB_DATA_DIR", "data"))
OUT_DIR = Path(os.environ.get("POB_OUT_DIR", "outputs"))
DATASETS = (
    tuple(os.environ["POB_DATASETS"].split(","))
    if "POB_DATASETS" in os.environ
    else ("LFW", "CASIA-WebFace", "ColorFeret", "FEI")
)
KS = (1, 2, 3, 5, 10)
BASE_SEED = 101
N_VICTIMS = 127
BETA = 0.78
L = 2048
ADAM_STEPS = 400
ADAM_LR = 0.05
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def biohash_matrix(dim, L_bh, seed):
    rng = np.random.RandomState(seed)
    blocks = []
    for _ in range((L_bh + dim - 1) // dim):
        Q, R = np.linalg.qr(rng.randn(dim, dim))
        s = np.sign(np.diag(R))
        s[s == 0] = 1.0
        blocks.append(torch.from_numpy((Q * s[None, :]).astype(np.float32)))
    return torch.cat(blocks, dim=1)[:, :L_bh].T.contiguous().to(DEVICE)


def sorf3_matrix_and_rho(dim, beta, L_pob, seed):
    I = torch.eye(dim, device=DEVICE, dtype=torch.float32)
    Z, rho = pob_project(I, beta=beta, L=L_pob, seed=seed, layers=3)
    return Z.T.contiguous(), rho


def eval_dataset(ds_name, ds_tensor):
    ds_t = ds_tensor.to(DEVICE)
    ni, ns, dim = ds_t.shape
    ds_t = ds_t / ds_t.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    flat = ds_t.reshape(-1, dim)
    S_raw = (flat @ flat.T).cpu().numpy().reshape(ni, ns, ni, ns)
    ii, jj = np.triu_indices(ni, k=1)
    imp_r = S_raw[ii, :, jj, :].reshape(-1)
    thr_01 = float(np.quantile(imp_r, 0.999))
    thr_001 = float(np.quantile(imp_r, 0.9999))
    print(f"\n[{ds_name}] ArcFace thresholds: FAR=0.1% -> {thr_01:.4f}, FAR=0.01% -> {thr_001:.4f}")

    nv = min(N_VICTIMS, ni) if N_VICTIMS > 0 else ni
    victims_e, victims_p = ds_t[:nv, 0, :], ds_t[:nv, 1, :]
    arm_seeds = [BASE_SEED + k * 17 for k in range(max(KS))]

    schemes = {}
    for L_bh in (512, 2048):
        As, cs = [], []
        for s in arm_seeds:
            A = biohash_matrix(dim, L_bh, s)
            As.append(A)
            cs.append(((victims_e @ A.T) >= 0).float() * 2.0 - 1.0)
        schemes[f"BioHashing-{L_bh}"] = {"type": "biohash", "L": L_bh, "As": As, "cs": cs}

    g_mc = torch.Generator(device=DEVICE).manual_seed(9999)
    z_mc = torch.randn(20000, L, generator=g_mc, device=DEVICE)
    u_mc = torch.erf(z_mc / math.sqrt(2.0))

    for s_name, beta_val, ks_eval in (
        ("PoB (beta=1.0)", 1.0, (1,)),
        (f"PoB (beta={BETA})", BETA, KS),
    ):
        As_pob, rhos_pob, cs_pob, cbars_pob, g1s_pob, g2s_pob = [], [], [], [], [], []
        for s in arm_seeds[:max(ks_eval)]:
            A, rho = sorf3_matrix_and_rho(dim, beta_val, L, s)
            k_min = math.floor(-1.0 / beta_val) - 1
            if k_min % 2 == 0:
                k_min -= 1
            k_max = math.ceil(1.0 / beta_val) + 2
            odd_ks = torch.arange(k_min, k_max + 1, 2, device=DEVICE, dtype=torch.float32)
            a_u = (beta_val * (odd_ks[:, None] - rho[None, :])).clamp(-1.0, 1.0)
            b_u = (beta_val * (odd_ks[:, None] + 1.0 - rho[None, :])).clamp(-1.0, 1.0)
            c_bar = (0.5 * (b_u - a_u).clamp_min(0.0)).sum(dim=0)

            c_mc = torch.floor(u_mc / beta_val + rho[None, :]).remainder(2) - c_bar[None, :]
            g1 = (z_mc * c_mc).mean(dim=0)
            g2 = ((z_mc ** 2 - 1.0) * c_mc).mean(dim=0)

            u_v = torch.erf((victims_e @ A.T) / math.sqrt(2.0))
            c_v = torch.floor(u_v / beta_val + rho[None, :]).remainder(2)

            As_pob.append(A)
            rhos_pob.append(rho)
            cs_pob.append(c_v)
            cbars_pob.append(c_bar)
            g1s_pob.append(g1)
            g2s_pob.append(g2)

        schemes[s_name] = {
            "type": "pob", "beta": beta_val, "L": L, "ks": ks_eval,
            "As": As_pob, "rhos": rhos_pob, "cs": cs_pob, "cbars": cbars_pob, "g1s": g1s_pob, "g2s": g2s_pob,
        }

    ds_result = {"dataset": ds_name, "n_victims": nv, "thr_01": thr_01, "thr_001": thr_001, "Ks": list(KS), "schemes": {}}
    for s_name, sc in schemes.items():
        ds_result["schemes"][s_name] = {}
        print(f"  {s_name}")
        for K in sc.get("ks", KS):
            A_cat = torch.cat(sc["As"][:K], dim=0)
            c_cat = torch.cat(sc["cs"][:K], dim=1)

            # 1. Correlation-weighted linear inversion
            if sc["type"] == "biohash":
                x_lin = c_cat @ A_cat
            else:
                c_cent = torch.cat([sc["cs"][k] - sc["cbars"][k][None, :] for k in range(K)], dim=1)
                x_lin = (c_cent * torch.cat(sc["g1s"][:K], dim=0)[None, :]) @ A_cat
            x_lin = x_lin / x_lin.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            st_ce = (x_lin * victims_e).sum(dim=-1).cpu().numpy()
            st_cp = (x_lin * victims_p).sum(dim=-1).cpu().numpy()

            # 2. 2nd-order spectral attack (PoB)
            sp_ce, sp_cp = np.zeros(nv), np.zeros(nv)
            if sc["type"] == "pob":
                c_cent = torch.cat([sc["cs"][k] - sc["cbars"][k][None, :] for k in range(K)], dim=1)
                g2_cat = torch.cat(sc["g2s"][:K], dim=0)
                for v in range(nv):
                    M = (A_cat.T * (c_cent[v] * g2_cat)[None, :]) @ A_cat
                    _, evecs = torch.linalg.eigh(M)
                    c1, c2 = evecs[:, -1], evecs[:, 0]
                    d1, d2 = float((c1 * victims_e[v]).sum()), float((c2 * victims_e[v]).sum())
                    xh = (1.0 if d1 >= 0 else -1.0) * c1 if abs(d1) >= abs(d2) else (1.0 if d2 >= 0 else -1.0) * c2
                    sp_ce[v] = float((xh * victims_e[v]).sum())
                    sp_cp[v] = float((xh * victims_p[v]).sum())

            # 3. White-box Adam gradient inversion
            torch.manual_seed(42 + K)
            x_opt = torch.randn(nv, dim, device=DEVICE, requires_grad=True)
            opt = torch.optim.Adam([x_opt], lr=ADAM_LR)
            rho_cat = torch.cat(sc["rhos"][:K], dim=0) if sc["type"] == "pob" else None
            for _ in range(ADAM_STEPS):
                opt.zero_grad()
                xn = x_opt / x_opt.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                z = xn @ A_cat.T
                if sc["type"] == "biohash":
                    loss = torch.relu(0.05 - c_cat * z).mean()
                else:
                    u = torch.erf(z / math.sqrt(2.0))
                    phase = math.pi * (u / sc["beta"] + rho_cat[None, :])
                    loss = torch.relu(0.1 - (1.0 - 2.0 * c_cat) * torch.sin(phase)).mean()
                loss.backward()
                opt.step()
            with torch.no_grad():
                xn = x_opt / x_opt.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                ad_ce = (xn * victims_e).sum(dim=-1).cpu().numpy()
                ad_cp = (xn * victims_p).sum(dim=-1).cpu().numpy()

            rec = {
                "linear_cos_e": float(st_ce.mean()),
                "linear_asr01_t1": float((st_ce >= thr_01).mean() * 100.0),
                "linear_asr01_t2": float((st_cp >= thr_01).mean() * 100.0),
                "linear_asr001_t1": float((st_ce >= thr_001).mean() * 100.0),
                "adam_cos_e": float(ad_ce.mean()),
                "adam_asr01_t1": float((ad_ce >= thr_01).mean() * 100.0),
                "adam_asr01_t2": float((ad_cp >= thr_01).mean() * 100.0),
                "adam_asr001_t1": float((ad_ce >= thr_001).mean() * 100.0),
            }
            if sc["type"] == "pob":
                rec.update({
                    "spectral_cos_e": float(sp_ce.mean()),
                    "spectral_asr01_t1": float((sp_ce >= thr_01).mean() * 100.0),
                    "spectral_asr01_t2": float((sp_cp >= thr_01).mean() * 100.0),
                    "spectral_asr001_t1": float((sp_ce >= thr_001).mean() * 100.0),
                })
            ds_result["schemes"][s_name][str(K)] = rec
            sp_str = f" | Spectral cos={rec['spectral_cos_e']:.3f} ASR={rec['spectral_asr01_t1']:5.1f}/{rec['spectral_asr01_t2']:5.1f}%" if sc["type"] == "pob" else ""
            print(
                f"    K={K:2d} | Linear cos={rec['linear_cos_e']:.3f} ASR(T1/T2)={rec['linear_asr01_t1']:5.1f}/{rec['linear_asr01_t2']:5.1f}% "
                f"| Adam cos={rec['adam_cos_e']:.3f} ASR(T1/T2)={rec['adam_asr01_t1']:5.1f}/{rec['adam_asr01_t2']:5.1f}%{sp_str}"
            )

    return ds_result


def main():
    t0 = time.perf_counter()
    res_dir = OUT_DIR / "results"
    fig_dir = OUT_DIR / "figures"
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}
    for ds in DATASETS:
        ds_tensor = torch.load(DATA_DIR / f"{ds}.pt", map_location="cpu", weights_only=True).float()
        all_results[ds] = eval_dataset(ds, ds_tensor)

    out_path = res_dir / "inversion_and_arm_attack.json"
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    # Plot ARM curve on the first dataset
    arm = all_results[DATASETS[0]]
    thr_01 = arm["thr_01"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2), dpi=300)
    pob_key = f"PoB (beta={BETA})"
    styles = {
        "BioHashing-512":  ("o--", "#d62728", "BioHashing ($L=512$, Adam)"),
        "BioHashing-2048": ("s--", "#ff7f0e", "BioHashing ($L=2048$, Adam)"),
        pob_key:           ("D-",  "#1f77b4", rf"PoB ($\beta={BETA}$, Adam)"),
    }
    for s_name, (fmt, col, lbl) in styles.items():
        ax1.plot(KS, [arm["schemes"][s_name][str(K)]["adam_cos_e"] for K in KS], fmt, color=col, lw=2.0, ms=5.5, label=lbl)
        ax2.plot(KS, [arm["schemes"][s_name][str(K)]["adam_asr01_t2"] for K in KS], fmt, color=col, lw=2.0, ms=5.5, label=lbl)
    ax1.plot(KS, [arm["schemes"][pob_key][str(K)]["linear_cos_e"] for K in KS], "v-", color="#2ca02c", lw=1.8, ms=5, label="PoB (Linear Inversion)")
    ax1.plot(KS, [arm["schemes"][pob_key][str(K)]["spectral_cos_e"] for K in KS], "x-", color="#17becf", lw=1.8, ms=6, label="PoB (2nd-Order Spectral)")
    ax2.plot(KS, [arm["schemes"][pob_key][str(K)]["linear_asr01_t2"] for K in KS], "v-", color="#2ca02c", lw=1.8, ms=5, label="PoB (Linear Inversion)")
    ax2.plot(KS, [arm["schemes"][pob_key][str(K)]["spectral_asr01_t2"] for K in KS], "x-", color="#17becf", lw=1.8, ms=6, label="PoB (2nd-Order Spectral)")

    ax1.axhline(thr_01, color="black", ls=":", lw=1.2, label=f"ArcFace FAR=0.1% ({thr_01:.2f})")
    ax1.set_xlabel("Number of Compromised Records $K$", fontsize=10.5)
    ax1.set_ylabel("Recovered Cosine Similarity (Type-I)", fontsize=10.5)
    ax1.set_title("(a) Recovered Feature Similarity vs. $K$", fontsize=11)
    ax1.set_xticks(KS)
    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(True, ls=":", alpha=0.4)
    ax1.legend(loc="center right", fontsize=8)

    ax2.set_xlabel("Number of Compromised Records $K$", fontsize=10.5)
    ax2.set_ylabel("ArcFace Type-II ASR @ FAR=0.1% (%)", fontsize=10.5)
    ax2.set_title("(b) Attack Success Rate vs. $K$", fontsize=11)
    ax2.set_xticks(KS)
    ax2.set_ylim(-5, 108)
    ax2.grid(True, ls=":", alpha=0.4)
    ax2.legend(loc="center right", fontsize=8)

    plt.tight_layout()
    plt.savefig(fig_dir / "fig_arm_multi_record.png", dpi=300)
    plt.savefig(fig_dir / "fig_arm_multi_record.pdf")
    plt.close()

    print(f"\nSaved -> {out_path} & fig_arm_multi_record in {fig_dir} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
