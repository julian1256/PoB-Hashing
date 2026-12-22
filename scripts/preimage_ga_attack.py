# Black-box genetic algorithm (GA) pre-image attack: BioHashing vs. PoB (Sec. V-G, Table VIII).
import json
import math
import os
import sys
import time
from pathlib import Path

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
    else ("LFW",)  # full four datasets: ("LFW", "CASIA-WebFace", "ColorFeret", "FEI")
)
SEED = 101
N_IDENTITIES = int(os.environ.get("POB_GA_N", "127"))
POP_SIZE = 100
GENERATIONS = int(os.environ.get("POB_GA_GEN", "1000"))
PC = 0.7
PM = 0.01
ELITE = 20
MUT_SIGMA = 0.25
BETA = 0.78
L = 2048
R0 = 0.65
BIOHASH_L = 512
MATCHER = "weighted"  # "weighted" or "hamming"
CHUNK_SIZE = 32
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SQRT2 = math.sqrt(2.0)


def biohash_matrix(dim, L_bh, seed):
    rng = np.random.RandomState(seed)
    blocks = []
    for _ in range((L_bh + dim - 1) // dim):
        Q, R = np.linalg.qr(rng.randn(dim, dim))
        s = np.sign(np.diag(R))
        s[s == 0] = 1.0
        blocks.append(torch.from_numpy((Q * s[None, :]).astype(np.float32)))
    return torch.cat(blocks, dim=1)[:, :L_bh].T.contiguous().to(DEVICE)


def prepare_pob_params(dim, beta, L_pob, seed, r0):
    I = torch.eye(dim, device=DEVICE, dtype=torch.float32)
    A_T, rho = pob_project(I, beta=beta, L=L_pob, seed=seed, layers=3)
    A_T = A_T.contiguous()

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
    z_lo = torch.where(a_u <= -1.0 + eps, -12.0, SQRT2 * torch.erfinv(a_u.clamp(-1.0 + eps, 1.0 - eps)))
    z_hi = torch.where(b_u >= 1.0 - eps, +12.0, SQRT2 * torch.erfinv(b_u.clamp(-1.0 + eps, 1.0 - eps)))
    inv_std = 1.0 / (math.sqrt(max(1.0 - r0 * r0, 1e-8)) * SQRT2)
    return A_T, rho, c_bar, valid, z_lo, z_hi, inv_std


@torch.no_grad()
def run_ga_batched(eval_fit, n_victims, dim, ga_seed):
    elite = min(max(1, ELITE), POP_SIZE - 2)
    n_child = POP_SIZE - elite
    if n_child % 2 == 1:
        elite += 1
        n_child -= 1
    n_pairs = n_child // 2

    g = torch.Generator(device=DEVICE).manual_seed(ga_seed)
    pop = torch.randn(n_victims, POP_SIZE, dim, device=DEVICE, generator=g)
    pop = pop / pop.norm(dim=-1, keepdim=True).clamp_min(1e-12)

    fit = eval_fit(pop)
    v_idx = torch.arange(n_victims, device=DEVICE)[:, None]

    for _ in range(GENERATIONS):
        _, top_idx = torch.topk(fit, k=elite, dim=1)
        elites = pop[v_idx, top_idx]

        # Tournament selection (k = 3)
        cand = torch.randint(0, POP_SIZE, (n_victims, n_child, 3), device=DEVICE, generator=g)
        win_pos = fit[v_idx[:, :, None], cand].argmax(dim=-1)
        parents = pop[v_idx, cand.gather(2, win_pos.unsqueeze(-1)).squeeze(-1)]

        p1, p2 = parents[:, 0::2, :], parents[:, 1::2, :]
        do_cross = torch.rand(n_victims, n_pairs, 1, device=DEVICE, generator=g) < PC
        mask = (torch.rand(n_victims, n_pairs, dim, device=DEVICE, generator=g) < 0.5) & do_cross
        children = torch.cat([torch.where(mask, p2, p1), torch.where(mask, p1, p2)], dim=1)

        mut_mask = torch.rand(n_victims, n_child, dim, device=DEVICE, generator=g) < PM
        noise = torch.randn(n_victims, n_child, dim, device=DEVICE, generator=g) * MUT_SIGMA
        children = children + mut_mask.float() * noise
        children = children / children.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        pop = torch.cat([elites, children], dim=1)
        fit = eval_fit(pop)

    best_idx = fit.argmax(dim=1)
    return pop[torch.arange(n_victims, device=DEVICE), best_idx], fit.max(dim=1).values


@torch.no_grad()
def attack_biohashing(victims_e, victims_p, thr_01):
    nv, dim = victims_e.shape
    A_T = biohash_matrix(dim, BIOHASH_L, SEED).T.contiguous()
    c_target_all = ((victims_e @ A_T) >= 0).to(torch.uint8)

    best_xs, best_fits = [], []
    for start in range(0, nv, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, nv)
        c_tgt = c_target_all[start:end, None, :]
        bx, bf = run_ga_batched(
            lambda p, ct=c_tgt: (((torch.matmul(p, A_T)) >= 0).to(torch.uint8) == ct).float().mean(dim=-1),
            end - start, dim, ga_seed=2026 + start,
        )
        best_xs.append(bx)
        best_fits.append(bf)

    best_x = torch.cat(best_xs, dim=0)
    best_fit = torch.cat(best_fits, dim=0)
    cos_e = (best_x * victims_e).sum(dim=-1).cpu().numpy()
    cos_p = (best_x * victims_p).sum(dim=-1).cpu().numpy()
    return {
        "best_score": float(best_fit.mean().item()),
        "cos_enroll": float(cos_e.mean()),
        "cos_probe": float(cos_p.mean()),
        "asr_t1_01": float((cos_e >= thr_01).mean() * 100.0),
        "asr_t2_01": float((cos_p >= thr_01).mean() * 100.0),
    }


@torch.no_grad()
def attack_pob(victims_e, victims_p, thr_01):
    nv, dim = victims_e.shape
    A_T, rho, c_bar, valid, z_lo, z_hi, inv_std = prepare_pob_params(dim, BETA, L, SEED, R0)
    inv_sqrt2 = 1.0 / SQRT2

    u_e = torch.erf((victims_e @ A_T) * inv_sqrt2)
    c_e_all = torch.floor(u_e / BETA + rho[None, :]).remainder(2)
    c_cent_all = c_e_all - c_bar[None, :]
    c_u8_all = c_e_all.to(torch.uint8)

    best_xs, best_fits = [], []
    for start in range(0, nv, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, nv)
        c_cent = c_cent_all[start:end, None, :]
        c_u8 = c_u8_all[start:end, None, :]

        if MATCHER == "weighted":
            def eval_fit(p, cc=c_cent):
                z = torch.matmul(p, A_T)
                mean = R0 * z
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
                return 0.5 + (cc * w_q).sum(dim=-1)
        else:
            def eval_fit(p, cu=c_u8):
                u = torch.erf(torch.matmul(p, A_T) * inv_sqrt2)
                c = torch.floor(u / BETA + rho[None, None, :]).remainder(2).to(torch.uint8)
                return (c == cu).float().mean(dim=-1)

        bx, bf = run_ga_batched(eval_fit, end - start, dim, ga_seed=2026 + start)
        best_xs.append(bx)
        best_fits.append(bf)

    best_x = torch.cat(best_xs, dim=0)
    best_fit = torch.cat(best_fits, dim=0)
    cos_e = (best_x * victims_e).sum(dim=-1).cpu().numpy()
    cos_p = (best_x * victims_p).sum(dim=-1).cpu().numpy()
    return {
        "best_score": float(best_fit.mean().item()),
        "cos_enroll": float(cos_e.mean()),
        "cos_probe": float(cos_p.mean()),
        "asr_t1_01": float((cos_e >= thr_01).mean() * 100.0),
        "asr_t2_01": float((cos_p >= thr_01).mean() * 100.0),
    }


def main():
    t0 = time.perf_counter()
    res_dir = OUT_DIR / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    print(f"GA pre-image attack (pop={POP_SIZE}, gen={GENERATIONS}, pc={PC}, pm={PM}, elite={ELITE}, matcher={MATCHER})")
    results = {}
    for ds in DATASETS:
        t_ds = time.perf_counter()
        ds_t = torch.load(DATA_DIR / f"{ds}.pt", map_location="cpu", weights_only=True).float().to(DEVICE)
        ni, ns, dim = ds_t.shape
        ds_t = ds_t / ds_t.norm(dim=-1, keepdim=True).clamp_min(1e-12)

        flat = ds_t.reshape(-1, dim)
        S_raw = (flat @ flat.T).cpu().numpy().reshape(ni, ns, ni, ns)
        ii, jj = np.triu_indices(ni, k=1)
        thr_01 = float(np.quantile(S_raw[ii, :, jj, :].reshape(-1), 0.999))

        nv = min(N_IDENTITIES, ni) if N_IDENTITIES > 0 else ni
        victims_e, victims_p = ds_t[:nv, 0, :], ds_t[:nv, 1, :]

        bh_res = attack_biohashing(victims_e, victims_p, thr_01)
        pob_res = attack_pob(victims_e, victims_p, thr_01)
        results[ds] = {"n_identities": nv, "thr_arc_01": thr_01, "BioHashing": bh_res, "PoB": pob_res}
        print(
            f"  {ds:14s} (thr={thr_01:.3f}, n={nv}) [{time.perf_counter()-t_ds:.1f}s]\n"
            f"    BioHashing: score={bh_res['best_score']:.4f} | cos={bh_res['cos_enroll']:.3f} "
            f"| Type-I={bh_res['asr_t1_01']:5.1f}% | Type-II={bh_res['asr_t2_01']:5.1f}%\n"
            f"    PoB       : score={pob_res['best_score']:.4f} | cos={pob_res['cos_enroll']:.3f} "
            f"| Type-I={pob_res['asr_t1_01']:5.1f}% | Type-II={pob_res['asr_t2_01']:5.1f}%"
        )

    out_path = res_dir / "preimage_ga_attack.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
