# Recognition performance comparison across 4 datasets x 5 seeds (Table III & Fig. 5).
import csv
import json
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
from src.numpy_impl import pob_encode_np, pob_query_weights_np, GRP_NP, URP_NP, IMM_NP
from src.in_avet import in_avet, InAVETConfig
from src.swg_minhash import swg_minhash
from src.chaosIom.protection import ChaosBasedProtection
from src.dsh_fh.data import load_tensor_feature_dataset
from src.dsh_fh.dsh import train_dsh
from src.dsh_fh.feature_hashing import FeatureHasher
from src.zhang_sphhash.cake_cutting import PartialCakeCuttingTransform
from src.zhang_sphhash.spherical_hashing import train_spherical_hashing

# Configuration
DATA_DIR = Path(os.environ.get("POB_DATA_DIR", "data"))
OUT_DIR = Path(os.environ.get("POB_OUT_DIR", "outputs"))
DATASETS = (
    tuple(os.environ["POB_DATASETS"].split(","))
    if "POB_DATASETS" in os.environ
    else ("LFW",)  # full four datasets: ("LFW", "CASIA-WebFace", "ColorFeret", "FEI")
)
SEEDS = (101, 102, 103, 104, 105)
N_BOOT = 1000
BOOT_BINS = 2000
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_chaos_cache = {}


def biohashing_encode(d_np, seed, L=512):
    ids, s, dim = d_np.shape
    x = d_np.reshape(-1, dim).astype(np.float64)
    x = x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)
    rng = np.random.RandomState(seed)
    blocks = []
    for _ in range((L + dim - 1) // dim):
        Q, R = np.linalg.qr(rng.randn(dim, dim))
        signs = np.sign(np.diag(R))
        signs[signs == 0] = 1.0
        blocks.append(Q * signs[None, :])
    proj = np.concatenate(blocks, axis=1)[:, :L]
    return ((x @ proj) >= 0).astype(np.uint8).reshape(ids, s, L)


def chaos_encode(d_np, seed, min_seed, cache_dir):
    if seed not in _chaos_cache:
        eps = 1e-6 * (seed - min_seed)
        _chaos_cache[seed] = ChaosBasedProtection(
            dimension=d_np.shape[-1],
            initial_conditions=(0.98 + eps, 0.21, 0.46),
            sequence_length=10000,
            generate_chaos_first=False,
            sequence_cache_path=str(cache_dir / f"chaos_seq_seed{seed}.npy"),
        )
    prot = _chaos_cache[seed]
    ids, s, _ = d_np.shape
    out = [
        prot.protect_feature(d_np[i, j], seed_index=1, iom_type="min")[2]
        for i in range(ids)
        for j in range(s)
    ]
    return np.stack(out).reshape(ids, s, -1)


def iom_encode(cls, d_np, seed, **kw):
    ids, s, dim = d_np.shape
    model = cls(emb_size=dim, seed=seed, **kw)
    aux = model.setup(seed=seed)
    return model.hashing(d_np.reshape(-1, dim), aux)[0].reshape(ids, s, -1)


def score_matrix(codes_np, sim):
    flat = codes_np.reshape(-1, codes_np.shape[-1])
    N, L = flat.shape
    if sim == "cos":
        x = torch.from_numpy(flat).to(DEVICE, dtype=torch.float32)
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return (x @ x.T).cpu().numpy()
    if sim in ("hamming", "jac"):
        b = torch.from_numpy(flat).to(DEVICE, dtype=torch.float32) * 2.0 - 1.0
        m = (b @ b.T + L) * 0.5
        return ((m / L) if sim == "hamming" else (m / (2.0 * L - m))).cpu().numpy()
    if sim == "exact":
        c = torch.from_numpy(flat).to(DEVICE)
        S = torch.empty((N, N), dtype=torch.float32, device=DEVICE)
        for st in range(0, N, 128):
            ed = min(st + 128, N)
            S[st:ed] = (c[st:ed, None, :] == c[None, :, :]).float().mean(dim=-1)
        return S.cpu().numpy()
    raise ValueError(f"Unknown sim={sim}")


def pob_weighted_matrix(d_np, seed, beta, L=2048, r0=0.65):
    flat = d_np.reshape(-1, d_np.shape[-1])
    c_e = pob_encode_np(flat, beta=beta, L=L, seed=seed).astype(np.float32)
    w_q, c_bar = pob_query_weights_np(flat, beta=beta, L=L, seed=seed, r0=r0)
    return (0.5 + (c_e - c_bar[None, :]) @ w_q.T).astype(np.float32)


def sphh_matrix(data_path, seed):
    ds = load_tensor_feature_dataset(data_path, train_per_identity=6)
    cake = PartialCakeCuttingTransform(input_dim=512, partial_dim=512, seed=seed)
    sph = train_spherical_hashing(
        cake.transform(ds.train_features), code_length=1024, sample_size="all",
        epsilon_mean=0.05, epsilon_std=0.075, max_iter=25,
        seed=seed, permutation_seed=seed + 100_000,
    )
    return score_matrix(sph.encode(cake.transform(ds.test_features)).astype(np.uint8), "jac")


def dsh_matrix(data_path, seed):
    ds = load_tensor_feature_dataset(data_path, train_per_identity=6)
    dsh = train_dsh(ds.train_features, code_length=1024, kmeans_iter=5, adjacent_groups=3, seed=seed)
    hasher = FeatureHasher(feature_dim=512, code_length=1024, q=2, seed=seed)
    test_codes = dsh.encode(ds.test_features)
    enr = hasher.enroll(ds.test_features, test_codes, ds.test_labels, key_seed=seed + 100_000)
    q_seeds = hasher.permutation_seeds(ds.test_features)
    n_te, L = ds.test_features.shape[0], enr.templates.shape[1]
    S = np.empty((n_te, n_te), dtype=np.float32)
    for qi in range(n_te):
        q_tmpl = hasher.query_templates_for_enrollment(test_codes[qi], q_seeds[qi], enr.encoded_keys)
        m = (enr.templates == q_tmpl).sum(axis=-1).astype(np.float32)
        S[qi] = m / (2.0 * L - m)
    return S


def extract_fvc_pairs(S, ni, ns, pick):
    S4 = S.reshape(ni, ns, ni, ns)
    iu, ju = np.triu_indices(ns, k=1)
    ii, jj = np.triu_indices(ni, k=1)
    gen = S4[np.arange(ni)[:, None], iu[None, :], np.arange(ni)[:, None], ju[None, :]].reshape(-1)
    imp = S4[ii, pick[ii], jj, pick[jj]].reshape(-1)
    return gen, imp


def bootstrap_eer(S, ni, ns, pick, boot_counts):
    gen_all, imp_all = extract_fvc_pairs(S, ni, ns, pick)
    lo, hi = float(min(gen_all.min(), imp_all.min())), float(max(gen_all.max(), imp_all.max()))
    edges = np.linspace(lo - 1e-6, hi + 1e-6, BOOT_BINS + 1, dtype=np.float64)
    idx_mat = np.clip(np.searchsorted(edges, S, side="right") - 1, 0, BOOT_BINS - 1).reshape(ni, ns, ni, ns)

    gen_h = np.zeros((ni, BOOT_BINS), dtype=np.float32)
    imp_h = np.zeros((ni, ni, BOOT_BINS), dtype=np.float32)
    iu, ju = np.triu_indices(ns, k=1)
    for u in range(ni):
        gen_h[u] = np.bincount(idx_mat[u, iu, u, ju].ravel(), minlength=BOOT_BINS)
    for u in range(ni):
        for v in range(u + 1, ni):
            b = idx_mat[u, pick[u], v, pick[v]]
            imp_h[u, v, b] = 1.0
            imp_h[v, u, b] = 1.0

    B_n = boot_counts.shape[0]
    W = torch.from_numpy(boot_counts).to(DEVICE)
    G = torch.from_numpy(gen_h).to(DEVICE)
    I = torch.from_numpy(imp_h).to(DEVICE)
    g_boot = W @ G
    i_boot = ((W @ I.reshape(ni, ni * BOOT_BINS)).reshape(B_n, ni, BOOT_BINS) * W[:, :, None]).sum(dim=1)
    g_cum = torch.flip(torch.cumsum(torch.flip(g_boot, dims=[1]), dim=1), dims=[1])
    i_cum = torch.flip(torch.cumsum(torch.flip(i_boot, dims=[1]), dim=1), dims=[1])
    gar = g_cum / g_boot.sum(dim=1, keepdim=True).clamp_min(1.0)
    far = i_cum / i_boot.sum(dim=1, keepdim=True).clamp_min(1.0)
    frr = 1.0 - gar
    eer_idx = (far - frr).abs().argmin(dim=1)
    rows = torch.arange(B_n, device=DEVICE)
    return (0.5 * (far[rows, eer_idx] + frr[rows, eer_idx])).cpu().numpy()


def main():
    t_global = time.perf_counter()
    res_dir = OUT_DIR / "results"
    fig_dir = OUT_DIR / "figures"
    cache_dir = OUT_DIR / "cache"
    for d in (res_dir, fig_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    tensors = {
        name: torch.load(DATA_DIR / f"{name}.pt", map_location="cpu", weights_only=True).float().numpy()
        for name in DATASETS
    }
    ni, ns = int(tensors[DATASETS[0]].shape[0]), int(tensors[DATASETS[0]].shape[1])
    min_seed = min(SEEDS)

    boot_rng = np.random.RandomState(20261212)
    boot_draws = boot_rng.randint(0, ni, size=(N_BOOT, ni))
    boot_counts = np.zeros((N_BOOT, ni), dtype=np.float32)
    for b in range(N_BOOT):
        boot_counts[b] = np.bincount(boot_draws[b], minlength=ni)

    picks_12 = {s: np.random.default_rng(s + 999).integers(0, ns, size=ni) for s in SEEDS}
    picks_6 = {s: np.random.default_rng(s + 999).integers(0, ns // 2, size=ni) for s in SEEDS}

    method_order = [
        "Original", "BioHashing", "GRP-IoM", "URP-IoM", "IMM",
        "In-AVET", "Chaos-IoM", "SWG-MinHash", "SphHash", "DSH-FH",
        "PoB (Plain Hamming)", "PoB (beta=1.0)", "PoB (beta=0.78)",
    ]

    all_runs, boot_eers, rocs = {}, {}, {}
    roc_grid = np.logspace(-4, 0, 400)

    for ds_name in DATASETS:
        print(f"\n[{ds_name}]", flush=True)
        all_runs[ds_name], boot_eers[ds_name] = {}, {}
        d_np = tensors[ds_name]
        ds_path = DATA_DIR / f"{ds_name}.pt"
        S_orig = score_matrix(d_np, "cos")

        specs = [
            ("Original",            lambda d, s, So=S_orig: So,                                                              ns),
            ("BioHashing",          lambda d, s: score_matrix(biohashing_encode(d, s, L=512), "hamming"),                    ns),
            ("GRP-IoM",             lambda d, s: score_matrix(iom_encode(GRP_NP, d, s, m=300, q=16), "exact"),               ns),
            ("URP-IoM",             lambda d, s: score_matrix(iom_encode(URP_NP, d, s, m=600, w=250, p=2), "exact"),         ns),
            ("IMM",                 lambda d, s: score_matrix(iom_encode(IMM_NP, d, s, m=300, r=16), "exact"),               ns),
            ("In-AVET",             lambda d, s: score_matrix(in_avet(d, seed=s, config=InAVETConfig(k=300, g=16)), "exact"), ns),
            ("Chaos-IoM",           lambda d, s: score_matrix(chaos_encode(d, s, min_seed, cache_dir), "exact"),             ns),
            ("SWG-MinHash",         lambda d, s: score_matrix(swg_minhash(d, seed=s), "jac"),                                ns),
            ("SphHash",             lambda d, s: sphh_matrix(ds_path, s),                                                    ns // 2),
            ("DSH-FH",              lambda d, s: dsh_matrix(ds_path, s),                                                     ns // 2),
            ("PoB (Plain Hamming)", lambda d, s: score_matrix(pob_encode_np(d, beta=0.78, L=2048, seed=s), "hamming"),       ns),
            ("PoB (beta=1.0)",      lambda d, s: pob_weighted_matrix(d, s, beta=1.0, L=2048, r0=0.65),                       ns),
            ("PoB (beta=0.78)",     lambda d, s: pob_weighted_matrix(d, s, beta=0.78, L=2048, r0=0.65),                      ns),
        ]

        for m_name, mat_fn, ns_cur in specs:
            runs, roc_seeds = [], []
            b_acc = np.zeros(N_BOOT, dtype=np.float64)
            t0 = time.perf_counter()
            for s in SEEDS:
                pick = picks_12[s] if ns_cur == ns else picks_6[s]
                S = mat_fn(d_np, s)
                gen, imp = extract_fvc_pairs(S, ni, ns_cur, pick)
                res = evaluate_performance(gen, imp)
                runs.append({
                    "seed": s,
                    "eer": res.eer,
                    "eer_threshold": res.eer_threshold,
                    "gar1": res.gar_at_far[0.01],
                    "gar01": res.gar_at_far[0.001],
                    "gar0": res.gar_at_far[0.0],
                    "n_gen": int(gen.size),
                    "n_imp": int(imp.size),
                })
                if m_name == "PoB (beta=0.78)":
                    order = np.argsort(res.fars)
                    roc_seeds.append(np.interp(roc_grid, res.fars[order], res.gars[order]))
                b_acc += bootstrap_eer(S, ni, ns_cur, pick, boot_counts)

            all_runs[ds_name][m_name] = runs
            boot_eers[ds_name][m_name] = b_acc / len(SEEDS)
            if m_name == "PoB (beta=0.78)":
                rocs[ds_name] = (roc_grid, np.mean(roc_seeds, axis=0), np.std(roc_seeds, axis=0))

            eers = [r["eer"] * 100 for r in runs]
            g1 = [r["gar1"] * 100 for r in runs]
            g01 = [r["gar01"] * 100 for r in runs]
            lo, hi = np.percentile(boot_eers[ds_name][m_name] * 100, [2.5, 97.5])
            print(
                f"  {m_name:20s} | GAR@1%={np.mean(g1):6.2f} | GAR@0.1%={np.mean(g01):6.2f} "
                f"| EER={np.mean(eers):.2f}+/-{np.std(eers):.2f}% [95%CI {lo:.2f}-{hi:.2f}] ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

    summary, csv_rows = {}, []
    for ds_name in DATASETS:
        summary[ds_name] = {}
        pob78_b = boot_eers[ds_name]["PoB (beta=0.78)"] * 100.0
        pob10_b = boot_eers[ds_name]["PoB (beta=1.0)"] * 100.0
        for m_name in method_order:
            runs = all_runs[ds_name][m_name]
            eers = np.array([r["eer"] * 100.0 for r in runs])
            g1 = np.array([r["gar1"] * 100.0 for r in runs])
            g01 = np.array([r["gar01"] * 100.0 for r in runs])
            mb = boot_eers[ds_name][m_name] * 100.0
            ci_lo, ci_hi = np.percentile(mb, [2.5, 97.5])
            d78_lo, d78_hi = np.percentile(pob78_b - mb, [2.5, 97.5])
            d10_lo, d10_hi = np.percentile(pob10_b - mb, [2.5, 97.5])
            rec = {
                "n_gen": runs[0]["n_gen"], "n_imp": runs[0]["n_imp"],
                "gar1_mean": float(g1.mean()), "gar1_std": float(g1.std()),
                "gar01_mean": float(g01.mean()), "gar01_std": float(g01.std()),
                "eer_mean": float(eers.mean()), "eer_std": float(eers.std()),
                "eer_ci95": [float(ci_lo), float(ci_hi)],
                "delta_eer_pob078_minus_m_ci95": [float(d78_lo), float(d78_hi)],
                "delta_eer_pob100_minus_m_ci95": [float(d10_lo), float(d10_hi)],
            }
            summary[ds_name][m_name] = rec
            csv_rows.append({"dataset": ds_name, "method": m_name, **rec})

    out_json = res_dir / "recognition_comparison.json"
    out_csv = res_dir / "recognition_comparison.csv"
    out_json.write_text(
        json.dumps({"protocol": "fvc_rand1", "seeds": list(SEEDS), "summary": summary, "runs": all_runs}, indent=2),
        encoding="utf-8",
    )
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    fig, ax = plt.subplots(figsize=(5.4, 4.0), dpi=300)
    pretty = {"LFW": "LFW", "CASIA-WebFace": "CASIA-WebFace", "ColorFeret": "Color FERET", "FEI": "FEI"}
    colors = {"LFW": "#1f77b4", "CASIA-WebFace": "#ff7f0e", "ColorFeret": "#2ca02c", "FEI": "#d62728"}
    for i, ds in enumerate(DATASETS):
        fars, g_mean, g_std = rocs[ds]
        x, y, ys = fars * 100.0, g_mean * 100.0, g_std * 100.0
        col = colors.get(ds, f"C{i}")
        ax.plot(x, y, lw=2.0, color=col, label=pretty.get(ds, ds))
        ax.fill_between(x, np.clip(y - ys, 0, 100), np.clip(y + ys, 0, 100), color=col, alpha=0.18)
    ax.set_xscale("log")
    ax.set_xlim(1e-2, 100.0)
    ax.set_ylim(94.0, 100.2)
    ax.axvline(0.1, color="gray", ls="--", lw=1.0, alpha=0.8)
    ax.axvline(1.0, color="gray", ls=":", lw=1.0, alpha=0.8)
    ax.set_xlabel("False Accept Rate (FAR, %)", fontsize=10.5)
    ax.set_ylabel("Genuine Accept Rate (GAR, %)", fontsize=10.5)
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9.5, frameon=True)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig_pob_roc.pdf", bbox_inches="tight")
    plt.savefig(fig_dir / "fig_pob_roc.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"\nSaved -> {out_json}, {out_csv} ({time.perf_counter()-t_global:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
