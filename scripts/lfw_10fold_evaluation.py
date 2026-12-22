# Standard LFW 10-fold verification evaluation (6,000 official pairs) across 11 methods x 5 seeds.
import csv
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
from src.pob_hashing import encode as pob_encode, query_weights as pob_query_weights
from src.LSH import GRP, URP, IMM
from src.in_avet import in_avet, InAVETConfig
from src.swg_minhash import swg_minhash
from src.chaosIom.protection import ChaosBasedProtection

# Configuration
LFW_DIR = Path(os.environ.get("LFW_DIR", "data/lfw"))
PAIRS_FILE = Path(os.environ.get("PAIRS_FILE", "data/pairs.txt"))
EMB_FILE = Path(os.environ.get("POB_LFW_EMB", str(LFW_DIR / "lfw_10fold_embeddings.pt")))
OUT_DIR = Path(os.environ.get("POB_OUT_DIR", "outputs"))
SEEDS = (101, 102, 103, 104, 105)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_chaos_cache = {}


def biohashing_encode(x, seed, L=512):
    dim = x.shape[-1]
    xd = x.double()
    xd = xd / xd.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    rng = np.random.RandomState(seed)
    blocks = []
    for _ in range((L + dim - 1) // dim):
        Q, R = np.linalg.qr(rng.randn(dim, dim))
        s = np.sign(np.diag(R))
        s[s == 0] = 1.0
        blocks.append(torch.from_numpy(Q * s[None, :]))
    proj = torch.cat(blocks, dim=1)[:, :L]
    return ((xd @ proj) >= 0).to(torch.uint8)


def chaos_encode(x, seed, min_seed, cache_dir):
    if seed not in _chaos_cache:
        eps = 1e-6 * (seed - min_seed)
        _chaos_cache[seed] = ChaosBasedProtection(
            dimension=x.shape[-1],
            initial_conditions=(0.98 + eps, 0.21, 0.46),
            sequence_length=10000,
            generate_chaos_first=True,
            sequence_cache_path=str(cache_dir / f"chaos_seq_seed{seed}.npy"),
        )
    prot = _chaos_cache[seed]
    arr = x.numpy()
    return torch.from_numpy(np.stack([prot.protect_feature(arr[i], seed_index=1, iom_type="min")[2] for i in range(len(arr))]))


def iom_encode(cls, xt, seed, **kw):
    m = cls(emb_size=xt.shape[-1], seed=seed, **kw)
    aux = m.setup(seed=seed)
    return m.hashing(xt, aux)[0]


def parse_lfw_pairs(pairs_path):
    lines = [ln.strip().split("\t") for ln in pairs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n_folds, n_per_class = int(lines[0][0]), int(lines[0][1])
    folds, idx = [], 1
    for _ in range(n_folds):
        fp = []
        for _ in range(n_per_class):
            name, i1, i2 = lines[idx]
            fp.append((f"{name}/{name}_{int(i1):04d}.jpg", f"{name}/{name}_{int(i2):04d}.jpg", 1))
            idx += 1
        for _ in range(n_per_class):
            n1, i1, n2, i2 = lines[idx]
            fp.append((f"{n1}/{n1}_{int(i1):04d}.jpg", f"{n2}/{n2}_{int(i2):04d}.jpg", 0))
            idx += 1
        folds.append(fp)
    return folds


def eval_10fold(folds, path_to_idx, score_fn):
    fold_scores, fold_labels = [], []
    for fold in folds:
        i1 = np.array([path_to_idx[p1] for p1, _, _ in fold], dtype=np.int64)
        i2 = np.array([path_to_idx[p2] for _, p2, _ in fold], dtype=np.int64)
        lbl = np.array([y for _, _, y in fold], dtype=np.int64)
        fold_scores.append(score_fn(i1, i2).astype(np.float64))
        fold_labels.append(lbl)

    fold_accs, fold_eers = [], []
    for f in range(10):
        tr_s = np.concatenate([fold_scores[k] for k in range(10) if k != f])
        tr_y = np.concatenate([fold_labels[k] for k in range(10) if k != f])
        order = np.argsort(tr_s)
        s_sorted, y_sorted = tr_s[order], tr_y[order]
        cum_pos = np.cumsum(y_sorted)
        cum_neg = np.arange(1, len(y_sorted) + 1) - cum_pos
        best_k = int(np.argmax(cum_neg + (y_sorted.sum() - cum_pos)))
        thresh = s_sorted[best_k] if best_k + 1 == len(s_sorted) else 0.5 * (s_sorted[best_k] + s_sorted[best_k + 1])
        fold_accs.append(float(((fold_scores[f] >= thresh).astype(np.int64) == fold_labels[f]).mean()))
        fold_eers.append(evaluate_performance(fold_scores[f][fold_labels[f] == 1], fold_scores[f][fold_labels[f] == 0]).eer)

    all_s = np.concatenate(fold_scores)
    all_y = np.concatenate(fold_labels)
    res_pool = evaluate_performance(all_s[all_y == 1], all_s[all_y == 0])
    return {
        "acc_10fold_mean": float(np.mean(fold_accs)),
        "acc_10fold_std": float(np.std(fold_accs)),
        "eer_10fold_mean": float(np.mean(fold_eers)),
        "eer_10fold_std": float(np.std(fold_eers)),
        "pooled_eer": float(res_pool.eer),
        "pooled_gar1": float(res_pool.gar_at_far[0.01]),
        "pooled_gar01": float(res_pool.gar_at_far[0.001]),
    }


def main():
    res_dir = OUT_DIR / "results"
    cache_dir = OUT_DIR / "cache"
    res_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    min_seed = min(SEEDS)

    folds = parse_lfw_pairs(PAIRS_FILE)
    unique_paths = sorted({p for fold in folds for p1, p2, _ in fold for p in (p1, p2)})
    path_to_idx = {p: i for i, p in enumerate(unique_paths)}
    feat_dict = torch.load(EMB_FILE, map_location="cpu", weights_only=True)
    x = torch.stack([feat_dict[p] for p in unique_paths]).float()
    x_np = x.numpy()
    print(f"Loaded {len(unique_paths)} LFW 10-fold embeddings.")

    methods = [
        ("Original",            None,                                                                    "cos"),
        ("BioHashing-512",      lambda xt, s: biohashing_encode(xt, s, L=512),                           "hamming"),
        ("BioHashing-2048",     lambda xt, s: biohashing_encode(xt, s, L=2048),                          "hamming"),
        ("GRP-IoM",             lambda xt, s: iom_encode(GRP, xt, s, m=300, q=16),                       "exact"),
        ("URP-IoM",             lambda xt, s: iom_encode(URP, xt, s, m=600, w=250, p=2),                 "exact"),
        ("IMM",                 lambda xt, s: iom_encode(IMM, xt, s, m=300, r=16),                       "exact"),
        ("In-AVET",             lambda xt, s: torch.from_numpy(in_avet(xt.numpy(), seed=s, config=InAVETConfig(k=300, g=16))), "exact"),
        ("SWG-MinHash",         lambda xt, s: torch.from_numpy(swg_minhash(xt.numpy(), seed=s)),         "jac"),
        ("Chaos-IoM",           lambda xt, s: chaos_encode(xt, s, min_seed, cache_dir),                  "exact"),
        ("PoB (Plain Hamming)", lambda xt, s: pob_encode(xt, beta=0.78, L=2048, seed=s),                 "hamming"),
        ("PoB (beta=1.0)",      None,                                                                    "pob_weighted_1.0"),
        ("PoB (beta=0.78)",     None,                                                                    "pob_weighted_0.78"),
    ]

    results, csv_rows = {}, []
    for name, enc_fn, mode in methods:
        t0 = time.perf_counter()
        cur_seeds = (SEEDS[0],) if name == "Original" else SEEDS
        runs = []
        for s in cur_seeds:
            if mode == "cos":
                sf = lambda i1, i2: (x_np[i1] * x_np[i2]).sum(axis=-1)
            elif mode.startswith("pob_weighted_"):
                beta_val = float(mode.split("_")[-1])
                c_e = pob_encode(x.to(DEVICE), beta=beta_val, L=2048, seed=s).float().cpu().numpy()
                w_q, c_bar = pob_query_weights(x.to(DEVICE), beta=beta_val, L=2048, seed=s, r0=0.65)
                c_cent = c_e - c_bar.cpu().numpy()[None, :]
                w_np = w_q.cpu().numpy()
                sf = lambda i1, i2, cc=c_cent, ww=w_np: 0.5 + (cc[i1] * ww[i2]).sum(axis=-1)
            else:
                codes = enc_fn(x, s).numpy()
                if mode == "jac":
                    L_c = codes.shape[-1]

                    def sf(i1, i2, c=codes, Lc=L_c):
                        m = (c[i1] == c[i2]).sum(axis=-1).astype(np.float32)
                        return m / (2.0 * Lc - m)
                else:
                    sf = lambda i1, i2, c=codes: (c[i1] == c[i2]).mean(axis=-1, dtype=np.float32)

            r = eval_10fold(folds, path_to_idx, sf)
            r["seed"] = s
            runs.append(r)

        agg = {
            "acc_10fold_mean": float(np.mean([r["acc_10fold_mean"] * 100 for r in runs])),
            "acc_10fold_seed_std": float(np.std([r["acc_10fold_mean"] * 100 for r in runs])),
            "acc_10fold_fold_std": float(np.mean([r["acc_10fold_std"] * 100 for r in runs])),
            "eer_10fold_mean": float(np.mean([r["eer_10fold_mean"] * 100 for r in runs])),
            "eer_10fold_seed_std": float(np.std([r["eer_10fold_mean"] * 100 for r in runs])),
            "pooled_eer_mean": float(np.mean([r["pooled_eer"] * 100 for r in runs])),
            "pooled_eer_std": float(np.std([r["pooled_eer"] * 100 for r in runs])),
            "pooled_gar1_mean": float(np.mean([r["pooled_gar1"] * 100 for r in runs])),
            "pooled_gar01_mean": float(np.mean([r["pooled_gar01"] * 100 for r in runs])),
            "per_seed": runs,
        }
        results[name] = agg
        csv_rows.append({
            "method": name,
            "acc_10fold_mean": round(agg["acc_10fold_mean"], 4),
            "acc_10fold_fold_std": round(agg["acc_10fold_fold_std"], 4),
            "acc_10fold_seed_std": round(agg["acc_10fold_seed_std"], 4),
            "eer_10fold_mean": round(agg["eer_10fold_mean"], 4),
            "pooled_eer_mean": round(agg["pooled_eer_mean"], 4),
            "pooled_eer_std": round(agg["pooled_eer_std"], 4),
            "pooled_gar1_mean": round(agg["pooled_gar1_mean"], 4),
            "pooled_gar01_mean": round(agg["pooled_gar01_mean"], 4),
        })
        print(
            f"  {name:20s} | 10-fold Acc={agg['acc_10fold_mean']:.2f}+/-{agg['acc_10fold_fold_std']:.2f}%"
            f" | Pooled EER={agg['pooled_eer_mean']:.2f}+/-{agg['pooled_eer_std']:.2f}%"
            f" | GAR@1%={agg['pooled_gar1_mean']:.2f}% | GAR@0.1%={agg['pooled_gar01_mean']:.2f}% ({time.perf_counter()-t0:.1f}s)"
        )

    out_json = res_dir / "lfw_10fold_evaluation.json"
    out_csv = res_dir / "lfw_10fold_evaluation.csv"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"\nSaved -> {out_json}, {out_csv}")


if __name__ == "__main__":
    main()
