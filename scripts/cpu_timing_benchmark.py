# Single-threaded CPU timing and template size benchmark (Table IV).
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import csv
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from src.numpy_impl import (
    pob_encode_np,
    pob_query_weights_np,
    pob_match_np,
    pob_match_weighted_np,
    GRP_NP,
    URP_NP,
    IMM_NP,
)
from src.in_avet import in_avet, InAVETConfig
from src.swg_minhash import swg_minhash
from src.chaosIom.protection import ChaosBasedProtection
from src.zhang_sphhash.cake_cutting import PartialCakeCuttingTransform
from src.zhang_sphhash.spherical_hashing import train_spherical_hashing
from src.dsh_fh.dsh import train_dsh
from src.dsh_fh.feature_hashing import FeatureHasher

# Configuration
DATA_DIR = Path(os.environ.get("POB_DATA_DIR", "data"))
OUT_DIR = Path(os.environ.get("POB_OUT_DIR", "outputs"))
DATASET = os.environ.get("POB_DATASET", "LFW")
SEED = 101
D = 512
N_GEN = 300
N_MATCH = 2000


def get_cpu_name():
    try:
        if platform.system() == "Windows":
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                text=True, timeout=5,
            ).strip()
            if out:
                return out
    except Exception:
        pass
    return platform.processor() or platform.machine()


def bench_ms(fn, n, warmup=10):
    for i in range(warmup):
        fn(i)
    times = []
    for i in range(n):
        t0 = time.perf_counter()
        fn(i)
        times.append((time.perf_counter() - t0) * 1e3)
    return float(statistics.median(times)), float(np.mean(times)), float(np.std(times))


def code_bytes(arr):
    arr = np.asarray(arr)
    mx = int(arr.max())
    bits = int(math.ceil(math.log2(mx + 1))) if mx > 1 else 1
    return int(math.ceil(arr.size * bits / 8.0))


def jaccard(a, b):
    m = int((a == b).sum())
    return m / (2 * len(a) - m)


def biohashing_setup(seed, L=512):
    rng = np.random.RandomState(seed)
    blocks = []
    for _ in range((L + D - 1) // D):
        Q, R = np.linalg.qr(rng.randn(D, D))
        s = np.sign(np.diag(R))
        s[s == 0] = 1.0
        blocks.append((Q * s[None, :]).astype(np.float32))
    return np.concatenate(blocks, axis=1)[:, :L]


def main():
    res_dir = OUT_DIR / "results"
    cache_dir = OUT_DIR / "cache"
    res_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    env_info = {
        "cpu": get_cpu_name(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "device": "CPU (single-thread, unified pure NumPy/SciPy for all BTP schemes)",
    }
    print("Benchmark environment:")
    for k, v in env_info.items():
        print(f"  {k}: {v}")

    data_np = torch.load(DATA_DIR / f"{DATASET}.pt", map_location="cpu", weights_only=True).float().numpy()
    flat_np = np.ascontiguousarray(data_np.reshape(-1, D), dtype=np.float32)
    rows = []

    # PoB (L=2048, beta=0.78)
    pob_en_med, pob_en_mean, _ = bench_ms(
        lambda i: pob_encode_np(flat_np[i % len(flat_np)], beta=0.78, L=2048, seed=SEED), N_GEN
    )
    pob_qw_med, _, _ = bench_ms(
        lambda i: pob_query_weights_np(flat_np[i % len(flat_np)], beta=0.78, L=2048, seed=SEED, r0=0.65), N_GEN
    )
    c_pob = [pob_encode_np(flat_np[i], beta=0.78, L=2048, seed=SEED) for i in range(100)]
    w_pob, c_bar = pob_query_weights_np(flat_np[:100], beta=0.78, L=2048, seed=SEED, r0=0.65)
    pob_mw_med, _, _ = bench_ms(lambda i: pob_match_weighted_np(c_pob[i % 100], w_pob[(i + 1) % 100], c_bar), N_MATCH)
    pob_mh_med, _, _ = bench_ms(lambda i: pob_match_np(c_pob[i % 100], c_pob[(i + 1) % 100]), N_MATCH)
    rows.append(dict(
        method="PoB", library="NumPy/SciPy (CPU 1T)", training_free=True,
        token_build_ms=0.0, gen_cold_ms=pob_en_med, gen_cold_mean_ms=pob_en_mean,
        gen_cached_ms=pob_en_med, query_prep_ms=pob_qw_med,
        match_ms=pob_mw_med, match_hamming_ms=pob_mh_med, template_bytes=2048 // 8,
    ))

    # BioHashing-512
    t0 = time.perf_counter()
    R_bh = biohashing_setup(SEED, L=512)
    setup_ms = (time.perf_counter() - t0) * 1e3
    cold_med, cold_mean, _ = bench_ms(
        lambda i: ((flat_np[i % len(flat_np)] @ biohashing_setup(SEED, 512)) >= 0).astype(np.uint8), n=30, warmup=3
    )
    cached_med, _, _ = bench_ms(lambda i: ((flat_np[i % len(flat_np)] @ R_bh) >= 0).astype(np.uint8), N_GEN)
    c1 = ((flat_np[:100] @ R_bh) >= 0).astype(np.uint8)
    c2 = ((flat_np[100:200] @ R_bh) >= 0).astype(np.uint8)
    m_med, _, _ = bench_ms(lambda i: float((c1[i % 100] == c2[i % 100]).mean()), N_MATCH)
    rows.append(dict(
        method="BioHashing", library="NumPy/SciPy (CPU 1T)", training_free=True,
        token_build_ms=setup_ms, gen_cold_ms=cold_med, gen_cold_mean_ms=cold_mean,
        gen_cached_ms=cached_med, query_prep_ms=cold_med,
        match_ms=m_med, match_hamming_ms=m_med, template_bytes=512 // 8,
    ))

    # GRP-IoM, URP-IoM, IMM
    for name, cls, kw in (
        ("GRP-IoM", GRP_NP, dict(m=300, q=16)),
        ("URP-IoM", URP_NP, dict(m=600, w=250, p=2)),
        ("IMM",     IMM_NP, dict(m=300, r=16)),
    ):
        model = cls(emb_size=D, seed=SEED, **kw)
        t0 = time.perf_counter()
        aux = model.setup(seed=SEED)
        setup_ms = (time.perf_counter() - t0) * 1e3
        cold_med, cold_mean, _ = bench_ms(
            lambda i, m=model: m.hashing(flat_np[i % len(flat_np):i % len(flat_np) + 1], m.setup(seed=SEED))[0],
            n=100, warmup=5,
        )
        cached_med, _, _ = bench_ms(
            lambda i, m=model, a=aux: m.hashing(flat_np[i % len(flat_np):i % len(flat_np) + 1], a)[0], N_GEN
        )
        c1 = model.hashing(flat_np[:100], aux)[0]
        c2 = model.hashing(flat_np[100:200], aux)[0]
        m_med, _, _ = bench_ms(lambda i, a=c1, b=c2: float((a[i % 100] == b[i % 100]).mean()), N_MATCH)
        rows.append(dict(
            method=name, library="NumPy/SciPy (CPU 1T)", training_free=True,
            token_build_ms=setup_ms, gen_cold_ms=cold_med, gen_cold_mean_ms=cold_mean,
            gen_cached_ms=cached_med, query_prep_ms=cold_med,
            match_ms=m_med, match_hamming_ms=m_med, template_bytes=code_bytes(c1[0]),
        ))

    # In-AVET
    in_cfg = InAVETConfig(k=300, g=16)
    cold_med, cold_mean, _ = bench_ms(lambda i: in_avet(flat_np[i % len(flat_np)], seed=SEED, config=in_cfg), n=40, warmup=3)
    c1 = in_avet(flat_np[:100], seed=SEED, config=in_cfg)
    c2 = in_avet(flat_np[100:200], seed=SEED, config=in_cfg)
    m_med, _, _ = bench_ms(lambda i: float((c1[i % 100] == c2[i % 100]).mean()), N_MATCH)
    rows.append(dict(
        method="In-AVET", library="NumPy/SciPy (CPU 1T)", training_free=True,
        token_build_ms=0.0, gen_cold_ms=cold_med, gen_cold_mean_ms=cold_mean,
        gen_cached_ms=cold_med, query_prep_ms=cold_med,
        match_ms=m_med, match_hamming_ms=m_med, template_bytes=code_bytes(c1[0]),
    ))

    # SWG-MinHash
    cold_med, cold_mean, _ = bench_ms(lambda i: swg_minhash(flat_np[i % len(flat_np)], seed=SEED), n=150, warmup=5)
    c1 = swg_minhash(flat_np[:100], seed=SEED)
    c2 = swg_minhash(flat_np[100:200], seed=SEED)
    m_med, _, _ = bench_ms(lambda i: jaccard(c1[i % 100], c2[i % 100]), N_MATCH)
    rows.append(dict(
        method="SWG-MinHash", library="NumPy/SciPy (CPU 1T)", training_free=True,
        token_build_ms=0.0, gen_cold_ms=cold_med, gen_cold_mean_ms=cold_mean,
        gen_cached_ms=cold_med, query_prep_ms=cold_med,
        match_ms=m_med, match_hamming_ms=m_med, template_bytes=1024 // 8,
    ))

    # Chaos-IoM
    chaos = ChaosBasedProtection(
        dimension=D, sequence_length=10000, generate_chaos_first=True,
        sequence_cache_path=str(cache_dir / "chaos_seq_timing.npy"),
    )

    def chaos_cold(i):
        u, v, w = chaos._generate_chaos_sequences(chaos.sequence_length)
        chaos.x_I, chaos.y_I, chaos.z_I = u, v, w
        chaos.Pi_n = chaos._find_dimension_indices(u)
        chaos.C_s = chaos._generate_chaos_seed(chaos.Pi_n, seed_index=1)
        return chaos.protect_feature(flat_np[i % len(flat_np)], seed_index=1, iom_type="min")

    cold_med, cold_mean, _ = bench_ms(chaos_cold, n=40, warmup=3)
    cached_med, _, _ = bench_ms(
        lambda i: chaos.protect_feature(flat_np[i % len(flat_np)], seed_index=1, iom_type="min"), n=80, warmup=5
    )
    c1_ch = chaos.protect_feature(flat_np[0], seed_index=1, iom_type="min")[2]
    c2_ch = chaos.protect_feature(flat_np[1], seed_index=1, iom_type="min")[2]
    m_med, _, _ = bench_ms(lambda i: float((c1_ch == c2_ch).mean()), N_MATCH)
    rows.append(dict(
        method="Chaos-IoM", library="NumPy/SciPy (CPU 1T)", training_free=True,
        token_build_ms=max(0.0, cold_med - cached_med), gen_cold_ms=cold_med, gen_cold_mean_ms=cold_mean,
        gen_cached_ms=cached_med, query_prep_ms=cold_med,
        match_ms=m_med, match_hamming_ms=m_med, template_bytes=code_bytes(c1_ch),
    ))

    # SphHash (training-based)
    t0 = time.perf_counter()
    cake = PartialCakeCuttingTransform(input_dim=D, partial_dim=512, seed=SEED)
    sph = train_spherical_hashing(
        cake.transform(data_np[:, :6].reshape(-1, D)), code_length=1024,
        sample_size="all", epsilon_mean=0.05, epsilon_std=0.075, max_iter=25,
        seed=SEED, permutation_seed=SEED + 100_000,
    )
    build_ms = (time.perf_counter() - t0) * 1e3
    cached_med, cached_mean, _ = bench_ms(
        lambda i: sph.encode(cake.transform(flat_np[i % len(flat_np)][None, :]))[0], N_GEN
    )
    c1 = sph.encode(cake.transform(flat_np[:100]))
    c2 = sph.encode(cake.transform(flat_np[100:200]))
    m_med, _, _ = bench_ms(lambda i: jaccard(c1[i % 100], c2[i % 100]), N_MATCH)
    rows.append(dict(
        method="SphHash", library="NumPy/SciPy (CPU 1T)", training_free=False,
        token_build_ms=build_ms, gen_cold_ms=cached_med, gen_cold_mean_ms=cached_mean,
        gen_cached_ms=cached_med, query_prep_ms=cached_med,
        match_ms=m_med, match_hamming_ms=m_med, template_bytes=1024 // 8,
    ))

    # DSH-FH (training-based)
    t0 = time.perf_counter()
    dsh = train_dsh(data_np[:, :6].reshape(-1, D), code_length=1024, kmeans_iter=5, adjacent_groups=3, seed=SEED)
    hasher = FeatureHasher(feature_dim=D, code_length=1024, q=2, seed=SEED)
    keys = hasher.generate_keys(200, seed=SEED + 100_000)
    build_ms = (time.perf_counter() - t0) * 1e3

    def dsh_one(i):
        x = flat_np[i % len(flat_np)][None, :]
        dsh.encode(x)
        seeds_p = hasher.permutation_seeds(x)[0]
        return hasher.make_templates(keys[i % 200][None, :], seeds_p[None, :])[0]

    cached_med, cached_mean, _ = bench_ms(dsh_one, N_GEN)
    c1 = np.stack([dsh_one(i) for i in range(100)])
    c2 = np.stack([dsh_one(i) for i in range(100, 200)])
    m_med, _, _ = bench_ms(lambda i: jaccard(c1[i % 100], c2[i % 100]), N_MATCH)
    rows.append(dict(
        method="DSH-FH", library="NumPy/SciPy (CPU 1T)", training_free=False,
        token_build_ms=build_ms, gen_cold_ms=cached_med, gen_cold_mean_ms=cached_mean,
        gen_cached_ms=cached_med, query_prep_ms=cached_med,
        match_ms=m_med, match_hamming_ms=m_med, template_bytes=2048 // 8,
    ))

    order = [
        "BioHashing", "GRP-IoM", "URP-IoM", "IMM", "In-AVET",
        "Chaos-IoM", "SWG-MinHash", "SphHash", "DSH-FH", "PoB",
    ]
    by_name = {r["method"]: r for r in rows}
    ordered = [by_name[m] for m in order]

    print(f"\n{'Scheme':14s} | {'Gen(ms)':>9s} | {'Cached(ms)':>10s} | {'Query(ms)':>9s} | {'Match(us)':>9s} | {'Size(B)':>7s} | {'Build/Tr(ms)':>12s}")
    for r in ordered:
        print(
            f"{r['method']:14s} | {r['gen_cold_ms']:9.2f} | {r['gen_cached_ms']:10.2f} | "
            f"{r['query_prep_ms']:9.2f} | {r['match_ms']*1000:9.2f} | {r['template_bytes']:7d} | {r['token_build_ms']:12.2f}"
        )

    out_json = res_dir / "cpu_timing_benchmark.json"
    out_csv = res_dir / "cpu_timing_benchmark.csv"
    out_json.write_text(json.dumps({"environment": env_info, "results": ordered}, indent=2), encoding="utf-8")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ordered[0].keys()))
        w.writeheader()
        w.writerows(ordered)
    print(f"\nSaved -> {out_json}, {out_csv}")


if __name__ == "__main__":
    main()
