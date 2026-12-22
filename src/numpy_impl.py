"""Pure NumPy/SciPy equivalent implementations of the four PyTorch-based BTP schemes:
  - PoB (SORF3 + erf uniformization + periodic parity + prior-centered reliability weights)
  - GRP-IoM
  - URP-IoM
  - IMM

Designed so that every mathematical step matches `src/pob_hashing.py` and `src/LSH.py`
one-to-one without PyTorch dependency, enabling a fully unified single-threaded
NumPy timing and recognition benchmark alongside BioHashing, In-AVET, SWG-MinHash,
Chaos-IoM, Zhang-SphHash, and DSH-FH.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.linalg import hadamard
from scipy.special import erf, erfinv

D = 512
BETA = 0.78
L_DEFAULT = 2048
LAYERS = 3
R0 = 0.65
SQRT2 = math.sqrt(2.0)


# =============================================================================
# 1. PoB (Parity-of-Band) — pure NumPy + SciPy
# =============================================================================

def fwht_np(x: np.ndarray) -> np.ndarray:
    """Normalized Fast Walsh-Hadamard Transform along the last dimension."""
    d = x.shape[-1]
    if d <= 0 or (d & (d - 1)) != 0:
        raise ValueError(f"Last dimension must be a power of 2, got {d}")
    orig_shape = x.shape
    y = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, d)
    h = 1
    while h < d:
        y = y.reshape(-1, d // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        # Concatenate along axis 2 matches torch.stack((a+b, a-b), dim=2)
        out = np.empty_like(y)
        out[:, :, 0, :] = a + b
        out[:, :, 1, :] = a - b
        y = out.reshape(-1, d)
        h *= 2
    return (y / np.float32(math.sqrt(d))).reshape(orig_shape)


def _derive_pob_params_np(
    d: int, L: int, seed: int, layers: int
) -> tuple[np.ndarray, np.ndarray]:
    """Derive random sign diagonals (n_blocks, layers, d) and offsets rho (L,) from seed."""
    n_blocks = math.ceil(L / d)
    rng = np.random.default_rng(int(seed))
    signs = (rng.integers(0, 2, size=(n_blocks, layers, d), dtype=np.int8) * 2 - 1).astype(np.float32)
    rho = (rng.random(L, dtype=np.float32) * np.float32(2.0))
    return signs, rho


def pob_project_np(
    x: np.ndarray,
    *,
    beta: float = BETA,
    L: int = L_DEFAULT,
    seed: int = 4023,
    layers: int = LAYERS,
    signs: np.ndarray | None = None,
    rho: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return SORF-projected z of shape (..., L) and offsets rho of shape (L,)."""
    if beta <= 0 or L <= 0:
        raise ValueError(f"beta and L must be positive, got beta={beta}, L={L}")
    xf = np.asarray(x, dtype=np.float32)
    d = xf.shape[-1]
    n_blocks = math.ceil(L / d)

    if signs is None or rho is None:
        signs, rho = _derive_pob_params_np(d, L, seed, layers)
    else:
        signs = np.asarray(signs, dtype=np.float32)
        rho = np.asarray(rho, dtype=np.float32)

    norms = np.linalg.norm(xf, axis=-1, keepdims=True)
    norms = np.maximum(norms, np.float32(1e-12))
    xn = xf / norms

    y = np.broadcast_to(xn[..., None, :], (*xn.shape[:-1], n_blocks, d)).copy()
    for k in range(layers):
        y = fwht_np(y * signs[:, k, :])
    z = (y * np.float32(math.sqrt(d))).reshape(*xn.shape[:-1], n_blocks * d)[..., :L]
    return z, rho


def pob_encode_np(
    x: np.ndarray,
    *,
    beta: float = BETA,
    L: int = L_DEFAULT,
    seed: int = 4023,
    layers: int = LAYERS,
    signs: np.ndarray | None = None,
    rho: np.ndarray | None = None,
) -> np.ndarray:
    """Encode features (..., D) into binary PoB templates (..., L), uint8."""
    z, rho = pob_project_np(x, beta=beta, L=L, seed=seed, layers=layers, signs=signs, rho=rho)
    u = erf(z / np.float32(SQRT2)).astype(np.float32)
    return (np.floor(u / np.float32(beta) + rho).astype(np.int32) & 1).astype(np.uint8)


def pob_query_weights_np(
    x: np.ndarray,
    *,
    beta: float = BETA,
    L: int = L_DEFAULT,
    seed: int = 4023,
    layers: int = LAYERS,
    r0: float = R0,
    signs: np.ndarray | None = None,
    rho: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute L1-normalized signed reliability weights w_q (..., L) and bit priors c_bar (L,)."""
    z, rho = pob_project_np(x, beta=beta, L=L, seed=seed, layers=layers, signs=signs, rho=rho)

    k_min = math.floor(-1.0 / beta) - 1
    if k_min % 2 == 0:
        k_min -= 1
    k_max = math.ceil(1.0 / beta) + 2
    odd_ks = np.arange(k_min, k_max + 1, 2, dtype=np.float32)

    a_u = np.clip(np.float32(beta) * (odd_ks[:, None] - rho[None, :]), -1.0, 1.0)
    b_u = np.clip(np.float32(beta) * (odd_ks[:, None] + np.float32(1.0) - rho[None, :]), -1.0, 1.0)
    valid = b_u > a_u

    c_bar = (np.float32(0.5) * np.maximum(b_u - a_u, np.float32(0.0))).sum(axis=0).astype(np.float32)

    eps = np.float32(1e-6)
    z_lo = np.where(
        a_u <= -1.0 + eps,
        np.float32(-12.0),
        np.float32(SQRT2) * erfinv(np.clip(a_u, -1.0 + eps, 1.0 - eps)).astype(np.float32),
    )
    z_hi = np.where(
        b_u >= 1.0 - eps,
        np.float32(12.0),
        np.float32(SQRT2) * erfinv(np.clip(b_u, -1.0 + eps, 1.0 - eps)).astype(np.float32),
    )

    zf = z.reshape(-1, L)
    inv_std = np.float32(1.0 / (math.sqrt(max(1.0 - r0 * r0, 1e-8)) * SQRT2))
    mean = np.float32(r0) * zf

    hi_cdf = np.float32(0.5) * (np.float32(1.0) + erf((z_hi[:, None, :] - mean[None, :, :]) * inv_std).astype(np.float32))
    lo_cdf = np.float32(0.5) * (np.float32(1.0) + erf((z_lo[:, None, :] - mean[None, :, :]) * inv_std).astype(np.float32))
    p = np.where(valid[:, None, :], np.maximum(hi_cdf - lo_cdf, np.float32(0.0)), np.float32(0.0)).sum(axis=0)

    diff = p - c_bar[None, :]
    denom = np.maximum(np.abs(diff).sum(axis=-1, keepdims=True), np.float32(1e-12))
    w_q = (diff / denom).astype(np.float32)
    return w_q.reshape(z.shape), c_bar


def pob_match_np(c1: np.ndarray, c2: np.ndarray) -> float:
    """Plain Hamming similarity in [0, 1]."""
    return float((c1 == c2).mean())


def pob_match_weighted_np(c_enroll: np.ndarray, w_query: np.ndarray, c_bar: np.ndarray) -> float:
    """Prior-centered Reliability-Weighted Hamming Similarity in [0, 1]."""
    return 0.5 + float(np.dot(c_enroll.astype(np.float32) - c_bar, w_query))


# =============================================================================
# 2. GRP-IoM — pure NumPy
# =============================================================================

class GRP_NP:
    def __init__(self, m: int, q: int, emb_size: int, seed: int | None = None):
        self.m = m
        self.q = q
        self.emb_size = emb_size
        self.seed = seed

    def setup(self, seed: int | None = None) -> np.ndarray:
        eff = self.seed if seed is None else seed
        rng = np.random.default_rng(None if eff is None else int(eff))
        return rng.standard_normal((self.m * self.q, self.emb_size), dtype=np.float32)

    def hashing(self, x: np.ndarray, R: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if R is None:
            R = self.setup()
        xf = np.asarray(x, dtype=np.float32)
        if xf.ndim == 1:
            xf = xf[None, :]
        code = (xf @ R.T).reshape(-1, self.m, self.q).argmax(axis=-1)
        return code, R


# =============================================================================
# 3. URP-IoM — pure NumPy
# =============================================================================

class URP_NP:
    def __init__(self, m: int, w: int, p: int, emb_size: int, seed: int | None = None):
        self.m = m
        self.w = w
        self.p = p
        self.emb_size = emb_size
        self.seed = seed

    def setup(self, seed: int | None = None) -> np.ndarray:
        eff = self.seed if seed is None else seed
        rng = np.random.default_rng(None if eff is None else int(eff))
        return np.argsort(rng.standard_normal((self.m * self.p, self.emb_size), dtype=np.float32), axis=1)

    def hashing(self, x: np.ndarray, R: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if R is None:
            R = self.setup()
        xf = np.asarray(x, dtype=np.float32)
        if xf.ndim == 1:
            xf = xf[None, :]
        code = xf[:, R].reshape(-1, self.m, self.p, self.emb_size).prod(axis=2)[:, :, :self.w].argmax(axis=2)
        return code, R


# =============================================================================
# 4. IMM — pure NumPy + SciPy
# =============================================================================

class IMM_NP:
    def __init__(self, m: int, r: int, emb_size: int, seed: int | None = None):
        self.m = m
        self.r = r
        self.emb_size = emb_size
        self.seed = seed

    def setup(self, seed: int | None = None) -> np.ndarray:
        eff = self.seed if seed is None else seed
        rng = np.random.default_rng(None if eff is None else int(eff))
        H = hadamard(self.emb_size).astype(np.float32)
        R = np.argsort(rng.random((self.m, self.emb_size), dtype=np.float32), axis=1)[:, :self.r]
        return H[R]  # (m, r, emb_size)

    def hashing(self, x: np.ndarray, H_n: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        if H_n is None:
            H_n = self.setup()
        xf = np.asarray(x, dtype=np.float32)
        if xf.ndim == 1:
            xf = xf[None, :]
        # H_n: (m, r, d), xf.T: (d, N) -> (m, r, N) -> (N, m, r)
        mat = np.matmul(H_n, xf.T).transpose(2, 0, 1)
        code = np.concatenate((mat.argmax(axis=2), mat.argmin(axis=2)), axis=1)
        return code, H_n
