"""PoB (Parity-of-Band) hashing: SORF3 + erf uniformization + periodic parity.

For a unit-norm feature x in R^D (D = 512):
  1. SORF3 projection:  z^{(b)} = sqrt(D) * H_D D_{b,3} H_D D_{b,2} H_D D_{b,1} x
  2. Uniformization:    u_i = erf(z_i / sqrt(2)) in (-1, 1)
  3. PoB quantization:  c_i = floor(u_i / beta + rho_i) % 2,  rho_i ~ U[0, 2)

Supports two matchers on the exact same binary enrolled template c in {0, 1}^L:
  - match(c1, c2)                         : symmetric Hamming similarity in [0, 1]
  - match_weighted(c_enroll, w_q, c_bar)  : Reliability-Weighted Hamming Similarity centered at 0.5
"""
import math
import torch

D = 512         # ArcFace feature dimension (power of 2 for FWHT)
BETA = 0.78     # band width on (-1, 1)
L = 2048        # protected binary template length in bits (256 bytes)
LAYERS = 3      # number of HD layers in SORF
R0 = 0.65       # nominal genuine feature correlation
SEED = 4023
SQRT2 = math.sqrt(2.0)


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Normalized Fast Walsh-Hadamard Transform along the last dimension."""
    d = x.shape[-1]
    if d <= 0 or (d & (d - 1)) != 0:
        raise ValueError(f"Last dimension must be a power of 2, got {d}")
    orig_shape = x.shape
    y = x.reshape(-1, d)
    h = 1
    while h < d:
        y = y.reshape(-1, d // (2 * h), 2, h)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, d)
        h *= 2
    return (y / math.sqrt(d)).reshape(orig_shape)


def _project(
    x: torch.Tensor, *, beta: float, L: int, seed: int, layers: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return SORF-projected z ~ N(0, 1) of shape (..., L) and offsets rho of shape (L,)."""
    if beta <= 0 or L <= 0:
        raise ValueError(f"beta and L must be positive, got beta={beta}, L={L}")
    if not x.is_floating_point():
        x = x.float()

    d = x.shape[-1]
    n_blocks = math.ceil(L / d)

    g = torch.Generator().manual_seed(seed)
    signs = (torch.randint(0, 2, (n_blocks, layers, d), generator=g) * 2 - 1).to(
        device=x.device, dtype=x.dtype
    )
    rho = (torch.rand(L, generator=g) * 2.0).to(device=x.device, dtype=x.dtype)

    x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    y = x.unsqueeze(-2).expand(*x.shape[:-1], n_blocks, d)
    for k in range(layers):
        y = fwht(y * signs[:, k, :])
    z = (y * math.sqrt(d)).reshape(*x.shape[:-1], n_blocks * d)[..., :L]
    return z, rho


def encode(
    x: torch.Tensor,
    *,
    beta: float = BETA,
    L: int = L,
    seed: int = SEED,
    layers: int = LAYERS,
) -> torch.Tensor:
    """Encode features (..., D) into binary PoB templates (..., L), uint8."""
    z, rho = _project(x, beta=beta, L=L, seed=seed, layers=layers)
    u = torch.erf(z / SQRT2)
    return torch.floor(u / beta + rho).remainder(2).to(torch.uint8)


def query_weights(
    x: torch.Tensor,
    *,
    beta: float = BETA,
    L: int = L,
    seed: int = SEED,
    layers: int = LAYERS,
    r0: float = R0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute L1-normalized signed reliability weights w_q (..., L) and bit priors c_bar (L,)."""
    z, rho = _project(x, beta=beta, L=L, seed=seed, layers=layers)

    # Odd integer bands k where u / beta + rho falls in [k, k + 1) inside (-1, 1)
    k_min = math.floor(-1.0 / beta) - 1
    if k_min % 2 == 0:
        k_min -= 1
    k_max = math.ceil(1.0 / beta) + 2
    odd_ks = torch.arange(k_min, k_max + 1, 2, device=z.device, dtype=z.dtype)

    a_u = (beta * (odd_ks[:, None] - rho[None, :])).clamp(-1.0, 1.0)
    b_u = (beta * (odd_ks[:, None] + 1.0 - rho[None, :])).clamp(-1.0, 1.0)
    valid = b_u > a_u

    # Bit prior mean c_bar_i = P(c_i = 1 | rho_i) under U_e ~ U(-1, 1)
    c_bar = (0.5 * (b_u - a_u).clamp_min(0.0)).sum(dim=0)

    # Map odd-band endpoints back to Z-space: z = sqrt(2) * erfinv(u)
    eps = 1e-6
    z_lo = torch.where(a_u <= -1.0 + eps, -12.0, SQRT2 * torch.erfinv(a_u.clamp(-1.0 + eps, 1.0 - eps)))
    z_hi = torch.where(b_u >= 1.0 - eps, +12.0, SQRT2 * torch.erfinv(b_u.clamp(-1.0 + eps, 1.0 - eps)))

    # Genuine probability p_i = P(c_{e,i} = 1 | z_{q,i}) for Z_e ~ N(r0 * z_q, 1 - r0^2)
    zf = z.reshape(-1, L)
    inv_std = 1.0 / (math.sqrt(max(1.0 - r0 * r0, 1e-8)) * SQRT2)
    mean = r0 * zf
    hi_cdf = 0.5 * (1.0 + torch.erf((z_hi[:, None, :] - mean[None, :, :]) * inv_std))
    lo_cdf = 0.5 * (1.0 + torch.erf((z_lo[:, None, :] - mean[None, :, :]) * inv_std))
    p = torch.where(valid[:, None, :], (hi_cdf - lo_cdf).clamp_min(0.0), 0.0).sum(dim=0)

    # Signed deviation from prior, L1-normalized so S = 0.5 + sum((c_e - c_bar) * w_q) is centered at 0.5
    diff = p - c_bar[None, :]
    w_q = diff / diff.abs().sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return w_q.reshape(z.shape), c_bar


def match(c1: torch.Tensor, c2: torch.Tensor) -> float:
    """Symmetric Hamming similarity of two binary templates: k / L in [0, 1]."""
    return (c1 == c2).float().mean().item()


def match_weighted(c_enroll: torch.Tensor, w_query: torch.Tensor, c_bar: torch.Tensor) -> float:
    """Reliability-Weighted Hamming Similarity centered at 0.5."""
    return 0.5 + ((c_enroll.to(w_query.dtype) - c_bar) * w_query).sum().item()
