# Parity-of-Band (PoB) Hashing

Official reference implementation for **Parity-of-Band (PoB) Hashing**, a lightweight cancelable face template protection scheme for IoT face recognition.

## Method Overview

Given a unit-norm face feature $x \in \mathbb{R}^{d}$ ($d = 512$, ArcFace) and a user-specific random seed $k$:

1. **Blockwise 3-Layer SORF Projection (FWHT)**: projects $x$ into $z \in \mathbb{R}^{L}$ ($L = 2048$) without storing a dense projection matrix, so each projected coordinate approximately follows $\mathcal{N}(0, 1)$.
2. **Rescaled Gaussian CDF Uniformization**: maps $z_i$ onto $(-1, 1)$ via $u_i = \operatorname{erf}(z_i / \sqrt{2})$.
3. **PoB Encoding**: encodes each uniformized coordinate with shifted periodic parity bands of width $\beta$:
   $$c_i = \lfloor u_i / \beta + \rho_i \rfloor \bmod 2, \quad \rho_i \sim \mathcal{U}[0, 2).$$
4. **Debiased Reliability-Weighted Hamming Matcher**: centers each enrolled bit at its offset-dependent prior $\bar{c}_i = \Pr(c_i = 1 \mid \rho_i)$ and weights bits by query reliability, operating directly on the same $L$-bit (**256-byte**) binary template.

### Default Parameters

| Parameter | Default | Description |
| :--- | :---: | :--- |
| $d$ | `512` | Input face embedding dimension (ArcFace) |
| $L$ | `2048` | Protected binary template length (**256 bytes**) |
| $\beta$ | `0.78` | Periodic band width on $(-1, 1)$ |
| $r_0$ | `0.65` | Nominal genuine correlation for reliability weights |
| SORF layers | `3` | Number of Walsh–Hadamard + diagonal sign layers |
| Seeds | `101–105` | Five random seeds used in evaluation |

## Repository Structure

```text
PoB-Hashing/
├── src/                               # Proposed scheme and competing baselines
│   ├── pob_hashing.py                 # PoB Hashing (PyTorch)
│   ├── numpy_impl.py                  # Unified NumPy/SciPy implementation (PoB, GRP-IoM, URP-IoM, IMM)
│   ├── LSH.py                         # GRP-IoM, URP-IoM, IMM
│   ├── in_avet.py                     # In-AVET
│   ├── swg_minhash.py                 # SWG-MinHash
│   ├── hadamard.py                    # Walsh–Hadamard helper
│   ├── chaosIom/                      # Chaos-IoM
│   ├── zhang_sphhash/                 # SphHash
│   └── dsh_fh/                        # DSH-FH
├── experiments/                       # Core evaluation and plotting modules
│   ├── matching.py                    # Matching helpers
│   ├── evaluatePerformance.py         # EER, GAR@FAR, ROC evaluation
│   ├── evaluateUnlinkability.py       # Unlinkability (D_sys) computation and plotting
│   └── evaluateRevocability.py        # Revocability computation and plotting
└── scripts/                           # Paper experiment scripts
    ├── recognition_comparison.py      # Sec. IV-D / Table III & Fig. 5 (4 datasets x 5 seeds + 95% CIs)
    ├── parameter_selection_muct.py    # Sec. IV-C / Fig. 4 (held-out MUCT parameter sweep)
    ├── cpu_timing_benchmark.py        # Sec. IV-E / Table IV (single-threaded CPU timing & storage)
    ├── lfw_10fold_evaluation.py       # Standard LFW 10-fold protocol (6,000 official pairs)
    ├── inversion_and_arm_attack.py    # Sec. V-A & V-H / Tables V, VI & IX (linear, Adam, spectral & multi-record ARM)
    ├── unlinkability_and_revocability.py # Sec. V-B & V-C / Fig. 6 (D_sys unlinkability & 100-seed revocability)
    ├── brute_force_and_faa.py         # Sec. V-D & V-E / Fig. 7 & Table VII (bit uniformity, 1.524M BFA & FAA complexity)
    ├── faceless_forgery_attack.py     # Sec. V-F (seed-only c_0 / c^opt faceless forgery & prior-centering ablation)
    └── preimage_ga_attack.py          # Sec. V-G / Table VIII (black-box GA pre-image attack: BioHashing vs. PoB)
```

## Installation

```bash
pip install -r requirements.txt
```

## Reproducing Paper Experiments

We include `data/LFW.pt` (shape `(127, 12, 512)`, `float32`, unit-norm 512-D ArcFace features; no raw images or identity labels, provided for academic reproducibility only) and set `DATASETS = ("LFW",)` by default so the main, timing, and security scripts run out of the box.
To reproduce all four datasets, place `CASIA-WebFace.pt`, `ColorFeret.pt`, and `FEI.pt` (same `(127, 12, 512)` format) in `./data` and set `POB_DATASETS=LFW,CASIA-WebFace,ColorFeret,FEI`. Additional data files used by individual scripts:

- `data/muct_heldout_127_12_512.pt`: held-out MUCT ArcFace feature tensor of shape `(127, 12, 512)` (`float32`, unit-norm) for `scripts/parameter_selection_muct.py`.
- `data/pairs.txt`: official LFW 10-fold verification pairs file (tab-separated header `10\t300` followed by 6,000 genuine/impostor pairs) for `scripts/lfw_10fold_evaluation.py`.
- `data/lfw/lfw_10fold_embeddings.pt`: dictionary mapping relative LFW image paths (e.g., `"Aaron_Peirsol/Aaron_Peirsol_0001.jpg"`) to 512-D unit-norm `torch.Tensor` embeddings for `scripts/lfw_10fold_evaluation.py`.

All scripts read from `./data` and save results/figures to `./outputs` by default; you can override paths either by editing the constants at the top of each script or via environment variables (`POB_DATA_DIR`, `POB_OUT_DIR`, `POB_HELDOUT_PT`, `LFW_DIR`, `PAIRS_FILE`, `POB_LFW_EMB`).

### Implementation Notes

- **Independent PRNGs**: The PyTorch (`src/pob_hashing.py`) and NumPy (`src/numpy_impl.py`) implementations use independent random number generators (`torch.Generator` vs. `np.random.default_rng`) and should not be mixed for the same user seed.
- **Template bit-packing**: `encode()` / `pob_encode_np()` return unpacked `uint8` binary arrays of length `L = 2048` (one bit per byte) for convenient vectorized matching; pack to 256 bytes for storage or transmission via `np.packbits(c)`.

```bash
# 1. Recognition performance comparison (Sec. IV-D, Table III & Fig. 5)
python scripts/recognition_comparison.py

# 2. Parameter selection on held-out MUCT (Sec. IV-C, Fig. 4)
python scripts/parameter_selection_muct.py

# 3. Single-threaded CPU timing & template size benchmark (Sec. IV-E, Table IV)
python scripts/cpu_timing_benchmark.py

# 4. Standard LFW 10-fold verification (6,000 official pairs)
python scripts/lfw_10fold_evaluation.py

# 5. Non-invertibility & multi-record ARM attacks (Sec. V-A & V-H, Tables V, VI & IX)
python scripts/inversion_and_arm_attack.py

# 6. Unlinkability & revocability evaluation (Sec. V-B & V-C, Fig. 6)
python scripts/unlinkability_and_revocability.py

# 7. Bit uniformity, 1.524M brute-force attack & FAA complexity (Sec. V-D & V-E, Fig. 7 & Table VII)
python scripts/brute_force_and_faa.py

# 8. Faceless forgery attack & prior-centering ablation (Sec. V-F)
python scripts/faceless_forgery_attack.py

# 9. Black-box GA pre-image attack (Sec. V-G, Table VIII)
python scripts/preimage_ga_attack.py
```

## License

This project is released under the [MIT License](LICENSE).
