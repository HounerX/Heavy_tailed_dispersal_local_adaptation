#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Coupled-qx cline inference with shared grid predictions and parallel replicate fits.

Requires NumPy, pandas, SciPy, Matplotlib and threadpoolctl. CuPy is optional.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import os
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

# Limit native threads before importing NumPy. Workers also apply this limit
# when NumPy has already been imported in a notebook.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.optimize as optimize
import scipy.stats as stats
from scipy import special
from scipy.linalg import lapack
from threadpoolctl import threadpool_limits

try:
    from scipy.stats import qmc
    QMC_AVAILABLE = True
except Exception:
    qmc = None
    QMC_AVAILABLE = False

try:
    import cupy as cp
    GPU_AVAILABLE = cp.cuda.runtime.getDeviceCount() > 0
except Exception:
    cp = None
    GPU_AVAILABLE = False

# ==============================================================================
# 1. USER CONFIG
# ==============================================================================
# True: read deterministic_allele_frequency and draw N_REPS binomial datasets.
# False: fit the existing allele_frequency observations once, as before.
MRR_simulated_cline = True
N_REPS = 100
REPLICATE_SEED = 124
N_WORKERS = max(1, os.cpu_count() or 1)  # One process job per replicate
DATA_FILE = "bishop_simulated_cline.csv"
OUTPUT_DIR = "mrr_fit_outputs" if MRR_simulated_cline else "."

# Parameters & inference flags
INFER_SELECTION     = False
SYMMETRIC_SELECTION = False
INFER_K             = False

# Selection guesses. s_in is positive inside |x| <= b; s_out is the positive
# magnitude of negative selection outside |x| > b.
S_IN_GUESS    = 0.246
S_OUT_GUESS   = 0.372
B_PARAM_GUESS = 136

# Fixed steepness used only when INFER_K is False.
K_FIXED = 0.128

# Bounds/constraints (box bounds on single parameters).
TAIL_MASS_MAX = 0.9999
XI_MIN = 0        # xi may be set negative here if desired (matches R implementation)
XI_MAX = 0.49
XI_ZERO_EPS = 1e-10
S_MAX  = 0.99
K_MIN  = 0.001
K_MAX  = 5.0

# Coupled validity / identifiability constraints (NO total-variance assumption).
# Enforced by grid masking + smooth polishing penalty, not as box bounds.
ENFORCE_SIGMA_STAR_TRUNCATION = True
ENFORCE_RESOLUTION_FLOOR = True
CONSTRAINT_REL_TOL       = 1e-6
CONSTRAINT_PENALTY_SCALE = 1e6

# Moth data options.
FLIP_ALLELE_FREQUENCY = False

# Numerical controls.
SOLVE_DX = 0.1
DOMAIN_BOUND = 250.0


# Selection model option.
#   "bishop_linear"        -> continuous sigmoidal selection mimicking Bishop 1972 slope
#   "stepwise", "asym_step"  -> asymmetric step selection: +s_in inside, -s_out outside.
SELECTION_MODEL = "bishop_linear"
_model_key = SELECTION_MODEL.lower().strip()
if _model_key == "bishop_linear":
    SELECTION_TYPE = "bishop_linear"
elif _model_key in {"ramp", "linear"}:
    SELECTION_TYPE = "linear"
else:
    SELECTION_TYPE = "asym_step"

# Coupled_qx numerical controls.
FAST_STEP_BYPASS_Q = True
MAX_P_ITER = 700
P_TOL = 1e-7
MAX_QX_ITER = 2000
QX_TOL = 1e-6
QX_DAMPING = 1.0
PSEUDO_DT = 2.0

# Grid initialization.
GRID_INIT_POINTS = 100000
TOP_GRID_STARTS = 3
RANDOM_SEED = 120
NULL_GRID_SEED = RANDOM_SEED + 1
CPU_GRID_CHUNK_SIZE = 64
CPU_LIKELIHOOD_BATCH_SIZE = 4096
GPU_LIKELIHOOD_BATCH_SIZE = 32768
GPU_BATCH_SIZE = 512*4
USE_GPU_FOR_GRID_PRECOMPUTE = True
USE_GPU_FOR_GRID_LIKELIHOOD = True

# Direct user-editable bounds for both QMC grid sampling and local polishing.
# The grid samples exactly these intervals; there is no centered/focused shrinkage.
GRID_PARAMETER_BOUNDS = {
    "sigma_star_sq": (0.07, 100.0),
    "m_tail": (1e-5, 0.99),
    "gamma": (SOLVE_DX, 0.95 * DOMAIN_BOUND),
    "xi": (XI_MIN, XI_MAX),
    "sigma_tilde": (1e-3, 250.0),
    "b": (100.0, 200.0),
    "s_in": (1e-5, S_MAX),
    "s_out": (1e-5, S_MAX),
    "k": (K_MIN, K_MAX),
}

# Local polishing.
POLISH_MAXITER = 250          # matches simulated-inference script
POLISH_MAXFUN = 2500          # kept for signature compatibility; not forwarded
POLISH_FTOL = 1e-6            # matches simulated-inference script
POLISH_GTOL = 1e-5            # matches simulated-inference script

# Prediction cache.
PREDICTION_CACHE_SIZE = 4096
CACHE_KEY_DIGITS = 7

# Plot/export.
PLOT_REPLICATE = 1    # Plot one replicate; export fitted clines for all.
SAVE_PLOT = True
SHOW_PLOT = True
PLOT_FILE = "moth_coupled_qx_fast_fit.png"
SUMMARY_FILE = "moth_coupled_qx_fast_fit_summary_"+SELECTION_TYPE+".csv"
EXPORT_CLINES = True

plt.rcParams.update({
    "font.size": 11,
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Data and binomial replicate likelihoods
@dataclass
class ReplicateData:
    x: np.ndarray
    n: np.ndarray
    counts: np.ndarray             # replicate x unique location
    logcomb: np.ndarray
    samples: pd.DataFrame          # original sampling records
    deterministic_p: Optional[np.ndarray] = None


def load_data(path=DATA_FILE, simulated=MRR_simulated_cline, n_reps=N_REPS,
              seed=REPLICATE_SEED, flip=FLIP_ALLELE_FREQUENCY):
    df = pd.read_csv(path)
    frequency_column = "deterministic_allele_frequency" if simulated else "allele_frequency"
    required = ["x", "Total", frequency_column]
    missing = set(required).difference(df.columns)
    if missing:
        raise ValueError(f"Missing CSV columns: {sorted(missing)}")
    df = df.dropna(subset=required).copy()
    values = df[required].to_numpy(dtype=float)
    if not len(df) or not np.isfinite(values).all():
        raise ValueError("Sampling locations, frequencies and sample sizes must be finite.")
    x_raw = df["x"].to_numpy(dtype=float)
    n_raw = df["Total"].to_numpy(dtype=float)
    freq = df[frequency_column].to_numpy(dtype=float)
    if np.any((freq < 0) | (freq > 1)) or np.any(n_raw <= 0) or np.any(n_raw != np.rint(n_raw)):
        raise ValueError("Use frequencies in [0,1] and positive integer sample sizes.")
    n_raw = n_raw.astype(np.int64)
    x, inverse = np.unique(x_raw, return_inverse=True)
    n = np.bincount(inverse, weights=n_raw).astype(np.int64)
    deterministic_p = None

    if simulated:
        if flip:
            raise ValueError("Use FLIP_ALLELE_FREQUENCY=False for the deterministic carbonaria allele column.")
        if int(n_reps) != n_reps or n_reps < 1:
            raise ValueError("N_REPS must be a positive integer.")
        # Identical coordinates represent the same underlying deterministic cline.
        spread = df.groupby("x")[frequency_column].agg(["min", "max"])
        if np.any(spread["max"] - spread["min"] > 1e-12):
            raise ValueError("Repeated locations have different deterministic allele frequencies.")
        deterministic_p = np.bincount(inverse, weights=n_raw * freq) / n
        q_raw = freq * (2.0 - freq)
        rng = np.random.default_rng(seed)
        # Draw each original row independently, then combine repeated coordinates.
        k_raw = rng.binomial(n_raw[None, :], q_raw[None, :], size=(int(n_reps), len(df)))
    else:
        if flip:
            freq = 1.0 - freq
        k_raw = np.rint(freq * n_raw).astype(np.int64)[None, :]

    counts = np.zeros((len(k_raw), len(x)), dtype=np.int64)
    for row, site in enumerate(inverse):
        counts[:, site] += k_raw[:, row]
    logcomb = np.sum(special.gammaln(n + 1.0) - special.gammaln(counts + 1.0)
                     - special.gammaln(n[None, :] - counts + 1.0), axis=1)
    samples = pd.DataFrame({
        "replicate": np.repeat(np.arange(1, len(k_raw) + 1), len(df)),
        "sampling_record": np.tile(np.arange(1, len(df) + 1), len(k_raw)),
        "x": np.tile(x_raw, len(k_raw)),
        "Total": np.tile(n_raw, len(k_raw)),
        "observed_count": k_raw.ravel(),
        "allele_frequency": (k_raw / n_raw[None, :]).ravel(),
    })
    if simulated:
        samples["deterministic_allele_frequency"] = np.tile(freq, len(k_raw))
    return ReplicateData(x, n, counts, logcomb, samples, deterministic_p)


def log_likelihood(p_pred, counts, n, logcomb):
    q = carbonaria_pheno_prob_from_allele_np(p_pred)
    value = logcomb + np.sum(counts * np.log(q) + (n - counts) * np.log1p(-q))
    return float(value) if np.isfinite(value) else -np.inf


def likelihood_matrix(p_predictions, counts, n, logcomb, xp=np):
    """Score every candidate against every replicate without resolving clines."""
    p = xp.clip(p_predictions, 1e-12, 1.0 - 1e-12)
    q = xp.clip(p * (2.0 - p), 1e-12, 1.0 - 1e-12)
    scores = (xp.log(q) @ counts.T
              + xp.log1p(-q) @ (n[None, :] - counts).T
              + logcomb[None, :])
    return xp.where(xp.isfinite(scores), scores, -xp.inf)

def _next_pow2(n: int) -> int:
    return int(2 ** math.ceil(math.log2(max(2, int(n)))))

def carbonaria_pheno_prob_from_allele_np(p_allele: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p_allele, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    q = p * (2.0 - p)
    return np.clip(q, 1e-12, 1.0 - 1e-12)

def selection_profile_patch_np(x: np.ndarray, s_in: float, s_out: float, b_val: float, sel_type: str, k_val: float = 0.128) -> np.ndarray:
    """Selection coefficient for the fitted allele p."""
    x = np.asarray(x, dtype=np.float64)
    b_val = max(float(b_val), 1e-8)
    s_in = float(np.clip(s_in, 1e-12, S_MAX))
    s_out = float(np.clip(s_out, 1e-12, S_MAX))
    abs_x = np.abs(x)

    if sel_type == "bishop_linear":
        shift = np.log(s_out / s_in)
        fraction = special.expit(k_val * (abs_x - b_val) - shift)
        return (s_in - (s_in + s_out) * fraction).astype(np.float64)

    elif sel_type == "linear":
        raw_s = s_in * (1.0 - abs_x / b_val)
        return np.maximum(raw_s, -s_out).astype(np.float64)

    return np.where(abs_x <= b_val, s_in, -s_out).astype(np.float64)

def dominant_reaction_np(p: np.ndarray, s_vec: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    s_vec = np.clip(np.asarray(s_vec, dtype=np.float64), -S_MAX, S_MAX)
    return (s_vec * p * (1.0 - p) ** 2).astype(np.float64)


# ------------------------------------------------------------------------------
# Coupled validity constraints (no total-variance assumption).
# ------------------------------------------------------------------------------
def heavy_constraint_violation(theta: Sequence[float]) -> Tuple[float, str]:
    """
    Relative magnitude of coupled-constraint violation; 0.0 == feasible.

    Returned as a sum of scale-free relative exceedances so the optimiser gets a
    smooth direction back toward feasibility. None of these assume a total
    dispersal variance; each is a relationship among (sigma_star^2, m_tail, gamma,
    sigma_tilde).
    """
    sigma_star_sq, m_tail, gamma, _, sigma_tilde = [float(v) for v in theta[:5]]

    viol = 0.0
    reasons: List[str] = []

    if ENFORCE_RESOLUTION_FLOOR:
        if gamma < SOLVE_DX:
            viol += (SOLVE_DX - gamma) / SOLVE_DX
            reasons.append("gamma<dx")
        if sigma_tilde < SOLVE_DX:
            viol += (SOLVE_DX - sigma_tilde) / SOLVE_DX
            reasons.append("sigma_tilde<dx")

    if ENFORCE_SIGMA_STAR_TRUNCATION:
        # sigma_star^2 <= gamma^2 (1 - m_tail): truncated 2nd moment of mass on
        # |y|<=gamma cannot exceed gamma^2 times the mass there.
        cap = gamma * gamma * max(0.0, 1.0 - m_tail)
        if sigma_star_sq > cap * (1.0 + CONSTRAINT_REL_TOL):
            viol += (sigma_star_sq - cap) / max(cap, 1e-12)
            reasons.append("sigma_star^2>gamma^2(1-m_tail)")

    return (float(viol), ";".join(reasons) if reasons else "ok")


def heavy_constraints_feasible(theta: Sequence[float]) -> bool:
    return heavy_constraint_violation(theta)[0] <= 0.0


class SparseTridiagonalSolver:
    def __init__(self, n: int, diag_val: float, off_val: float):
        self.n = int(n)
        lower = np.full(self.n - 1, float(off_val), dtype=np.float64)
        diag = np.full(self.n, float(diag_val), dtype=np.float64)
        upper = np.full(self.n - 1, float(off_val), dtype=np.float64)

        diag[0] = 1.0
        diag[-1] = 1.0
        if self.n > 1:
            upper[0] = 0.0
            lower[-1] = 0.0

        gttrf = lapack.get_lapack_funcs("gttrf", (diag,))
        self.dl, self.d, self.du, self.du2, self.ipiv, info = gttrf(
            lower.copy(), diag.copy(), upper.copy()
        )
        if info != 0:
            raise FloatingPointError(f"LAPACK gttrf failed for tridiagonal system, info={info}.")
        self._gttrs = lapack.get_lapack_funcs("gttrs", (diag,))

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        rhs = np.asarray(rhs, dtype=np.float64)
        if rhs.size != self.n:
            raise ValueError("rhs length does not match tridiagonal factorization.")
        out, info = self._gttrs(
            self.dl, self.d, self.du, self.du2, self.ipiv, rhs.copy(), trans="N"
        )
        if info != 0:
            raise FloatingPointError(f"LAPACK gttrs failed for tridiagonal solve, info={info}.")
        return np.asarray(out, dtype=np.float64)

@dataclass
class KernelInfo:
    k_pos: np.ndarray
    grid_mass: float
    raw_grid_mass: float
    sigma_tail_proxy_sq: float
    ell_tail_sq: float

def make_gpd_positive_kernel(
    m_tail: float,
    gamma: float,
    xi: float,
    sigma_tilde: float,
    dx: float,
    n: int,
) -> KernelInfo:
    """Build the positive-side GPD tail kernel on the finite numerical habitat grid."""
    m_tail = float(m_tail)
    gamma = float(gamma)
    xi = float(xi)
    sigma_tilde = float(sigma_tilde)
    # For x in [-L, L], n grid points represent displacements from 0 to 2L.
    # Thus the finite habitat is already enforced by the length of this array.
    dist = np.arange(n, dtype=np.float64) * float(dx)
    k_pos = np.zeros(n, dtype=np.float64)

    if not (
        np.isfinite(m_tail)
        and 0.0 < m_tail < 1.0
        and np.isfinite(gamma)
        and gamma > 0.0
        and np.isfinite(xi)
        and XI_MIN <= xi <= XI_MAX
        and np.isfinite(sigma_tilde)
        and sigma_tilde > 0.0
    ):
        return KernelInfo(k_pos, 0.0, 0.0, 0.0, 0.0)

    mask = dist > gamma
    if np.any(mask):
        z = dist[mask] - gamma
        dens = np.zeros_like(z, dtype=np.float64)
        if abs(xi) <= XI_ZERO_EPS:
            dens = (m_tail / (2.0 * sigma_tilde)) * np.exp(-z / sigma_tilde)
        else:
            base = 1.0 + xi * z / sigma_tilde
            ok = base > 0.0   # for xi < 0 this truncates at the finite endpoint
            dens[ok] = (m_tail / (2.0 * sigma_tilde)) * np.power(base[ok], -1.0 / xi - 1.0)
        k_pos[mask] = dens * float(dx)

    # Renormalize the surviving (threshold-to-habitat) mass to carry exactly m_tail.
    raw_grid_mass = float(2.0 * np.sum(k_pos, dtype=np.float64))
    if raw_grid_mass > 1e-14:
        k_pos *= m_tail / raw_grid_mass

    grid_mass = float(2.0 * np.sum(k_pos, dtype=np.float64))
    sigma_tail_proxy_sq = float(2.0 * np.sum((dist ** 2) * k_pos, dtype=np.float64))
    ell_tail_sq = float(sigma_tail_proxy_sq / (2.0 * grid_mass)) if grid_mass > 1e-14 else 0.0
    return KernelInfo(k_pos, grid_mass, raw_grid_mass, sigma_tail_proxy_sq, ell_tail_sq)

# ==============================================================================
# 4. COUPLED_QX WORKSPACE
# ==============================================================================
class MothCoupledQxWorkspace:
    def __init__(
        self,
        x_obs: np.ndarray,
        solve_dx: float,
        domain_bound: float,
        b_guess: float,
        *,
        max_p_iter: Optional[int] = None,
        p_tol: Optional[float] = None,
        max_qx_iter: Optional[int] = None,
        qx_tol: Optional[float] = None,
        verbose: bool = True,
        label: str = "Fast solve grid",
    ):
        self.domain_bound = float(domain_bound)
        self.dx = float(solve_dx)
        self.max_p_iter = int(MAX_P_ITER if max_p_iter is None else max_p_iter)
        self.p_tol = float(P_TOL if p_tol is None else p_tol)
        self.max_qx_iter = int(MAX_QX_ITER if max_qx_iter is None else max_qx_iter)
        self.qx_tol = float(QX_TOL if qx_tol is None else qx_tol)
        self.verbose = bool(verbose)
        self.xs = np.arange(-self.domain_bound, self.domain_bound + self.dx / 2.0, self.dx, dtype=np.float64)
        self.n = int(self.xs.size)
        self.l_pad = _next_pow2(2 * self.n - 1)
        self.zeros_mid_len = int(self.l_pad - (2 * self.n - 1))

        x0 = self.xs[0]
        idx = np.searchsorted(self.xs, x_obs, side="right") - 1
        idx = np.clip(idx, 0, self.n - 2).astype(np.int64)
        x_left = self.xs[idx]
        x_right = self.xs[idx + 1]
        frac = (x_obs - x_left) / np.maximum(x_right - x_left, 1e-300)
        self.interp_idx = idx
        self.interp_frac = frac.astype(np.float64)

        self.pred_cache: OrderedDict[Tuple, np.ndarray] = OrderedDict()
        self.wpatch_fft_cache: OrderedDict[Tuple, Tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self.null_cache: OrderedDict[Tuple, np.ndarray] = OrderedDict()
        self.p_solver_cache: OrderedDict[Tuple, SparseTridiagonalSolver] = OrderedDict()
        self.q_solver_cache: OrderedDict[Tuple, SparseTridiagonalSolver] = OrderedDict()

        if self.verbose:
            print(f"{label}: N={self.n}, x=[{self.xs[0]:.3g}, {self.xs[-1]:.3g}], dx={self.dx}")

    def _interp_to_obs(self, y_full: np.ndarray) -> np.ndarray:
        i = self.interp_idx
        f = self.interp_frac
        return (y_full[i] * (1.0 - f) + y_full[i + 1] * f).astype(np.float64)

    def _cache_get(self, cache: OrderedDict, key: Tuple) -> Optional[np.ndarray]:
        val = cache.get(key)
        if val is None:
            return None
        cache.move_to_end(key)
        return val.copy()

    def _cache_put(self, cache: OrderedDict, key: Tuple, val: np.ndarray) -> None:
        if PREDICTION_CACHE_SIZE <= 0:
            return
        cache[key] = val.copy()
        cache.move_to_end(key)
        while len(cache) > int(PREDICTION_CACHE_SIZE):
            cache.popitem(last=False)

    def _compute_source_profile(self, sigma_star_sq: float, s_in: float, s_out: float, b_val: float, k_val: float) -> np.ndarray:
        # asym_step long-distance donor is the hard patch-membership indicator,
        # w_P(x) = 1{|x| <= b}.
        if SELECTION_TYPE in {"step", "asym_step"}:
            return (np.abs(self.xs) <= float(b_val)).astype(np.float64)

        # bishop_linear / linear: graded donor from the m_tail=0 local cline.
        s_vec = selection_profile_patch_np(self.xs, s_in, s_out, b_val, SELECTION_TYPE, k_val)
        zeros = np.zeros(self.n, dtype=np.float64)
        return self._solve_p_local(
            sigma_star_sq=sigma_star_sq,
            m_tail_eff=0.0,
            source_full=zeros,
            s_vec=s_vec,
            b_val=b_val,
            p_start=None,
        )

    def _source_and_fft(self, sigma_star_sq: float, s_in: float, s_out: float, b_val: float, k_val: float) -> Tuple[np.ndarray, np.ndarray]:
        key = (
            "wP_full",
            round(float(sigma_star_sq), CACHE_KEY_DIGITS),
            round(float(s_in), CACHE_KEY_DIGITS),
            round(float(s_out), CACHE_KEY_DIGITS),
            round(float(b_val), CACHE_KEY_DIGITS),
            round(float(k_val), CACHE_KEY_DIGITS),
        )
        cached = self.wpatch_fft_cache.get(key)
        if cached is not None:
            self.wpatch_fft_cache.move_to_end(key)
            return cached[0].copy(), cached[1].copy()

        w_patch = self._compute_source_profile(sigma_star_sq, s_in, s_out, b_val, k_val)
        source_pad = np.zeros(self.l_pad, dtype=np.complex128)
        source_pad[:self.n] = w_patch.astype(np.complex128)
        source_fft = np.fft.fft(source_pad)

        self.wpatch_fft_cache[key] = (w_patch.copy(), source_fft.copy())
        self.wpatch_fft_cache.move_to_end(key)
        while len(self.wpatch_fft_cache) > 512:
            self.wpatch_fft_cache.popitem(last=False)
        return w_patch, source_fft

    def _tail_convolution(self, source_fft: np.ndarray, k_pos: np.ndarray) -> np.ndarray:
        k_neg = k_pos[1:][::-1]
        kernel = np.concatenate([
            k_pos.astype(np.float64),
            np.zeros(self.zeros_mid_len, dtype=np.float64),
            k_neg.astype(np.float64),
        ])
        kernel_fft = np.fft.fft(kernel)
        conv = np.fft.ifft(source_fft * kernel_fft)
        return np.real(conv[:self.n]).astype(np.float64)

    def _solver_key(self, prefix: str, *values: float) -> Tuple:
        return (prefix,) + tuple(round(float(v), CACHE_KEY_DIGITS) for v in values)

    def _get_p_solver(self, sigma_star_sq: float, m_tail_eff: float) -> SparseTridiagonalSolver:
        D = max(float(sigma_star_sq) / 2.0, 1e-10)
        m_tail_eff = max(float(m_tail_eff), 0.0)
        diag = (1.0 / PSEUDO_DT) + 2.0 * D / (self.dx ** 2) + m_tail_eff
        off = -D / (self.dx ** 2)
        key = self._solver_key("p_solver", diag, off)
        solver = self.p_solver_cache.get(key)
        if solver is None:
            solver = SparseTridiagonalSolver(self.n, diag, off)
            self.p_solver_cache[key] = solver
            self.p_solver_cache.move_to_end(key)
            while len(self.p_solver_cache) > 512:
                self.p_solver_cache.popitem(last=False)
        else:
            self.p_solver_cache.move_to_end(key)
        return solver

    def _get_q_solver(self, ell_tail_sq: float) -> SparseTridiagonalSolver:
        ell_tail_sq = max(float(ell_tail_sq), 0.0)
        diag = 1.0 + 2.0 * ell_tail_sq / (self.dx ** 2)
        off = -ell_tail_sq / (self.dx ** 2)
        key = self._solver_key("q_solver", diag, off)
        solver = self.q_solver_cache.get(key)
        if solver is None:
            solver = SparseTridiagonalSolver(self.n, diag, off)
            self.q_solver_cache[key] = solver
            self.q_solver_cache.move_to_end(key)
            while len(self.q_solver_cache) > 512:
                self.q_solver_cache.popitem(last=False)
        else:
            self.q_solver_cache.move_to_end(key)
        return solver

    def _hard_patch_start(self, b_val: float) -> np.ndarray:
        p0 = (np.abs(self.xs) <= float(b_val)).astype(np.float64)
        p0[0] = 0.0
        p0[-1] = 0.0
        return p0

    def _solve_p_local(
        self,
        sigma_star_sq: float,
        m_tail_eff: float,
        source_full: np.ndarray,
        s_vec: np.ndarray,
        b_val: float,
        p_start: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        m_tail_eff = max(float(m_tail_eff), 0.0)
        solver = self._get_p_solver(sigma_star_sq, m_tail_eff)

        if p_start is not None and len(p_start) == self.n:
            p_curr = np.asarray(p_start, dtype=np.float64).copy()
        else:
            p_curr = self._hard_patch_start(b_val)
        p_curr[0] = 0.0
        p_curr[-1] = 0.0

        source_full = np.asarray(source_full, dtype=np.float64)
        for _ in range(int(self.max_p_iter)):
            reac = dominant_reaction_np(p_curr, s_vec)
            rhs = (1.0 / PSEUDO_DT) * p_curr + reac + source_full
            rhs[0] = 0.0
            rhs[-1] = 0.0
            p_next = np.clip(solver.solve(rhs), 0.0, 1.0)
            if np.max(np.abs(p_next - p_curr)) < self.p_tol:
                return p_next.astype(np.float64)
            p_curr = p_next
        return p_curr.astype(np.float64)

    def _solve_q(self, p_full: np.ndarray, w_patch: np.ndarray, ell_tail_sq: float) -> np.ndarray:
        solver = self._get_q_solver(ell_tail_sq)
        rhs = np.asarray(p_full - w_patch, dtype=np.float64)
        rhs[0] = 0.0
        rhs[-1] = 0.0
        return solver.solve(rhs).astype(np.float64)

    def _solve_sss_approx(
        self,
        sigma_star_sq: float,
        m_tail: float,
        ell_tail_sq: float,
        J_patch: np.ndarray,
        s_vec: np.ndarray,
        w_patch: np.ndarray,
        b_val: float,
    ) -> np.ndarray:
        m_tail = max(float(m_tail), 0.0)
        J_patch = np.asarray(J_patch, dtype=np.float64)
        s_vec = np.asarray(s_vec, dtype=np.float64)
        w_patch = np.asarray(w_patch, dtype=np.float64)

        if SELECTION_TYPE in {"step", "asym_step"} and FAST_STEP_BYPASS_Q:
            return self._solve_p_local(
                sigma_star_sq=sigma_star_sq,
                m_tail_eff=m_tail,
                source_full=J_patch,
                s_vec=s_vec,
                b_val=b_val,
                p_start=self._hard_patch_start(b_val),
            )

        solver_B = self._get_p_solver(sigma_star_sq, m_tail)
        p_curr = self._hard_patch_start(b_val)

        for _ in range(int(self.max_qx_iter)):
            q_curr = self._solve_q(p_curr, w_patch, ell_tail_sq)
            reac = dominant_reaction_np(p_curr, s_vec)
            rhs_p = (1.0 / PSEUDO_DT) * p_curr + reac + J_patch + m_tail * q_curr
            rhs_p[0] = 0.0
            rhs_p[-1] = 0.0
            p_next = np.clip(solver_B.solve(rhs_p), 0.0, 1.0)
            if np.max(np.abs(p_next - p_curr)) < self.qx_tol:
                return p_next.astype(np.float64)
            p_curr = p_next

        return p_curr.astype(np.float64)

    @staticmethod
    def valid_heavy(theta: Sequence[float]) -> bool:
        sigma_star_sq, m_tail, gamma, xi, sigma_tilde, b_val, s_in, s_out, k_val = [float(v) for v in theta]
        box_ok = (
            np.isfinite(theta).all()
            and sigma_star_sq > 0.0
            and 0.0 < m_tail < TAIL_MASS_MAX
            and gamma > 0.0
            and XI_MIN <= xi <= XI_MAX
            and sigma_tilde > 0.0
            and b_val > 0.0
            and 0.0 < s_in < S_MAX
            and 0.0 < s_out < S_MAX
            and K_MIN <= k_val <= K_MAX
        )
        if not box_ok:
            return False
        # Also require the coupled validity constraints to hold.
        return heavy_constraints_feasible(theta)

    @staticmethod
    def valid_null(theta: Sequence[float]) -> bool:
        sigma_star_sq, b_val, s_in, s_out, k_val = [float(v) for v in theta]
        return (
            np.isfinite(theta).all()
            and sigma_star_sq > 0.0
            and b_val > 0.0
            and 0.0 < s_in < S_MAX
            and 0.0 < s_out < S_MAX
            and K_MIN <= k_val <= K_MAX
        )

    def predict_heavy(self, theta: Sequence[float]) -> Tuple[np.ndarray, float, float, float]:
        theta = np.asarray(theta, dtype=np.float64)
        if theta[1] == 0.0:
            return self.predict_null(theta[[0, 5, 6, 7, 8]]), 0.0, 0.0, 0.0
        key = ("heavy",) + tuple(round(float(v), CACHE_KEY_DIGITS) for v in theta)
        cached = self._cache_get(self.pred_cache, key)
        if cached is not None:
            return cached, np.nan, np.nan, np.nan

        if not self.valid_heavy(theta):
            return np.full(self.interp_idx.shape, np.nan, dtype=np.float64), np.nan, np.nan, np.nan

        sigma_star_sq, m_tail, gamma, xi, sigma_tilde, b_val, s_in, s_out, k_val = [float(v) for v in theta]
        w_patch, w_patch_fft = self._source_and_fft(sigma_star_sq, s_in, s_out, b_val, k_val)
        s_vec = selection_profile_patch_np(self.xs, s_in, s_out, b_val, SELECTION_TYPE, k_val)
        kernel_info = make_gpd_positive_kernel(m_tail, gamma, xi, sigma_tilde, self.dx, self.n)
        if kernel_info.grid_mass <= 1e-14:
            return np.full(self.interp_idx.shape, np.nan, dtype=np.float64), np.nan, np.nan, np.nan

        J_patch = self._tail_convolution(w_patch_fft, kernel_info.k_pos)
        p_full = self._solve_sss_approx(
            sigma_star_sq=sigma_star_sq,
            m_tail=kernel_info.grid_mass,
            ell_tail_sq=kernel_info.ell_tail_sq,
            J_patch=J_patch,
            s_vec=s_vec,
            w_patch=w_patch,
            b_val=b_val,
        )

        p_obs_pred = np.clip(self._interp_to_obs(p_full), 1e-12, 1.0 - 1e-12)
        self._cache_put(self.pred_cache, key, p_obs_pred)
        return p_obs_pred, kernel_info.grid_mass, kernel_info.ell_tail_sq, kernel_info.raw_grid_mass

    def predict_null(self, theta: Sequence[float]) -> np.ndarray:
        theta = np.asarray(theta, dtype=np.float64)
        key = ("null",) + tuple(round(float(v), CACHE_KEY_DIGITS) for v in theta)
        cached = self._cache_get(self.null_cache, key)
        if cached is not None:
            return cached

        if not self.valid_null(theta):
            return np.full(self.interp_idx.shape, np.nan, dtype=np.float64)

        sigma_star_sq, b_val, s_in, s_out, k_val = [float(v) for v in theta]
        s_vec = selection_profile_patch_np(self.xs, s_in, s_out, b_val, SELECTION_TYPE, k_val)
        zeros = np.zeros(self.n, dtype=np.float64)
        p_full = self._solve_p_local(
            sigma_star_sq=sigma_star_sq,
            m_tail_eff=0.0,
            source_full=zeros,
            s_vec=s_vec,
            b_val=b_val,
            p_start=None,
        )
        p_obs_pred = np.clip(self._interp_to_obs(p_full), 1e-12, 1.0 - 1e-12)
        self._cache_put(self.null_cache, key, p_obs_pred)
        return p_obs_pred

    def full_heavy_cline(self, theta: Sequence[float]) -> Tuple[np.ndarray, float, float, float]:
        if theta[1] == 0.0:
            return self.full_null_cline(np.asarray(theta)[[0, 5, 6, 7, 8]]), 0.0, 0.0, 0.0
        sigma_star_sq, m_tail, gamma, xi, sigma_tilde, b_val, s_in, s_out, k_val = [float(v) for v in theta]
        w_patch, w_patch_fft = self._source_and_fft(sigma_star_sq, s_in, s_out, b_val, k_val)
        s_vec = selection_profile_patch_np(self.xs, s_in, s_out, b_val, SELECTION_TYPE, k_val)
        kernel_info = make_gpd_positive_kernel(m_tail, gamma, xi, sigma_tilde, self.dx, self.n)
        J_patch = self._tail_convolution(w_patch_fft, kernel_info.k_pos)
        p_full = self._solve_sss_approx(
            sigma_star_sq=sigma_star_sq,
            m_tail=kernel_info.grid_mass,
            ell_tail_sq=kernel_info.ell_tail_sq,
            J_patch=J_patch,
            s_vec=s_vec,
            w_patch=w_patch,
            b_val=b_val,
        )
        return np.clip(p_full, 0.0, 1.0), kernel_info.grid_mass, kernel_info.ell_tail_sq, kernel_info.raw_grid_mass

    def full_null_cline(self, theta: Sequence[float]) -> np.ndarray:
        sigma_star_sq, b_val, s_in, s_out, k_val = [float(v) for v in theta]
        s_vec = selection_profile_patch_np(self.xs, s_in, s_out, b_val, SELECTION_TYPE, k_val)
        zeros = np.zeros(self.n, dtype=np.float64)
        return self._solve_p_local(sigma_star_sq, 0.0, zeros, s_vec, b_val, None)

# ==============================================================================
# 5. PARAMETER BOUNDS, GRID INIT, AND OBJECTIVES
# ==============================================================================
def active_heavy_names() -> List[str]:
    names = ["sigma_star_sq", "m_tail", "gamma", "xi", "sigma_tilde", "b"]
    if INFER_SELECTION:
        names.append("s_in")
        if not SYMMETRIC_SELECTION:
            names.append("s_out")
    if INFER_K:
        names.append("k")
    return names

def active_null_names() -> List[str]:
    names = ["sigma_star_sq", "b"]
    if INFER_SELECTION:
        names.append("s_in")
        if not SYMMETRIC_SELECTION:
            names.append("s_out")
    if INFER_K:
        names.append("k")
    return names


def bounds_dict(workspace: MothCoupledQxWorkspace) -> Dict[str, Tuple[float, float]]:
    """Return the direct user-defined parameter box bounds (single-parameter)."""
    required = {"sigma_star_sq", "m_tail", "gamma", "xi", "sigma_tilde", "b", "s_in", "s_out", "k"}
    missing = required.difference(GRID_PARAMETER_BOUNDS)
    if missing:
        raise ValueError(f"GRID_PARAMETER_BOUNDS is missing required keys: {sorted(missing)}")

    out: Dict[str, Tuple[float, float]] = {}
    for name in required:
        lo, hi = GRID_PARAMETER_BOUNDS[name]
        lo = float(lo)
        hi = float(hi)
        if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
            raise ValueError(f"Invalid GRID_PARAMETER_BOUNDS[{name!r}] = {(lo, hi)}; need finite low < high.")
        out[name] = (lo, hi)
    return out

def full_heavy_from_active(active: Sequence[float], names: Sequence[str]) -> np.ndarray:
    vals = {
        "s_in": S_IN_GUESS,
        "s_out": S_IN_GUESS if SYMMETRIC_SELECTION else S_OUT_GUESS,
        "k": K_FIXED,
    }
    for name, value in zip(names, active):
        vals[name] = float(value)
    if SYMMETRIC_SELECTION:
        vals["s_out"] = vals["s_in"]

    required = (
        "sigma_star_sq", "m_tail", "gamma", "xi", "sigma_tilde",
        "b", "s_in", "s_out", "k",
    )
    missing = [name for name in required if name not in vals]
    if missing:
        raise ValueError(
            "Missing active parameters: "
            + ", ".join(missing)
            + ". Grid initialization must provide every dispersal parameter and b."
        )

    return np.array([
        vals["sigma_star_sq"], vals["m_tail"], vals["gamma"], vals["xi"],
        vals["sigma_tilde"], vals["b"], vals["s_in"], vals["s_out"], vals["k"],
    ], dtype=np.float64)

def active_from_full_heavy(full: Sequence[float], names: Sequence[str]) -> np.ndarray:
    full = np.asarray(full, dtype=np.float64)
    vals = {
        "sigma_star_sq": full[0], "m_tail": full[1], "gamma": full[2], "xi": full[3],
        "sigma_tilde": full[4], "b": full[5], "s_in": full[6], "s_out": full[7], "k": full[8],
    }
    return np.array([vals[n] for n in names], dtype=np.float64)

def full_null_from_active(active: Sequence[float], names: Sequence[str], fallback_heavy: Sequence[float]) -> np.ndarray:
    h = np.asarray(fallback_heavy, dtype=np.float64)
    vals = {"sigma_star_sq": h[0], "b": h[5], "s_in": h[6], "s_out": h[7], "k": h[8]}
    for name, value in zip(names, active):
        vals[name] = float(value)
    if SYMMETRIC_SELECTION:
        vals["s_out"] = vals["s_in"]
    return np.array([vals["sigma_star_sq"], vals["b"], vals["s_in"], vals["s_out"], vals["k"]], dtype=np.float64)

def active_from_full_null(full: Sequence[float], names: Sequence[str]) -> np.ndarray:
    full = np.asarray(full, dtype=np.float64)
    vals = {"sigma_star_sq": full[0], "b": full[1], "s_in": full[2], "s_out": full[3], "k": full[4]}
    return np.array([vals[n] for n in names], dtype=np.float64)


def get_active_bounds(names: Sequence[str], bdict: Dict[str, Tuple[float, float]]) -> List[Tuple[float, float]]:
    return [bdict[n] for n in names]

# xi is sampled on a LINEAR scale (it can span negative-to-positive).
GRID_LOG_SCALE_NAMES = {"sigma_star_sq", "gamma", "sigma_tilde", "b", "s_in", "s_out", "k"}
GRID_LINEAR_SCALE_NAMES = {"m_tail", "xi"}

def print_bounds_table(title: str, bounds: Dict[str, Tuple[float, float]], names: Sequence[str]) -> None:
    rows = [{"Parameter": n, "Low": bounds[n][0], "High": bounds[n][1]} for n in names]
    print(title)
    print(pd.DataFrame(rows).to_string(index=False))

def _scale_unit_to_bounds(u: np.ndarray, names: Sequence[str], bdict: Dict[str, Tuple[float, float]]) -> np.ndarray:
    out = np.zeros((u.shape[0], len(names)), dtype=np.float64)
    for j, name in enumerate(names):
        lo, hi = bdict[name]
        if hi <= lo:
            out[:, j] = lo
        elif name in GRID_LOG_SCALE_NAMES:
            out[:, j] = np.exp(np.log(lo) + u[:, j] * (np.log(hi) - np.log(lo)))
        else:
            out[:, j] = lo + u[:, j] * (hi - lo)
    return out

_TRIDIAG_RAW_KERNEL_MOTH = None

def _get_tridiag_kernel(cp):
    global _TRIDIAG_RAW_KERNEL_MOTH
    if _TRIDIAG_RAW_KERNEL_MOTH is not None:
        return _TRIDIAG_RAW_KERNEL_MOTH

    code = r"""
    extern "C" __global__
    void tridiag_solve_const_kernel(
        const double* lower,
        const double* diag,
        const double* upper,
        const double* rhs,
        double* cprime,
        double* dprime,
        double* out,
        const int B,
        const int N
    ) {
        int row = blockDim.x * blockIdx.x + threadIdx.x;
        if (row >= B) return;

        long long base = ((long long)row) * ((long long)N);

        cprime[base] = 0.0;
        dprime[base] = rhs[base];

        double lo = lower[row];
        double di = diag[row];
        double up = upper[row];

        for (int i = 1; i < N - 1; ++i) {
            double denom = di - lo * cprime[base + i - 1];
            double abs_denom = (denom >= 0.0) ? denom : -denom;
            if (abs_denom < 1.0e-300) {
                denom = (denom >= 0.0) ? 1.0e-300 : -1.0e-300;
            }
            cprime[base + i] = up / denom;
            dprime[base + i] = (rhs[base + i] - lo * dprime[base + i - 1]) / denom;
        }

        cprime[base + N - 1] = 0.0;
        dprime[base + N - 1] = rhs[base + N - 1];

        out[base + N - 1] = dprime[base + N - 1];
        for (int i = N - 2; i >= 0; --i) {
            out[base + i] = dprime[base + i] - cprime[base + i] * out[base + i + 1];
        }
    }
    """
    _TRIDIAG_RAW_KERNEL_MOTH = cp.RawKernel(code, "tridiag_solve_const_kernel")
    return _TRIDIAG_RAW_KERNEL_MOTH

def _cupy_tridiag_solve_batch(lower, diag, upper, rhs, cp, cprime_buf, dprime_buf, out_buf):
    B, n = rhs.shape
    kernel = _get_tridiag_kernel(cp)
    threads = 128
    blocks = int((B + threads - 1) // threads)
    kernel((blocks,), (threads,), (lower, diag, upper, rhs, cprime_buf, dprime_buf, out_buf, cp.int32(B), cp.int32(n)))
    return out_buf, cprime_buf, dprime_buf


def candidate_predictions_gpu(workspace, candidates, model):
    """Solve each candidate once on the GPU, then score all replicates together."""
    xs = cp.asarray(workspace.xs)
    abs_x = cp.abs(xs)
    idx = cp.asarray(workspace.interp_idx)
    frac = cp.asarray(workspace.interp_frac)
    n_grid, l_pad = workspace.n, workspace.l_pad
    dx2 = workspace.dx ** 2

    def at_samples(p):
        return cp.clip(p[:, idx] * (1.0 - frac) + p[:, idx + 1] * frac,
                       1e-12, 1.0 - 1e-12)

    for start in range(0, len(candidates), int(GPU_BATCH_SIZE)):
        theta = cp.asarray(candidates[start:start + int(GPU_BATCH_SIZE)], dtype=cp.float64)
        batch = len(theta)
        sigma = theta[:, 0]
        b, sin, sout, steepness = (theta[:, j] for j in ((5, 6, 7, 8) if model == "heavy" else (1, 2, 3, 4)))
        if SELECTION_TYPE == "bishop_linear":
            z = steepness[:, None] * (abs_x[None, :] - b[:, None]) - cp.log(sout / sin)[:, None]
            fraction = 1.0 / (1.0 + cp.exp(cp.clip(-z, -700, 700)))
            selection = sin[:, None] - (sin + sout)[:, None] * fraction
        elif SELECTION_TYPE == "linear":
            selection = cp.maximum(sin[:, None] * (1.0 - abs_x[None, :] / b[:, None]), -sout[:, None])
        else:
            selection = cp.where(abs_x[None, :] <= b[:, None], sin[:, None], -sout[:, None])

        diffusion = cp.maximum(sigma / 2.0, 1e-10)
        diag_local = 1.0 / PSEUDO_DT + 2.0 * diffusion / dx2
        off_local = -diffusion / dx2
        cprime = cp.empty((batch, n_grid), dtype=cp.float64)
        dprime = cp.empty_like(cprime)
        solve_buf = cp.empty_like(cprime)
        q_buf = cp.empty_like(cprime)
        patch = cp.where(abs_x[None, :] <= b[:, None], 1.0, 0.0)
        patch[:, 0] = 0.0
        patch[:, -1] = 0.0

        def reaction(p):
            clipped = cp.clip(p, 1e-12, 1.0 - 1e-12)
            return selection * clipped * (1.0 - clipped) ** 2

        def local_solve(initial, diag, source, maxiter, tolerance):
            current = initial.copy()
            active = cp.ones(batch, dtype=cp.bool_)
            for _ in range(maxiter):
                rhs = current / PSEUDO_DT + reaction(current) + source
                rhs[:, 0] = 0.0
                rhs[:, -1] = 0.0
                updated, _, _ = _cupy_tridiag_solve_batch(
                    off_local, diag, off_local, rhs, cp, cprime, dprime, solve_buf)
                updated = cp.clip(updated, 0.0, 1.0)
                change = cp.max(cp.abs(updated - current), axis=1)
                current = cp.where(active[:, None], updated, current)
                active &= change >= tolerance
                if not bool(cp.any(active)):
                    break
            return current

        # Freeze converged rows individually, matching the CPU stopping rule.
        if model == "null" or SELECTION_TYPE not in {"step", "asym_step"}:
            donor = local_solve(patch, diag_local, 0.0, workspace.max_p_iter, workspace.p_tol)
        else:
            donor = patch.copy()
        if model == "null":
            yield start, at_samples(donor)
            continue

        mass, gamma, xi, scale = (theta[:, j] for j in (1, 2, 3, 4))
        dist = cp.arange(n_grid, dtype=cp.float64) * workspace.dx
        excess = cp.maximum(dist[None, :] - gamma[:, None], 0.0)
        base = 1.0 + xi[:, None] * excess / scale[:, None]
        safe_xi = cp.where(cp.abs(xi) <= XI_ZERO_EPS, 1.0, xi)
        density = cp.where(
            cp.abs(xi[:, None]) <= XI_ZERO_EPS,
            cp.exp(-excess / scale[:, None]),
            cp.power(cp.maximum(base, 1e-300), -1.0 / safe_xi[:, None] - 1.0))
        positive = cp.where((dist[None, :] > gamma[:, None]) & (base > 0),
                            mass[:, None] / (2.0 * scale[:, None]) * density * workspace.dx, 0.0)
        raw_mass = 2.0 * cp.sum(positive, axis=1)
        positive *= cp.where(raw_mass > 1e-14, mass / cp.maximum(raw_mass, 1e-300), 0.0)[:, None]
        grid_mass = 2.0 * cp.sum(positive, axis=1)
        ell_sq = cp.sum(dist[None, :] ** 2 * positive, axis=1) / cp.maximum(grid_mass, 1e-300)

        kernel_pad = cp.zeros((batch, l_pad), dtype=cp.float64)
        kernel_pad[:, :n_grid] = positive
        kernel_pad[:, -(n_grid - 1):] = positive[:, 1:][:, ::-1]
        source_pad = cp.zeros_like(kernel_pad)
        source_pad[:, :n_grid] = donor
        influx = cp.fft.ifft(cp.fft.fft(kernel_pad, axis=1)
                            * cp.fft.fft(source_pad, axis=1), axis=1).real[:, :n_grid]
        diag_main = diag_local + grid_mass
        if FAST_STEP_BYPASS_Q and SELECTION_TYPE in {"step", "asym_step"}:
            current = local_solve(patch, diag_main, influx, workspace.max_p_iter, workspace.p_tol)
        else:
            diag_q = 1.0 + 2.0 * ell_sq / dx2
            off_q = -ell_sq / dx2
            current = patch.copy()
            active = cp.ones(batch, dtype=cp.bool_)
            for _ in range(workspace.max_qx_iter):
                rhs_q = current - donor
                rhs_q[:, 0] = 0.0
                rhs_q[:, -1] = 0.0
                q, _, _ = _cupy_tridiag_solve_batch(
                    off_q, diag_q, off_q, rhs_q, cp, cprime, dprime, q_buf)
                rhs = current / PSEUDO_DT + reaction(current) + influx + grid_mass[:, None] * q
                rhs[:, 0] = 0.0
                rhs[:, -1] = 0.0
                updated, _, _ = _cupy_tridiag_solve_batch(
                    off_local, diag_main, off_local, rhs, cp, cprime, dprime, solve_buf)
                updated = cp.clip(updated, 0.0, 1.0)
                change = cp.max(cp.abs(updated - current), axis=1)
                current = cp.where(active[:, None], updated, current)
                active &= change >= workspace.qx_tol
                if not bool(cp.any(active)):
                    break
        predicted = at_samples(current)
        predicted = cp.where((grid_mass > 1e-14)[:, None], predicted, cp.nan)
        yield start, predicted


# Independent grids, shared across sampling replicates

def generate_model_candidates(workspace, model, n_points, seed):
    names = active_heavy_names() if model == "heavy" else active_null_names()
    bounds = bounds_dict(workspace)
    n_points = max(1, int(n_points))
    if QMC_AVAILABLE and n_points >= 8:
        u = qmc.Sobol(d=len(names), scramble=True, seed=seed).random_base2(
            int(math.ceil(math.log2(n_points))))[:n_points]
    else:
        u = np.random.default_rng(seed).random((n_points, len(names)))
    active = _scale_unit_to_bounds(u, names, bounds)
    if model == "heavy":
        candidates = np.vstack([full_heavy_from_active(row, names) for row in active])
        candidates = candidates[[workspace.valid_heavy(row) for row in candidates]]
    else:
        fallback = np.array([1.0, 0.0, 1.0, 0.0, 1.0, B_PARAM_GUESS,
                             S_IN_GUESS, S_OUT_GUESS, K_FIXED])
        candidates = np.vstack([full_null_from_active(row, names, fallback) for row in active])
        candidates = candidates[[workspace.valid_null(row) for row in candidates]]
    if not len(candidates):
        raise ValueError(f"No feasible {model} grid candidates; check GRID_PARAMETER_BOUNDS.")
    _, indices = np.unique(np.round(candidates, 9), axis=0, return_index=True)
    return candidates[np.sort(indices)]


def _make_mp_context():
    # Matches the reference: fork on Unix, platform default otherwise.
    if os.name != "nt" and "fork" in mp.get_all_start_methods():
        return mp.get_context("fork")
    return mp.get_context()


def _worker_init(settings, x):
    global _WORKER_X, _WORKER_THREAD_LIMIT
    globals().update(settings)
    _WORKER_X = np.asarray(x, dtype=float)
    _WORKER_THREAD_LIMIT = threadpool_limits(limits=1)


def _pool_size(n_tasks):
    count = min(max(1, int(N_WORKERS)), max(1, int(n_tasks)))
    return min(count, 61) if os.name == "nt" else count


def _chunks(n_items, size):
    size = max(1, int(size))
    return [(start, min(start + size, n_items)) for start in range(0, n_items, size)]


def _predict_block(x, candidates, model):
    workspace = MothCoupledQxWorkspace(x, SOLVE_DX, DOMAIN_BOUND, B_PARAM_GUESS, verbose=False)
    if model == "heavy":
        return np.vstack([workspace.predict_heavy(theta)[0] for theta in candidates])
    return np.vstack([workspace.predict_null(theta) for theta in candidates])


def _precompute_grid_chunk_worker(start, candidates, model):
    return start, _predict_block(_WORKER_X, candidates, model)


def precompute_grid_predictions(workspace, candidates, model, x):
    """Solve each candidate once at the shared sampling locations."""
    predictions = np.empty((len(candidates), len(x)), dtype=float)
    last_update = time.monotonic()
    completed = 0

    def store_block(start, block):
        nonlocal completed, last_update
        predictions[start:start + len(block)] = block
        completed += len(block)
        if time.monotonic() - last_update >= 30 or completed == len(candidates):
            print(f"{model.capitalize()} clines: {completed}/{len(candidates)}", flush=True)
            last_update = time.monotonic()

    if GPU_AVAILABLE and USE_GPU_FOR_GRID_PRECOMPUTE:
        for start, block in candidate_predictions_gpu(workspace, candidates, model):
            store_block(start, cp.asnumpy(block))
    else:
        blocks = _chunks(len(candidates), CPU_GRID_CHUNK_SIZE)
        if _pool_size(len(blocks)) == 1:
            with threadpool_limits(limits=1):
                for start, end in blocks:
                    store_block(start, _predict_block(x, candidates[start:end], model))
        else:
            with ProcessPoolExecutor(
                max_workers=_pool_size(len(blocks)), mp_context=_make_mp_context(),
                initializer=_worker_init, initargs=(worker_settings(), x),
            ) as pool:
                futures = [pool.submit(_precompute_grid_chunk_worker,
                                       start, candidates[start:end], model)
                           for start, end in blocks]
                for future in as_completed(futures):
                    store_block(*future.result())
    return predictions


def _block_top_starts(scores, start, top_count):
    # Stable ordering breaks likelihood ties by original grid index.
    local = np.argsort(-scores, axis=0, kind="stable")[:top_count]
    return local + start, np.take_along_axis(scores, local, axis=0)


def score_grid_predictions(predictions, data, model):
    """Evaluate all replicate likelihoods in each block, retaining their top K."""
    top_count = min(max(1, int(TOP_GRID_STARTS)), len(predictions))
    best_indices = np.full((top_count, len(data.counts)), len(predictions), dtype=np.int64)
    best_scores = np.full(best_indices.shape, -np.inf)
    last_update = time.monotonic()
    completed = 0

    def merge_block(indices, scores, size):
        nonlocal best_indices, best_scores, completed, last_update
        ids = np.vstack((best_indices, indices))
        ll = np.vstack((best_scores, scores))
        order = np.lexsort((ids, -ll), axis=0)[:top_count]
        best_indices = np.take_along_axis(ids, order, axis=0)
        best_scores = np.take_along_axis(ll, order, axis=0)
        completed += size
        if time.monotonic() - last_update >= 30 or completed == len(predictions):
            print(f"{model.capitalize()} likelihoods: {completed}/{len(predictions)} "
                  f"candidates across {len(data.counts)} replicates", flush=True)
            last_update = time.monotonic()

    if GPU_AVAILABLE and USE_GPU_FOR_GRID_LIKELIHOOD:
        counts = cp.asarray(data.counts, dtype=cp.float64)
        n = cp.asarray(data.n, dtype=cp.float64)
        constants = cp.asarray(data.logcomb, dtype=cp.float64)
        for start, end in _chunks(len(predictions), GPU_LIKELIHOOD_BATCH_SIZE):
            scores = cp.asnumpy(likelihood_matrix(
                cp.asarray(predictions[start:end]), counts, n, constants, xp=cp))
            indices, selected = _block_top_starts(scores, start, top_count)
            merge_block(indices, selected, end - start)
    else:
        counts = np.asarray(data.counts, dtype=float)
        n = np.asarray(data.n, dtype=float)
        constants = np.asarray(data.logcomb, dtype=float)

        def evaluate_block(start, end):
            scores = likelihood_matrix(predictions[start:end], counts, n, constants)
            indices, selected = _block_top_starts(scores, start, top_count)
            return indices, selected, end - start

        blocks = _chunks(len(predictions), CPU_LIKELIHOOD_BATCH_SIZE)
        # NumPy releases the GIL during matrix products; threads share the
        # prediction matrix, with one BLAS thread per likelihood worker.
        with threadpool_limits(limits=1):
            if _pool_size(len(blocks)) == 1:
                for start, end in blocks:
                    merge_block(*evaluate_block(start, end))
            else:
                with ThreadPoolExecutor(max_workers=_pool_size(len(blocks))) as pool:
                    futures = [pool.submit(evaluate_block, start, end) for start, end in blocks]
                    for future in as_completed(futures):
                        merge_block(*future.result())
    return best_indices, best_scores


def evaluate_grid(workspace, candidates, model, data):
    predictions = precompute_grid_predictions(workspace, candidates, model, data.x)
    indices, scores = score_grid_predictions(predictions, data, model)
    starts = []
    for rep in range(len(data.counts)):
        selected = [(candidates[i].copy(), float(ll))
                    for i, ll in zip(indices[:, rep], scores[:, rep]) if np.isfinite(ll)]
        if not selected:
            raise RuntimeError(f"No valid {model} grid predictions for replicate {rep + 1}.")
        starts.append(selected)
    return starts


# Parallel refinement: one job per replicate, fitting every selected model start.

def worker_settings():
    names = """INFER_SELECTION SYMMETRIC_SELECTION INFER_K S_IN_GUESS S_OUT_GUESS
        B_PARAM_GUESS K_FIXED TAIL_MASS_MAX XI_MIN XI_MAX XI_ZERO_EPS S_MAX K_MIN K_MAX
        ENFORCE_SIGMA_STAR_TRUNCATION ENFORCE_RESOLUTION_FLOOR CONSTRAINT_REL_TOL
        CONSTRAINT_PENALTY_SCALE SOLVE_DX DOMAIN_BOUND SELECTION_TYPE FAST_STEP_BYPASS_Q
        MAX_P_ITER P_TOL MAX_QX_ITER QX_TOL QX_DAMPING PSEUDO_DT GRID_PARAMETER_BOUNDS
        POLISH_MAXITER POLISH_FTOL POLISH_GTOL PREDICTION_CACHE_SIZE CACHE_KEY_DIGITS""".split()
    return {name: globals()[name] for name in names}


def polish_start(rep, model, rank, start, grid_ll, x, counts, n, logcomb, settings):
    # Keep edited notebook/script settings in each process. Counts are explicit
    # arguments, so workers never share or overwrite a replicate's observations.
    globals().update(settings)
    workspace = MothCoupledQxWorkspace(x, SOLVE_DX, DOMAIN_BOUND, B_PARAM_GUESS, verbose=False)
    heavy = model == "heavy"
    names = active_heavy_names() if heavy else active_null_names()
    bounds = get_active_bounds(names, bounds_dict(workspace))
    if heavy:
        x0 = active_from_full_heavy(start, names)
        def expand(active):
            return full_heavy_from_active(active, names)
    else:
        x0 = active_from_full_null(start, names)
        fallback = np.array([start[0], 0.0, 1.0, 0.0, 1.0, *start[1:]])
        def expand(active):
            return full_null_from_active(active, names, fallback)
    x0 = np.clip(x0, [lo for lo, _ in bounds], [hi for _, hi in bounds])

    def score(full):
        prediction = workspace.predict_heavy(full)[0] if heavy else workspace.predict_null(full)
        return log_likelihood(prediction, counts, n, logcomb)

    def objective(active):
        full = expand(active)
        if heavy:
            violation, _ = heavy_constraint_violation(full)
            if violation > 0:
                return CONSTRAINT_PENALTY_SCALE * (1.0 + violation)
        ll = score(full)
        return -ll if np.isfinite(ll) else 1e100

    initial = expand(x0)
    start_ll = score(initial)
    result = optimize.minimize(
        objective, x0=x0, method="L-BFGS-B", jac="3-point", bounds=bounds,
        options={"maxiter": int(POLISH_MAXITER if heavy else max(40, POLISH_MAXITER // 2)),
                 "ftol": float(POLISH_FTOL), "gtol": float(POLISH_GTOL)})
    candidate = expand(result.x)
    valid = workspace.valid_heavy(candidate) if heavy else workspace.valid_null(candidate)
    polished_ll = score(candidate) if valid else -np.inf
    improved = polished_ll > start_ll
    best = candidate if improved else initial
    best_ll = polished_ll if improved else start_ll
    if not np.isfinite(best_ll):
        raise RuntimeError(f"No finite {model} fit for replicate {rep + 1}, start {rank + 1}.")
    return {"replicate": rep + 1, "model": model, "grid_rank": rank + 1,
            "full": best, "logLik": float(best_ll), "grid_logLik": float(grid_ll),
            "start_logLik_cpu": float(start_ll), "polished_logLik": float(polished_ll),
            "optimizer_success": bool(result.success), "optimizer_message": str(result.message),
            "nfev": int(result.nfev), "nit": int(result.nit),
            "solution_source": "polished" if improved else "grid_start"}


def _polish_replicate(rep, heavy_starts, null_starts, x, counts, n, logcomb, settings):
    # Both grids are independent. Every selected start is polished for this
    # replicate, using the same optimizer and numerical workspace as before.
    results = []
    for model, starts in (("heavy", heavy_starts), ("null", null_starts)):
        for rank, (theta, ll) in enumerate(starts):
            results.append(polish_start(rep, model, rank, theta, ll, x,
                                        counts, n, logcomb, settings))
    return results


def _polish_worker(rep, heavy_starts, null_starts, counts, n, logcomb):
    return _polish_replicate(rep, heavy_starts, null_starts, _WORKER_X,
                             counts, n, logcomb, worker_settings())


def polish_replicates_parallel(heavy_starts, null_starts, data):
    n_reps = len(data.counts)
    settings = worker_settings()
    total_starts = sum(map(len, heavy_starts)) + sum(map(len, null_starts))
    print(f"Refining {n_reps} replicates ({total_starts} starts) "
          f"with {_pool_size(n_reps)} CPU workers.", flush=True)
    results = []
    if _pool_size(n_reps) == 1:
        with threadpool_limits(limits=1):
            for rep in range(n_reps):
                results.extend(_polish_replicate(
                    rep, heavy_starts[rep], null_starts[rep], data.x,
                    data.counts[rep], data.n, float(data.logcomb[rep]), settings))
                print(f"Optimized {rep + 1}/{n_reps} replicates", flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=_pool_size(n_reps), mp_context=_make_mp_context(),
            initializer=_worker_init, initargs=(settings, data.x),
        ) as pool:
            futures = [pool.submit(_polish_worker, rep, heavy_starts[rep], null_starts[rep],
                                   data.counts[rep], data.n, float(data.logcomb[rep]))
                       for rep in range(n_reps)]
            for completed, future in enumerate(as_completed(futures), start=1):
                results.extend(future.result())
                print(f"Optimized {completed}/{n_reps} replicates", flush=True)
    return sorted(results, key=lambda row: (row["replicate"], row["model"], row["grid_rank"]))


def parameter_columns(full, model):
    if model == "heavy":
        sigma, mass, gamma, xi, scale, b, sin, sout, steepness = full
        return {"sigma_star": np.sqrt(sigma), "m_tail": mass, "gamma": gamma,
                "xi": xi, "sigma_tilde": scale, "b": b, "s_in": sin,
                "s_out": sout, "k": steepness}
    sigma, b, sin, sout, steepness = full
    return {"sigma_star": np.sqrt(sigma), "m_tail": 0.0, "gamma": np.nan,
            "xi": np.nan, "sigma_tilde": np.nan, "b": b, "s_in": sin,
            "s_out": sout, "k": steepness}


def choose_best_fits(results, n_reps):
    fits = []
    for rep in range(1, n_reps + 1):
        heavy = max((r for r in results if r["replicate"] == rep and r["model"] == "heavy"),
                    key=lambda r: r["logLik"]).copy()
        null = max((r for r in results if r["replicate"] == rep and r["model"] == "null"),
                   key=lambda r: r["logLik"]).copy()
        # The exact m_tail=0 boundary belongs to the SSS model. Keep it available
        # after both models have been independently optimized.
        at_null = null["logLik"] >= heavy["logLik"]
        if at_null:
            full = heavy["full"].copy()
            full[[0, 5, 6, 7, 8]] = null["full"]
            full[1] = 0.0
            heavy.update(full=full, logLik=null["logLik"], solution_source="null_boundary")
        fits.append({"replicate": rep, "heavy": heavy, "null": null, "at_null": at_null})
    return fits


def fitted_curves(fit, x, settings):
    globals().update(settings)
    workspace = MothCoupledQxWorkspace(x, SOLVE_DX, DOMAIN_BOUND, B_PARAM_GUESS, verbose=False)
    p_heavy = workspace.full_heavy_cline(fit["heavy"]["full"])[0]
    p_null = workspace.full_null_cline(fit["null"]["full"])
    return fit["replicate"], workspace.xs, p_heavy, p_null


def summarize_fits(fits, data, heavy_starts, null_starts):
    rows = []
    h_count, n_count = len(active_heavy_names()), len(active_null_names())
    for i, fit in enumerate(fits):
        h, nul = fit["heavy"], fit["null"]
        sigma, mass, gamma, xi, scale, b, sin, sout, steepness = h["full"]
        n_sigma, n_b, n_sin, n_sout, n_k = nul["full"]
        kernel = make_gpd_positive_kernel(mass, gamma, xi, scale, SOLVE_DX,
                                         int(round(2 * DOMAIN_BOUND / SOLVE_DX)) + 1)
        lrt = 2.0 * (h["logLik"] - nul["logLik"])
        row = {
            "replicate": i + 1, "model": "fast_coupled_qx_heavy", "selection_type": SELECTION_TYPE,
            "sigma_star": np.sqrt(sigma), "sigma_star_sq": sigma, "m_tail": mass,
            "grid_m_tail": kernel.grid_mass, "raw_grid_m_tail": kernel.raw_grid_mass,
            "gamma": gamma if mass > 0 else np.nan, "xi": xi if mass > 0 else np.nan,
            "sigma_tilde": scale if mass > 0 else np.nan,
            "ell_tail": np.sqrt(kernel.ell_tail_sq) if mass > 0 else np.nan,
            "ell_tail_sq": kernel.ell_tail_sq if mass > 0 else np.nan,
            "mean_excess_jump": scale / (1 - xi) if mass > 0 else np.nan,
            "b": b, "s_in": sin, "s_out": sout, "k": steepness, "logLik": h["logLik"],
            "null_sigma_star": np.sqrt(n_sigma), "null_sigma_star_sq": n_sigma,
            "null_b": n_b, "null_s_in": n_sin, "null_s_out": n_sout, "null_k": n_k,
            "null_logLik": nul["logLik"], "LRT": lrt, "LRT_df": h_count - n_count,
            "p_value": stats.chi2.sf(lrt, h_count - n_count),
            "heavy_param_count": h_count, "null_param_count": n_count,
            "heavy_is_null_boundary": fit["at_null"],
            "heavy_success": h["optimizer_success"], "null_success": nul["optimizer_success"],
            "heavy_message": h["optimizer_message"], "null_message": nul["optimizer_message"],
            "heavy_nfev": h["nfev"], "null_nfev": nul["nfev"],
            "heavy_nit": h["nit"], "null_nit": nul["nit"],
            "heavy_solution_source": h["solution_source"], "null_solution_source": nul["solution_source"],
            "heavy_best_start": h["grid_rank"], "null_best_start": nul["grid_rank"],
            "grid_best_logLik": heavy_starts[i][0][1], "null_grid_best_logLik": null_starts[i][0][1],
            "grid_init_points": GRID_INIT_POINTS, "top_grid_starts": TOP_GRID_STARTS,
            "grid_seed": RANDOM_SEED, "null_grid_seed": NULL_GRID_SEED,
            "replicate_seed": REPLICATE_SEED if MRR_simulated_cline else np.nan,
            "MRR_simulated_cline": MRR_simulated_cline, "data_file": DATA_FILE,
            "flip_allele_frequency": FLIP_ALLELE_FREQUENCY, "solve_dx": SOLVE_DX,
            "domain_bound": DOMAIN_BOUND, "sampling_records": len(data.samples) // len(data.counts),
            "unique_locations": len(data.x), "total_sample_size": int(data.n.sum()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


# Output and execution

def export_cline(curves, fit, data, output_dir):
    rep, xs, p_heavy, p_null = curves
    full = fit["heavy"]["full"]
    sin, sout, b, steepness = full[6], full[7], full[5], full[8]
    prediction = pd.DataFrame({
        "x": xs,
        "selection_coeff": selection_profile_patch_np(xs, sin, sout, b, SELECTION_TYPE, steepness),
        "p_alt_fit": carbonaria_pheno_prob_from_allele_np(p_heavy),
        "p_null_fit": carbonaria_pheno_prob_from_allele_np(p_null),
        "allele_p_alt_fit": p_heavy, "allele_p_null_fit": p_null,
    })
    observed = pd.DataFrame({
        "x": data.x, "p_observed": data.counts[rep - 1] / data.n,
        "observed_count": data.counts[rep - 1], "observed_sample_size": data.n,
    })
    if data.deterministic_p is not None:
        observed["deterministic_allele_frequency"] = data.deterministic_p
        observed["deterministic_phenotype_frequency"] = data.deterministic_p * (2 - data.deterministic_p)
    combined = pd.concat([prediction, observed], ignore_index=True).sort_values("x")
    suffix = f"_rep{rep:03d}" if MRR_simulated_cline else ""
    name = f"coupled_qx_fast_splitS_{SELECTION_TYPE}_sin{sin:.3f}_sout{sout:.3f}{suffix}.csv"
    combined.to_csv(output_dir / name, index=False)


def plot_fit(curves, fit, data, row, output_dir):
    rep, xs, p_heavy, p_null = curves
    plt.figure(figsize=(11, 7), dpi=150)
    plt.axvline(-row["b"], color="red", linestyle="--", alpha=0.3)
    plt.axvline(-row["null_b"], color="navy", linestyle=":", alpha=0.25)
    plt.plot(xs, carbonaria_pheno_prob_from_allele_np(p_null), color="navy",
             linestyle="--", linewidth=2.0, alpha=0.7, label="Null")
    plt.plot(xs, carbonaria_pheno_prob_from_allele_np(p_heavy), color="red",
             linewidth=2.5, label="SSS model")
    if data.deterministic_p is not None:
        plt.plot(data.x, data.deterministic_p * (2 - data.deterministic_p),
                 color="grey", linestyle=":", label="Deterministic cline")
    plt.scatter(data.x, data.counts[rep - 1] / data.n, color="black", s=16,
                alpha=0.6, label="Binomial sample" if MRR_simulated_cline else "Data")
    plt.title(f"SSS vs Null: replicate {rep}, LRT p={row['p_value']:.2e}")
    plt.xlabel("Position x (km)")
    plt.ylabel("Carbonaria phenotype frequency")
    plt.xlim(data.x.min() - 50, min(0.0, data.x.max() + 50))
    plt.ylim(-0.02, 1.02)
    plt.legend()
    plt.tight_layout()
    if SAVE_PLOT:
        base = Path(PLOT_FILE)
        name = f"{base.stem}_rep{rep:03d}{base.suffix}" if MRR_simulated_cline else base.name
        plt.savefig(output_dir / name, dpi=300, bbox_inches="tight")
    if SHOW_PLOT:
        plt.show()
    else:
        plt.close()


def main():
    data = load_data(DATA_FILE, MRR_simulated_cline, N_REPS, REPLICATE_SEED, FLIP_ALLELE_FREQUENCY)
    if np.any(np.abs(data.x) > DOMAIN_BOUND):
        raise ValueError("Sampling locations must lie inside DOMAIN_BOUND.")
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    n_reps = len(data.counts)
    print(f"Loaded {len(data.x)} locations; fitting {n_reps} replicate(s). "
          f"Grid clines: {'GPU' if GPU_AVAILABLE and USE_GPU_FOR_GRID_PRECOMPUTE else 'CPU'}. "
          f"Grid likelihoods: {'GPU' if GPU_AVAILABLE and USE_GPU_FOR_GRID_LIKELIHOOD else 'CPU'}.")
    if MRR_simulated_cline:
        data.samples.to_csv(output_dir / "mrr_binomial_samples.csv", index=False)
    workspace = MothCoupledQxWorkspace(data.x, SOLVE_DX, DOMAIN_BOUND, B_PARAM_GUESS, verbose=False)
    heavy_candidates = generate_model_candidates(workspace, "heavy", GRID_INIT_POINTS, RANDOM_SEED)
    null_candidates = generate_model_candidates(workspace, "null", GRID_INIT_POINTS, NULL_GRID_SEED)
    heavy_starts = evaluate_grid(workspace, heavy_candidates, "heavy", data)
    null_starts = evaluate_grid(workspace, null_candidates, "null", data)
    del workspace, heavy_candidates, null_candidates
    if GPU_AVAILABLE:
        cp.get_default_memory_pool().free_all_blocks()

    results = polish_replicates_parallel(heavy_starts, null_starts, data)
    fits = choose_best_fits(results, n_reps)
    summary = summarize_fits(fits, data, heavy_starts, null_starts)
    summary.to_csv(output_dir / SUMMARY_FILE, index=False)
    starts_table = pd.DataFrame([
        {**{k: v for k, v in result.items() if k != "full"},
         **parameter_columns(result["full"], result["model"])} for result in results])
    starts_table.to_csv(output_dir / f"{Path(SUMMARY_FILE).stem}_starts.csv", index=False)

    plot_rep = int(PLOT_REPLICATE) if MRR_simulated_cline else 1
    if (SHOW_PLOT or SAVE_PLOT) and not 1 <= plot_rep <= n_reps:
        raise ValueError("PLOT_REPLICATE must be between 1 and the number of replicates.")
    needed = [fit for fit in fits if EXPORT_CLINES or
              ((SHOW_PLOT or SAVE_PLOT) and fit["replicate"] == plot_rep)]
    settings = worker_settings()
    if _pool_size(len(needed)) == 1:
        with threadpool_limits(limits=1):
            curves = [fitted_curves(fit, data.x, settings) for fit in needed]
    else:
        with ProcessPoolExecutor(
            max_workers=_pool_size(len(needed)), mp_context=_make_mp_context(),
            initializer=_worker_init, initargs=(settings, data.x),
        ) as pool:
            futures = [pool.submit(fitted_curves, fit, data.x, settings) for fit in needed]
            curves = sorted((future.result() for future in as_completed(futures)),
                            key=lambda curve: curve[0])
    for curve in curves:
        rep = curve[0]
        fit = fits[rep - 1]
        if EXPORT_CLINES:
            export_cline(curve, fit, data, output_dir)
        if (SHOW_PLOT or SAVE_PLOT) and rep == plot_rep:
            plot_fit(curve, fit, data, summary.iloc[rep - 1], output_dir)

    if n_reps == 1:
        print(summary[["sigma_star", "m_tail", "gamma", "xi", "sigma_tilde", "b",
                       "logLik", "null_sigma_star", "null_logLik", "LRT", "p_value"]]
              .to_string(index=False))
    else:
        print(summary[["sigma_star", "null_sigma_star", "m_tail", "p_value"]]
              .describe(percentiles=[0.025, 0.5, 0.975]).loc[["mean", "2.5%", "50%", "97.5%"]]
              .to_string())
    print(f"Results saved in {output_dir}")
    return summary


if __name__ == "__main__":
    mp.freeze_support()
    main()
