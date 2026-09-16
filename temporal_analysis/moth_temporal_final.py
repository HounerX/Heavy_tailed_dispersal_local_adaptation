#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fast coupled-qx inference for the Biston betularia cline."""

from __future__ import annotations

import math
import os
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.optimize as optimize
import scipy.stats as stats
from scipy.special import gammaln, expit
from scipy.linalg import lapack

try:
    from scipy.stats import qmc
    QMC_AVAILABLE = True
except Exception:
    qmc = None
    QMC_AVAILABLE = False

try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

# ==============================================================================
# 1. USER CONFIG
# ==============================================================================
DATA_FILE = "carbonaria_early_table.csv"
RECENT_DATA_FILE = "carbonaria_recent_table.csv"

# Temporal analysis: 30 generations from the historical cline to the recent cline.
TEMPORAL_GENERATIONS = 30

# True  -> 3 connected cubic Bezier sections describe the historical cline;
#          compare Bezier->heavy vs Bezier->diffusion with an LRT.
# False -> fit historical heavy and diffusion equilibria; compare H/H, H/D, D/D by AIC.
USE_THREE_BEZIER_INITIAL_CONDITION = False

# Three-piece Bezier settings. These are descriptive-initial-condition settings,
# not a second numerical solver configuration.
BEZIER_BREAK_SEARCH_HALF_WIDTH_KM = 10.0
BEZIER_BREAK_GRID_POINTS = 7
BEZIER_MIN_SECTION_WIDTH_KM = 10.0
BEZIER_EPS = 1e-8
BEZIER_MIRROR_ABOUT_ZERO = True
BEZIER_CONTROLS_FILE = "temporal_three_bezier_controls.csv"
TEMPORAL_CLINES_FILE = "temporal_cline_predictions_bezier.csv"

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

# Plot only the empirically observed / western half of the symmetric cline.
# IMPORTANT: this changes plotting ONLY. All fitting and temporal propagation still
# use the full numerical domain [-DOMAIN_BOUND, +DOMAIN_BOUND].
PLOT_X_MIN = -DOMAIN_BOUND
PLOT_X_MAX = 0.0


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

# ==============================================================================
# TWO INDEPENDENT QMC GRIDS
# ==============================================================================
# 1) EQUILIBRIUM grid: used ONLY when USE_THREE_BEZIER_INITIAL_CONDITION=False.
#    This matches the standalone equilibrium script (the second code).
EQUILIBRIUM_GRID_INIT_POINTS = 100000
EQUILIBRIUM_GRID_PROGRESS_EVERY = 25
EQUILIBRIUM_TOP_GRID_STARTS = 3
EQUILIBRIUM_RANDOM_SEED = 120

EQUILIBRIUM_GRID_PARAMETER_BOUNDS = {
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

# 2) TEMPORAL grid: used for the 30-generation forward-time fit, regardless of
#    whether p(x,0) comes from Bezier or from an equilibrium fit.
#    These retain the temporal search ranges from the original first script.
TEMPORAL_GRID_INIT_POINTS = 200000
TEMPORAL_GRID_PROGRESS_EVERY = 25
TEMPORAL_TOP_GRID_STARTS = 3
TEMPORAL_RANDOM_SEED = 120

TEMPORAL_GRID_PARAMETER_BOUNDS = {
    "sigma_star_sq": (0.05, 250.0),
    "m_tail": (1e-5, 0.99),
    "gamma": (0.3, 0.95 * DOMAIN_BOUND),
    "xi": (XI_MIN, XI_MAX),
    "sigma_tilde": (0.2, 250.0),
    "s_neg": (1e-5, S_MAX),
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

print(f"Selection model: {SELECTION_MODEL} -> SELECTION_TYPE={SELECTION_TYPE}")
print("dominance likelihood q=2p-p^2")
print(f"Grid dx={SOLVE_DX}, domain bound=\u00b1{DOMAIN_BOUND}")
print(f"xi range allowed: [{XI_MIN}, {XI_MAX}]")
print("Coupled constraints active: "
      f"sigma*^2<=gamma^2(1-m_tail)={ENFORCE_SIGMA_STAR_TRUNCATION}, "
      f"resolution_floor (this is for numerical stablity)={ENFORCE_RESOLUTION_FLOOR}")
print(f"Inferring b with initial guess: {B_PARAM_GUESS}")
if SYMMETRIC_SELECTION:
    print(f"Selection inference: SYMMETRIC, s_in = s_out. Guess={S_IN_GUESS}")
else:
    print(f"Selection inference: ASYMMETRIC. Guesses: s_in={S_IN_GUESS}, s_out={S_OUT_GUESS}")
print(f"Selection inference mode: {'INFERRED' if INFER_SELECTION else 'FIXED'}")
print(f"Steepness k inference mode: {'INFERRED' if INFER_K else 'FIXED'}")

# ==============================================================================
# 2. LOAD DATA
# ==============================================================================
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError(
        f"{DATA_FILE!r} was not found. Put the moth CSV in the working directory "
        f"or edit DATA_FILE at the top of this script."
    )

df = pd.read_csv(DATA_FILE).dropna()
required_cols = {"x", "allele_frequency", "Total"}
missing = required_cols.difference(df.columns)
if missing:
    raise ValueError(f"DATA_FILE is missing required columns: {sorted(missing)}")

x_raw = df["x"].astype(float).to_numpy()
p_raw = df["allele_frequency"].astype(float).to_numpy()
n_raw = df["Total"].astype(float).to_numpy()

if FLIP_ALLELE_FREQUENCY:
    p_raw = 1.0 - p_raw

p_raw = np.clip(p_raw, 0.0, 1.0)
n_raw = np.maximum(n_raw, 0.0)

k_raw = np.rint(p_raw * n_raw)
k_raw = np.clip(k_raw, 0.0, n_raw)

dfk = (
    pd.DataFrame({"x": x_raw, "k": k_raw, "n": n_raw})
    .groupby("x", as_index=False)
    .agg({"k": "sum", "n": "sum"})
    .sort_values("x")
)

x_obs = dfk["x"].to_numpy(dtype=np.float64)
k_obs = dfk["k"].to_numpy(dtype=np.float64)
n_obs = dfk["n"].to_numpy(dtype=np.float64)
nmk_obs = n_obs - k_obs
p_obs = np.where(n_obs > 0, k_obs / n_obs, 0.0)

LOGCOMB_CONST = float(np.sum(gammaln(n_obs + 1.0) - gammaln(k_obs + 1.0) - gammaln(nmk_obs + 1.0)))
print(f"Loaded {len(df)} rows -> {len(dfk)} unique x locations.")

if GPU_AVAILABLE:
    print("CuPy found. GPU acceleration ENABLED for grid evaluation.")
else:
    print("CuPy not found. GPU acceleration disabled. Falling back to CPU grid evaluation.")

# ==============================================================================
# 3. NUMERICAL HELPERS
# ==============================================================================
def _next_pow2(n: int) -> int:
    return int(2 ** math.ceil(math.log2(max(2, int(n)))))

def carbonaria_pheno_prob_from_allele_np(p_allele: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p_allele, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    q = p * (2.0 - p)
    return np.clip(q, 1e-12, 1.0 - 1e-12)

def log_lik_from_allele_prediction(p_pred: np.ndarray) -> float:
    q = carbonaria_pheno_prob_from_allele_np(p_pred)
    ll = LOGCOMB_CONST + np.sum(k_obs * np.log(q) + nmk_obs * np.log1p(-q))
    return float(ll) if np.isfinite(ll) else -1e100

def selection_profile_patch_np(x: np.ndarray, s_in: float, s_out: float, b_val: float, sel_type: str, k_val: float = 0.128) -> np.ndarray:
    """Selection coefficient for the fitted allele p."""
    x = np.asarray(x, dtype=np.float64)
    b_val = max(float(b_val), 1e-8)
    s_in = float(np.clip(s_in, 1e-12, S_MAX))
    s_out = float(np.clip(s_out, 1e-12, S_MAX))
    abs_x = np.abs(x)

    if sel_type == "bishop_linear":
        shift = np.log(s_out / s_in)
        fraction = expit(k_val * (abs_x - b_val) - shift)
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
        key = ("heavy",) + tuple(round(float(v), CACHE_KEY_DIGITS) for v in theta)
        cached = self._cache_get(self.pred_cache, key)
        if cached is not None:
            return cached, np.nan, np.nan, np.nan

        if not self.valid_heavy(theta):
            return np.full_like(x_obs, np.nan, dtype=np.float64), np.nan, np.nan, np.nan

        sigma_star_sq, m_tail, gamma, xi, sigma_tilde, b_val, s_in, s_out, k_val = [float(v) for v in theta]
        w_patch, w_patch_fft = self._source_and_fft(sigma_star_sq, s_in, s_out, b_val, k_val)
        s_vec = selection_profile_patch_np(self.xs, s_in, s_out, b_val, SELECTION_TYPE, k_val)
        kernel_info = make_gpd_positive_kernel(m_tail, gamma, xi, sigma_tilde, self.dx, self.n)
        if kernel_info.grid_mass <= 1e-14:
            return np.full_like(x_obs, np.nan, dtype=np.float64), np.nan, np.nan, np.nan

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
            return np.full_like(x_obs, np.nan, dtype=np.float64)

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


def equilibrium_bounds_dict(workspace: MothCoupledQxWorkspace) -> Dict[str, Tuple[float, float]]:
    """Return the direct user-defined parameter box bounds (single-parameter)."""
    required = {"sigma_star_sq", "m_tail", "gamma", "xi", "sigma_tilde", "b", "s_in", "s_out", "k"}
    missing = required.difference(EQUILIBRIUM_GRID_PARAMETER_BOUNDS)
    if missing:
        raise ValueError(f"EQUILIBRIUM_GRID_PARAMETER_BOUNDS is missing required keys: {sorted(missing)}")

    out: Dict[str, Tuple[float, float]] = {}
    for name in required:
        lo, hi = EQUILIBRIUM_GRID_PARAMETER_BOUNDS[name]
        lo = float(lo)
        hi = float(hi)
        if not (np.isfinite(lo) and np.isfinite(hi) and hi > lo):
            raise ValueError(f"Invalid EQUILIBRIUM_GRID_PARAMETER_BOUNDS[{name!r}] = {(lo, hi)}; need finite low < high.")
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
EQUILIBRIUM_GRID_LOG_SCALE_NAMES = {"sigma_star_sq", "gamma", "sigma_tilde", "b", "s_in", "s_out", "k"}
EQUILIBRIUM_GRID_LINEAR_SCALE_NAMES = {"m_tail", "xi"}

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
        elif name in EQUILIBRIUM_GRID_LOG_SCALE_NAMES:
            out[:, j] = np.exp(np.log(lo) + u[:, j] * (np.log(hi) - np.log(lo)))
        else:
            out[:, j] = lo + u[:, j] * (hi - lo)
    return out

def generate_grid_candidates(workspace: MothCoupledQxWorkspace, n_points: int) -> np.ndarray:
    rng = np.random.default_rng(EQUILIBRIUM_RANDOM_SEED)
    h_names = active_heavy_names()
    grid_bounds = equilibrium_bounds_dict(workspace)
    d = len(h_names)

    n_points = int(max(n_points, 1))
    if QMC_AVAILABLE and n_points >= 8:
        m = int(math.ceil(math.log2(n_points)))
        sampler = qmc.Sobol(d=d, scramble=True, seed=EQUILIBRIUM_RANDOM_SEED)
        u = sampler.random_base2(m=m)[:n_points, :]
        grid_source = "Sobol/QMC"
    else:
        u = rng.random((n_points, d))
        grid_source = "pseudo-random"

    print(f"Equilibrium grid: {grid_source} sampled directly from EQUILIBRIUM_GRID_PARAMETER_BOUNDS")
    print_bounds_table("Grid bounds:", grid_bounds, h_names)

    active = _scale_unit_to_bounds(u, h_names, grid_bounds)
    full = np.vstack([full_heavy_from_active(row, h_names) for row in active])

    clipped = []
    for row in full:
        active_row = active_from_full_heavy(row, h_names)
        for j, name in enumerate(h_names):
            lo, hi = grid_bounds[name]
            active_row[j] = np.clip(active_row[j], lo, hi)
        clipped.append(full_heavy_from_active(active_row, h_names))
    full = np.vstack(clipped)

    rounded = np.round(full, decimals=9)
    _, idx = np.unique(rounded, axis=0, return_index=True)
    full = full[np.sort(idx)]

    # Remove candidates that violate the active constraints.
    feas = np.array([heavy_constraints_feasible(row) for row in full], dtype=bool)
    n_total = len(full)
    full = full[feas]
    print(f"Coupled-constraint filter: kept {len(full)}/{n_total} grid candidates "
          f"(dropped {n_total - len(full)} infeasible).")
    if len(full) == 0:
        raise RuntimeError(
            "All grid candidates violated the active constraints. "
            "Adjust EQUILIBRIUM_GRID_PARAMETER_BOUNDS."
        )
    return full

def objective_heavy_active(active: Sequence[float], names: Sequence[str], workspace: MothCoupledQxWorkspace) -> float:
    full = full_heavy_from_active(active, names)
    # Smooth wall for coupled-constraint violations: always worse than any feasible
    # point, with a gradient that points back toward the feasible region.
    viol, _ = heavy_constraint_violation(full)
    if viol > 0.0:
        return CONSTRAINT_PENALTY_SCALE * (1.0 + viol)
    p_pred, _, _, _ = workspace.predict_heavy(full)
    if np.any(~np.isfinite(p_pred)):
        return 1e100
    ll = log_lik_from_allele_prediction(p_pred)
    return float(-ll) if np.isfinite(ll) else 1e100

def objective_null_active(active: Sequence[float], names: Sequence[str], workspace: MothCoupledQxWorkspace, fallback_heavy: Sequence[float]) -> float:
    full = full_null_from_active(active, names, fallback_heavy)
    p_pred = workspace.predict_null(full)
    if np.any(~np.isfinite(p_pred)):
        return 1e100
    ll = log_lik_from_allele_prediction(p_pred)
    return float(-ll) if np.isfinite(ll) else 1e100

def _evaluate_candidates(
    workspace: MothCoupledQxWorkspace,
    candidates: np.ndarray,
    *,
    progress_every: int,
    label: str,
) -> Tuple[Optional[np.ndarray], Optional[float], List[Tuple[float, np.ndarray]], Optional[np.ndarray], Optional[float]]:
    best_ll = -np.inf
    best = None
    scored: List[Tuple[float, np.ndarray]] = []
    best_null_ll = -np.inf
    best_null_seed = None
    t0 = time.time()

    for i, theta in enumerate(candidates, start=1):
        # Heavy-tailed score: use the complete candidate.
        p_pred, _, _, _ = workspace.predict_heavy(theta)
        if np.any(~np.isfinite(p_pred)):
            ll = -np.inf
        else:
            ll = log_lik_from_allele_prediction(p_pred)

        if ll > best_ll:
            best_ll = float(ll)
            best = theta.copy()
        scored.append((float(ll), theta.copy()))

        # Diffusion/null score from the SAME Sobol candidate cloud.
        # Keep sigma_star_sq, b and any active selection/k coordinates; ignore all
        # GPD-tail coordinates (m_tail, gamma, xi, sigma_tilde).
        null_theta = np.array([theta[0], theta[5], theta[6], theta[7], theta[8]], dtype=np.float64)
        p_null = workspace.predict_null(null_theta)
        if np.any(~np.isfinite(p_null)):
            null_ll = -np.inf
        else:
            null_ll = log_lik_from_allele_prediction(p_null)
        if null_ll > best_null_ll:
            best_null_ll = float(null_ll)
            best_null_seed = theta.copy()

        if i % int(max(1, progress_every)) == 0 or i == len(candidates):
            print(
                f"  {label}: evaluated {i}/{len(candidates)} candidates | "
                f"best heavy LL={best_ll:.6f} | best null LL={best_null_ll:.6f} | "
                f"elapsed={time.time()-t0:.1f}s",
                flush=True,
            )

    scored = sorted(scored, key=lambda z: z[0], reverse=True)
    scored = [(ll, th) for ll, th in scored if np.isfinite(ll)]
    return (
        best,
        best_ll if np.isfinite(best_ll) else None,
        scored,
        best_null_seed,
        best_null_ll if np.isfinite(best_null_ll) else None,
    )

# ==============================================================================
# GPU ACCELERATED GRID EVALUATION
# ==============================================================================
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

def evaluate_candidates_gpu(workspace: MothCoupledQxWorkspace, candidates: np.ndarray, batch_size=512):
    """Batched GPU evaluation of candidate parameter sets."""
    if not GPU_AVAILABLE:
        print("Falling back to CPU candidate evaluation...")
        return _evaluate_candidates(workspace, candidates, progress_every=EQUILIBRIUM_GRID_PROGRESS_EVERY, label="CPU equilibrium grid")

    B_total = candidates.shape[0]
    best_ll = -np.inf
    best_theta = None
    scored = []
    best_null_ll = -np.inf
    best_null_seed = None

    xs_gpu = cp.asarray(workspace.xs, dtype=cp.float64)
    x_obs_gpu = cp.asarray(x_obs, dtype=cp.float64)
    k_obs_gpu = cp.asarray(k_obs, dtype=cp.float64)
    nmk_obs_gpu = cp.asarray(nmk_obs, dtype=cp.float64)
    N_grid = workspace.n
    L_pad = workspace.l_pad

    # Precompute interpolation indices on GPU
    pos = (x_obs_gpu - float(workspace.xs[0])) / float(workspace.dx)
    idx0 = cp.clip(cp.floor(pos).astype(cp.int64), 0, N_grid - 2)
    frac = pos - idx0.astype(cp.float64)

    t0 = time.time()
    print(f"  GPU Eval: processing {B_total} candidates in batches of {batch_size}...")

    for start in range(0, B_total, batch_size):
        end = min(B_total, start + batch_size)
        theta_batch = cp.asarray(candidates[start:end], dtype=cp.float64)
        B = theta_batch.shape[0]

        sigma_star_sq = theta_batch[:, 0]
        m_tail = theta_batch[:, 1]
        gamma_b = theta_batch[:, 2]
        xi_val = theta_batch[:, 3]
        sigma_tilde = theta_batch[:, 4]
        b_val = theta_batch[:, 5]
        s_in = theta_batch[:, 6]
        s_out = theta_batch[:, 7]
        k_val = theta_batch[:, 8]

        # 1. Batched Selection Profile
        abs_x = cp.abs(xs_gpu)
        if SELECTION_TYPE == "bishop_linear":
            shift = cp.log(s_out / s_in)
            exponent = -(k_val[:, None] * (abs_x[None, :] - b_val[:, None]) - shift[:, None])
            fraction = 1.0 / (1.0 + cp.exp(cp.clip(exponent, -100, 100)))
            s_vec = s_in[:, None] - (s_in[:, None] + s_out[:, None]) * fraction
        elif SELECTION_TYPE == "linear":
            raw_s = s_in[:, None] * (1.0 - abs_x[None, :] / b_val[:, None])
            s_vec = cp.maximum(raw_s, -s_out[:, None])
        else:
            s_vec = cp.where(abs_x[None, :] <= b_val[:, None], s_in[:, None], -s_out[:, None])

        # 2. Local Solve for w_patch (Batched)
        D_local = cp.maximum(sigma_star_sq / 2.0, 1e-10)
        dx2 = workspace.dx ** 2
        diag_P = (1.0 / PSEUDO_DT) + (2.0 * D_local / dx2) # m_tail_eff = 0 for local
        off_P = -D_local / dx2

        cprime = cp.empty((B, N_grid), dtype=cp.float64)
        dprime = cp.empty((B, N_grid), dtype=cp.float64)
        p_buf = cp.empty((B, N_grid), dtype=cp.float64)

        if SELECTION_TYPE in {"step", "asym_step"}:
            w_patch = cp.where(abs_x[None, :] <= b_val[:, None], 1.0, 0.0)
        else:
            w_patch = cp.where(abs_x[None, :] <= b_val[:, None], 1.0, 0.0)
            for _ in range(workspace.max_p_iter):
                reac = s_vec * w_patch * (1.0 - w_patch)**2
                rhs = (1.0 / PSEUDO_DT) * w_patch + reac
                rhs[:, 0] = 0.0; rhs[:, -1] = 0.0
                w_next, cprime, dprime = _cupy_tridiag_solve_batch(off_P, diag_P, off_P, rhs, cp, cprime, dprime, p_buf)
                w_next = cp.clip(w_next, 0.0, 1.0)
                if float(cp.max(cp.abs(w_next - w_patch))) < workspace.p_tol:
                    w_patch = w_next
                    break
                w_patch, p_buf = w_next, w_patch

        # 3. GPD Kernel & Batched FFT Convolution
        dist_vec = cp.arange(N_grid, dtype=cp.float64) * workspace.dx
        z = dist_vec[None, :] - gamma_b[:, None]
        mask = dist_vec[None, :] > gamma_b[:, None]

        base = 1.0 + xi_val[:, None] * cp.maximum(z, 0.0) / sigma_tilde[:, None]
        valid_base = base > 0.0

        log_pdf = cp.where(valid_base, -cp.log(sigma_tilde[:, None]) - (1.0 / xi_val[:, None] + 1.0) * cp.log(cp.maximum(base, 1e-12)), -np.inf)
        log_pdf = cp.where(cp.abs(xi_val[:, None]) <= 1e-10, -cp.log(sigma_tilde[:, None]) - cp.maximum(z, 0.0) / sigma_tilde[:, None], log_pdf)

        k_pos = cp.where(mask & valid_base, (m_tail[:, None] / (2.0 * sigma_tilde[:, None])) * cp.exp(log_pdf) * sigma_tilde[:, None] * workspace.dx, 0.0)

        raw_grid_mass = 2.0 * cp.sum(k_pos, axis=1)
        scale = cp.where(raw_grid_mass > 1e-14, m_tail / raw_grid_mass, 0.0)
        k_pos *= scale[:, None]

        grid_mass = 2.0 * cp.sum(k_pos, axis=1)
        ell_tail_sq = cp.where(grid_mass > 1e-14, (2.0 * cp.sum((dist_vec[None, :] ** 2) * k_pos, axis=1)) / (2.0 * grid_mass), 0.0)

        kernel_padded = cp.zeros((B, L_pad), dtype=cp.float64)
        kernel_padded[:, :N_grid] = k_pos
        kernel_padded[:, L_pad - (N_grid - 1):] = k_pos[:, 1:][:, ::-1]

        src_pad = cp.zeros((B, L_pad), dtype=cp.float64)
        src_pad[:, :N_grid] = w_patch

        J_patch = cp.fft.ifft(cp.fft.fft(kernel_padded, axis=1) * cp.fft.fft(src_pad, axis=1), axis=1).real[:, :N_grid]

        # 4. Main SSS Approx Solve
        diag_P_main = (1.0 / PSEUDO_DT) + (2.0 * D_local / dx2) + grid_mass
        p_curr = cp.where(abs_x[None, :] <= b_val[:, None], 1.0, 0.0)

        if FAST_STEP_BYPASS_Q and SELECTION_TYPE in {"step", "asym_step"}:
            for _ in range(workspace.max_qx_iter):
                reac = s_vec * p_curr * (1.0 - p_curr)**2
                rhs = (1.0 / PSEUDO_DT) * p_curr + reac + J_patch
                rhs[:, 0] = 0.0; rhs[:, -1] = 0.0
                p_next, cprime, dprime = _cupy_tridiag_solve_batch(off_P, diag_P_main, off_P, rhs, cp, cprime, dprime, p_buf)
                p_next = cp.clip(p_next, 0.0, 1.0)
                if float(cp.max(cp.abs(p_next - p_curr))) < workspace.qx_tol:
                    p_curr = p_next
                    break
                p_curr, p_buf = p_next, p_curr
        else:
            diag_Q = 1.0 + 2.0 * ell_tail_sq / dx2
            off_Q = -ell_tail_sq / dx2
            q_buf = cp.empty((B, N_grid), dtype=cp.float64)
            for _ in range(workspace.max_qx_iter):
                rhs_q = p_curr - w_patch
                rhs_q[:, 0] = 0.0; rhs_q[:, -1] = 0.0
                q_curr, cprime, dprime = _cupy_tridiag_solve_batch(off_Q, diag_Q, off_Q, rhs_q, cp, cprime, dprime, q_buf)

                reac = s_vec * p_curr * (1.0 - p_curr)**2
                rhs_p = (1.0 / PSEUDO_DT) * p_curr + reac + J_patch + grid_mass[:, None] * q_curr
                rhs_p[:, 0] = 0.0; rhs_p[:, -1] = 0.0

                p_next, cprime, dprime = _cupy_tridiag_solve_batch(off_P, diag_P_main, off_P, rhs_p, cp, cprime, dprime, p_buf)
                p_next = cp.clip(p_next, 0.0, 1.0)
                if float(cp.max(cp.abs(p_next - p_curr))) < workspace.qx_tol:
                    p_curr = p_next
                    break
                p_curr, p_buf = p_next, p_curr

        # 5. Interpolate & Likelihood
        p0 = p_curr[cp.arange(B)[:, None], idx0]
        p1 = p_curr[cp.arange(B)[:, None], idx0 + 1]
        p_obs_pred = cp.clip(p0 * (1.0 - frac[None, :]) + p1 * frac[None, :], 1e-12, 1.0 - 1e-12)

        q_pheno = cp.clip(p_obs_pred * (2.0 - p_obs_pred), 1e-12, 1.0 - 1e-12)
        ll_batch = LOGCOMB_CONST + cp.sum(k_obs_gpu * cp.log(q_pheno) + nmk_obs_gpu * cp.log1p(-q_pheno), axis=1)

        # 6. Diffusion/null likelihood on the SAME Sobol candidates.
        # Only sigma_star_sq, b and active selection/k coordinates matter here;
        # m_tail, gamma, xi and sigma_tilde are ignored.
        if SELECTION_TYPE in {"step", "asym_step"}:
            p_null = cp.where(abs_x[None, :] <= b_val[:, None], 1.0, 0.0)
            null_buf = cp.empty((B, N_grid), dtype=cp.float64)
            for _ in range(workspace.max_p_iter):
                reac_null = s_vec * p_null * (1.0 - p_null)**2
                rhs_null = (1.0 / PSEUDO_DT) * p_null + reac_null
                rhs_null[:, 0] = 0.0; rhs_null[:, -1] = 0.0
                p_null_next, cprime, dprime = _cupy_tridiag_solve_batch(
                    off_P, diag_P, off_P, rhs_null, cp, cprime, dprime, null_buf
                )
                p_null_next = cp.clip(p_null_next, 0.0, 1.0)
                if float(cp.max(cp.abs(p_null_next - p_null))) < workspace.p_tol:
                    p_null = p_null_next
                    break
                p_null, null_buf = p_null_next, p_null
        else:
            # For bishop_linear/linear, w_patch was already computed by the exact
            # m_tail=0 local solve, so it is the null cline for this candidate.
            p_null = w_patch

        pn0 = p_null[cp.arange(B)[:, None], idx0]
        pn1 = p_null[cp.arange(B)[:, None], idx0 + 1]
        p_null_obs = cp.clip(pn0 * (1.0 - frac[None, :]) + pn1 * frac[None, :], 1e-12, 1.0 - 1e-12)
        q_null = cp.clip(p_null_obs * (2.0 - p_null_obs), 1e-12, 1.0 - 1e-12)
        null_ll_batch = LOGCOMB_CONST + cp.sum(
            k_obs_gpu * cp.log(q_null) + nmk_obs_gpu * cp.log1p(-q_null), axis=1
        )

        # CPU sync
        ll_cpu = cp.asnumpy(ll_batch)
        null_ll_cpu = cp.asnumpy(null_ll_batch)
        for i in range(B):
            if np.isfinite(ll_cpu[i]):
                scored.append((float(ll_cpu[i]), candidates[start + i].copy()))
                if ll_cpu[i] > best_ll:
                    best_ll = float(ll_cpu[i])
                    best_theta = candidates[start + i].copy()
            if np.isfinite(null_ll_cpu[i]) and null_ll_cpu[i] > best_null_ll:
                best_null_ll = float(null_ll_cpu[i])
                best_null_seed = candidates[start + i].copy()

        cp.get_default_memory_pool().free_all_blocks()

        if (start + batch_size) % (batch_size * 5) == 0 or (start + batch_size) >= B_total:
            print(
                f"  GPU Eval: {min(B_total, start + batch_size)}/{B_total} candidates evaluated | "
                f"best heavy LL={best_ll:.6f} | best null LL={best_null_ll:.6f} | "
                f"elapsed={time.time()-t0:.1f}s"
            )

    scored = sorted(scored, key=lambda z: z[0], reverse=True)
    return (
        best_theta,
        best_ll,
        scored,
        best_null_seed,
        best_null_ll if np.isfinite(best_null_ll) else None,
    )


def grid_initialize(
    workspace: MothCoupledQxWorkspace,
) -> Tuple[Optional[np.ndarray], Optional[float], List[Tuple[float, np.ndarray]], Optional[np.ndarray], Optional[float]]:
    candidates = generate_grid_candidates(workspace, EQUILIBRIUM_GRID_INIT_POINTS)
    print("\n=== Coupled_qx candidate-grid initialization ===")
    print(f"Candidate count (feasible): {len(candidates)}")
    print("Candidates are sampled from EQUILIBRIUM_GRID_PARAMETER_BOUNDS and evaluated with the main solver settings.")
    print("The SAME candidate cloud is also scored as the diffusion null by ignoring GPD-tail coordinates.")

    if GPU_AVAILABLE:
        _, _, scored, null_grid_best, null_grid_best_ll = evaluate_candidates_gpu(
            workspace, candidates, batch_size=512
        )
    else:
        _, _, scored, null_grid_best, null_grid_best_ll = _evaluate_candidates(
            workspace,
            candidates,
            progress_every=int(EQUILIBRIUM_GRID_PROGRESS_EVERY),
            label="grid",
        )

    if not scored:
        return None, None, [], null_grid_best, null_grid_best_ll

    best_ll, best = scored[0]
    top = scored[:max(1, int(EQUILIBRIUM_TOP_GRID_STARTS))]
    print(
        "Best HEAVY grid-candidate params: "
        f"sigma_star_sq={best[0]:.4g}, m_tail={best[1]:.4g}, gamma={best[2]:.4g}, "
        f"xi={best[3]:.4g}, sigma_tilde={best[4]:.4g}, b={best[5]:.4g}, "
        f"s_in={best[6]:.4g}, s_out={best[7]:.4g}, k={best[8]:.4g}"
    )
    if null_grid_best is not None and null_grid_best_ll is not None:
        print(
            "Best NULL grid initialization from the same candidate cloud: "
            f"sigma_star_sq={null_grid_best[0]:.4g}, b={null_grid_best[5]:.4g}, "
            f"s_in={null_grid_best[6]:.4g}, s_out={null_grid_best[7]:.4g}, "
            f"k={null_grid_best[8]:.4g}, LL={null_grid_best_ll:.6f}"
        )
    return best.copy(), float(best_ll), top, null_grid_best, null_grid_best_ll

def _lbfgsb_options(maxiter: int, maxfun: int) -> Dict[str, float | int | bool]:
    # Matches the simulated-inference script: an explicit 3-point central Jacobian
    # is supplied at the minimize() call (jac="3-point"), so no finite-difference
    # `eps` is passed here, and ftol/gtol use the simulated script's 1e-6/1e-5.
    # `maxfun` is accepted for call-signature compatibility but not forwarded,
    # since the simulated script does not set it.
    return {
        "maxiter": int(maxiter),
        "ftol": float(POLISH_FTOL),
        "gtol": float(POLISH_GTOL),
        "disp": False,
    }

def polish_heavy(workspace: MothCoupledQxWorkspace, starts: List[np.ndarray]) -> Tuple[np.ndarray, float, optimize.OptimizeResult]:
    h_names = active_heavy_names()
    bdict = equilibrium_bounds_dict(workspace)
    bounds = get_active_bounds(h_names, bdict)

    best_res = None
    best_full = None
    best_ll = -np.inf

    for s_idx, start_full in enumerate(starts, start=1):
        x0 = active_from_full_heavy(start_full, h_names)
        for j, (lo, hi) in enumerate(bounds):
            x0[j] = np.clip(x0[j], lo, hi)

        start_obj = objective_heavy_active(x0, h_names, workspace)
        start_ll = -float(start_obj) if np.isfinite(start_obj) else -np.inf
        start_result = optimize.OptimizeResult(
            x=x0.copy(),
            fun=float(start_obj),
            success=True,
            message="start_or_grid_candidate",
            nfev=1,
            nit=0,
        )
        if start_ll > best_ll:
            best_ll = start_ll
            best_full = full_heavy_from_active(x0, h_names)
            best_res = start_result

        print(f"\nPolishing heavy model start {s_idx}/{len(starts)} with L-BFGS-B...")
        res = optimize.minimize(
            objective_heavy_active,
            x0=x0,
            args=(h_names, workspace),
            method="L-BFGS-B",
            jac="3-point",
            bounds=bounds,
            options=_lbfgsb_options(POLISH_MAXITER, POLISH_MAXFUN),
        )
        full = full_heavy_from_active(res.x, h_names)
        ll = -float(res.fun) if np.isfinite(res.fun) else -np.inf
        improved = ll > start_ll + 1e-9
        feasible = heavy_constraints_feasible(full)
        print(
            f"  start {s_idx} done: start_LL={start_ll:.6f}, final_LL={ll:.6f}, "
            f"improved={bool(improved)}, feasible={bool(feasible)}, "
            f"success={bool(res.success)}, nfev={getattr(res, 'nfev', -1)}"
        )

        # Only accept a polished point that is both better and feasible.
        if ll > best_ll and improved and feasible:
            best_ll = ll
            best_full = full
            best_res = res

    if best_full is None or best_res is None:
        raise RuntimeError("Heavy polishing failed to produce a valid result.")
    return best_full, best_ll, best_res

def fit_null(
    workspace: MothCoupledQxWorkspace,
    null_grid_seed: np.ndarray,
) -> Tuple[np.ndarray, float, optimize.OptimizeResult]:
    n_names = active_null_names()
    bdict = equilibrium_bounds_dict(workspace)
    bounds = get_active_bounds(n_names, bdict)

    # Independent null initialization: use the best diffusion score found while
    # evaluating the shared Sobol/QMC cloud, not the fitted heavy MLE.
    start_null = np.array([
        null_grid_seed[0], null_grid_seed[5], null_grid_seed[6],
        null_grid_seed[7], null_grid_seed[8]
    ], dtype=np.float64)
    x0 = active_from_full_null(start_null, n_names)
    for j, (lo, hi) in enumerate(bounds):
        x0[j] = np.clip(x0[j], lo, hi)

    start_obj = objective_null_active(x0, n_names, workspace, null_grid_seed)
    start_ll = -float(start_obj) if np.isfinite(start_obj) else -np.inf

    print("\n=== Fitting Null model from its independent grid initialization ===")
    print(
        f"null-grid start: sigma_star_sq={start_null[0]:.6g}, b={start_null[1]:.6g}, "
        f"LL={start_ll:.6f}"
    )
    res = optimize.minimize(
        objective_null_active,
        x0=x0,
        args=(n_names, workspace, null_grid_seed),
        method="L-BFGS-B",
        jac="3-point",
        bounds=bounds,
        options=_lbfgsb_options(max(40, int(POLISH_MAXITER // 2)), max(400, int(POLISH_MAXFUN // 2))),
    )
    ll = -float(res.fun) if np.isfinite(res.fun) else -np.inf

    if ll + 1e-9 < start_ll:
        full = full_null_from_active(x0, n_names, null_grid_seed)
        fallback = optimize.OptimizeResult(
            x=x0.copy(),
            fun=float(start_obj),
            success=True,
            message="null_l_bfgs_b_not_improved_returned_independent_grid_start",
            nfev=int(getattr(res, "nfev", 0)) + 1,
            nit=int(getattr(res, "nit", 0)),
        )
        return full, start_ll, fallback

    full = full_null_from_active(res.x, n_names, null_grid_seed)
    return full, ll, res

# ==============================================================================
# 6. MAIN EXECUTION
# ==============================================================================

# ==============================================================================
# 6. OPTIONAL THREE-SECTION BEZIER INITIAL CONDITION
# ==============================================================================
@dataclass
class ThreeBezierFit:
    x_min: float
    break1: float
    break2: float
    x_max: float
    increasing: bool
    controls: np.ndarray
    weighted_rmse: float

    def predict_q_observed_branch(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        z = piecewise_three_bezier_predict(
            x, self.controls, self.x_min, self.break1, self.break2, self.x_max
        )
        q = z if self.increasing else (1.0 - z)
        return np.clip(q, BEZIER_EPS, 1.0 - BEZIER_EPS)

    def predict_q_for_temporal_grid(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        x_eval = -np.abs(x) if BEZIER_MIRROR_ABOUT_ZERO else x
        return self.predict_q_observed_branch(x_eval)


def _bernstein_cubic(u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=np.float64)
    return np.column_stack([
        (1.0-u)**3,
        3.0*u*(1.0-u)**2,
        3.0*u*u*(1.0-u),
        u**3,
    ])


def piecewise_three_bezier_predict(
    x: np.ndarray,
    controls: np.ndarray,
    x_min: float,
    break1: float,
    break2: float,
    x_max: float,
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    controls = np.asarray(controls, dtype=np.float64)
    xc = np.clip(x, x_min, x_max)
    out = np.zeros_like(xc)
    pieces = (
        (xc <= break1, x_min, break1, 0),
        ((xc > break1) & (xc <= break2), break1, break2, 3),
        (xc > break2, break2, x_max, 6),
    )
    for mask, lo, hi, j0 in pieces:
        if not np.any(mask):
            continue
        u = np.clip((xc[mask]-lo)/max(hi-lo, 1e-12), 0.0, 1.0)
        out[mask] = _bernstein_cubic(u) @ controls[j0:j0+4]
    return np.clip(out, BEZIER_EPS, 1.0-BEZIER_EPS)


def _weighted_isotonic_increasing(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    w = np.maximum(np.asarray(w, dtype=np.float64), 1e-12)
    vals = list(y.copy())
    weights = list(w.copy())
    starts = list(range(len(y)))
    ends = list(range(len(y)))
    i = 0
    while i < len(vals)-1:
        if vals[i] <= vals[i+1] + 1e-15:
            i += 1
            continue
        ww = weights[i] + weights[i+1]
        vv = (weights[i]*vals[i] + weights[i+1]*vals[i+1]) / ww
        vals[i:i+2] = [vv]
        weights[i:i+2] = [ww]
        ends[i] = ends[i+1]
        del starts[i+1]
        del ends[i+1]
        i = max(i-1, 0)
    fit = np.empty_like(y)
    for v, a, b in zip(vals, starts, ends):
        fit[a:b+1] = v
    return fit


def _weighted_edge_mean(y: np.ndarray, w: np.ndarray, left: bool, frac: float=0.15) -> float:
    m = max(2, int(math.ceil(frac*len(y))))
    sl = slice(0, m) if left else slice(len(y)-m, len(y))
    return float(np.average(y[sl], weights=np.maximum(w[sl], 1.0)))


def _x_at_level(x: np.ndarray, y: np.ndarray, target: float) -> float:
    idx = np.flatnonzero(y >= target)
    if idx.size == 0:
        return float(x[-1])
    j = int(idx[0])
    if j == 0:
        return float(x[0])
    y0, y1 = float(y[j-1]), float(y[j])
    x0, x1 = float(x[j-1]), float(x[j])
    if y1 <= y0 + 1e-12:
        return x1
    f = np.clip((target-y0)/(y1-y0), 0.0, 1.0)
    return float(x0 + f*(x1-x0))


def _bezier_initial_breaks(x: np.ndarray, q: np.ndarray, n: np.ndarray) -> Tuple[float,float]:
    iso = _weighted_isotonic_increasing(q, n)
    lo = float(np.clip(_weighted_edge_mean(q,n,True), 0.0, 1.0))
    hi = float(np.clip(_weighted_edge_mean(q,n,False), 0.0, 1.0))
    if hi <= lo + 0.05:
        lo, hi = float(np.min(iso)), float(np.max(iso))
    span = max(hi-lo, 1e-6)
    return _x_at_level(x, iso, lo+0.08*span), _x_at_level(x, iso, lo+0.92*span)


def _bezier_design_matrix(x, x_min, b1, b2, x_max):
    x = np.asarray(x, dtype=np.float64)
    xc = np.clip(x, x_min, x_max)
    A = np.zeros((xc.size,10), dtype=np.float64)
    pieces = (
        (xc <= b1, x_min, b1, 0),
        ((xc > b1) & (xc <= b2), b1, b2, 3),
        (xc > b2, b2, x_max, 6),
    )
    for mask, lo, hi, j0 in pieces:
        if np.any(mask):
            u = np.clip((xc[mask]-lo)/max(hi-lo,1e-12), 0.0, 1.0)
            A[np.ix_(mask, np.arange(j0,j0+4))] = _bernstein_cubic(u)
    return A


def _fit_bezier_controls(xx, qq, w, x_min, b1, b2, x_max, start_controls=None):
    A = _bezier_design_matrix(xx, x_min, b1, b2, x_max)
    if start_controls is None:
        iso = _weighted_isotonic_increasing(qq,w)
        x_ctrl = np.array([
            x_min, x_min+(b1-x_min)/3, x_min+2*(b1-x_min)/3, b1,
            b1+(b2-b1)/3, b1+2*(b2-b1)/3, b2,
            b2+(x_max-b2)/3, b2+2*(x_max-b2)/3, x_max,
        ])
        c0 = np.interp(x_ctrl, xx, iso)
    else:
        c0 = np.asarray(start_controls, dtype=np.float64).copy()
    c0 = np.clip(np.maximum.accumulate(c0), BEZIER_EPS, 1.0-BEZIER_EPS)
    def fun(c):
        r = A@c - qq
        return float(np.dot(w, r*r))
    def jac(c):
        r = A@c - qq
        return 2.0*(A.T@(w*r))
    D = np.zeros((9,10), dtype=np.float64)
    for j in range(9):
        D[j,j] = -1.0
        D[j,j+1] = 1.0
    return optimize.minimize(
        fun, c0, jac=jac, method="SLSQP",
        bounds=[(BEZIER_EPS,1.0-BEZIER_EPS)]*10,
        constraints=[optimize.LinearConstraint(D,0.0,np.inf)],
        options={"maxiter":120,"ftol":1e-12,"disp":False},
    )


def fit_three_bezier_early_cline() -> ThreeBezierFit:
    order = np.argsort(x_obs)
    xx = np.asarray(x_obs[order], dtype=np.float64)
    qq0 = np.asarray(p_obs[order], dtype=np.float64)
    nn = np.maximum(np.asarray(n_obs[order], dtype=np.float64), 1.0)
    corr = float(np.corrcoef(xx,qq0)[0,1]) if len(xx)>2 and np.std(qq0)>0 else 1.0
    increasing = bool(corr >= 0.0)
    qq = qq0 if increasing else (1.0-qq0)
    x_min, x_max = float(xx[0]), float(xx[-1])
    minw = float(BEZIER_MIN_SECTION_WIDTH_KM)
    b1_init, b2_init = _bezier_initial_breaks(xx,qq,nn)
    b1_init = float(np.clip(b1_init, x_min+minw, x_max-2*minw))
    b2_init = float(np.clip(b2_init, b1_init+minw, x_max-minw))
    w = nn/np.mean(nn)

    def search(c1,c2,half,ng,warm=None):
        out=[]; seen=set()
        for a in np.linspace(c1-half,c1+half,ng):
            for b in np.linspace(c2-half,c2+half,ng):
                a=float(np.clip(a,x_min+minw,x_max-2*minw))
                b=float(np.clip(b,x_min+2*minw,x_max-minw))
                if b-a < minw: continue
                key=(round(a,10),round(b,10))
                if key in seen: continue
                seen.add(key)
                res=_fit_bezier_controls(xx,qq,w,x_min,a,b,x_max,warm)
                if np.isfinite(res.fun): out.append((float(res.fun),a,b,res))
        if not out: raise RuntimeError("Three-Bezier breakpoint search failed.")
        out.sort(key=lambda z:z[0]); return out

    half=float(BEZIER_BREAK_SEARCH_HALF_WIDTH_KM)
    ng=max(3,int(BEZIER_BREAK_GRID_POINTS))
    coarse=search(b1_init,b2_init,half,ng)
    _,b1c,b2c,resc=coarse[0]
    step=2*half/max(ng-1,1)
    refined=search(b1c,b2c,max(step,0.25),5,np.asarray(resc.x,dtype=np.float64))
    _,b1,b2,best=refined[0]
    controls=np.clip(np.maximum.accumulate(np.asarray(best.x,dtype=np.float64)),BEZIER_EPS,1-BEZIER_EPS)
    pred_t=piecewise_three_bezier_predict(xx,controls,x_min,b1,b2,x_max)
    pred_q=pred_t if increasing else (1.0-pred_t)
    wrmse=math.sqrt(float(np.sum(w*(pred_q-qq0)**2)/np.sum(w)))
    fit=ThreeBezierFit(x_min,b1,b2,x_max,increasing,controls,wrmse)
    x_controls=np.array([
        x_min, x_min+(b1-x_min)/3, x_min+2*(b1-x_min)/3, b1,
        b1+(b2-b1)/3, b1+2*(b2-b1)/3, b2,
        b2+(x_max-b2)/3, b2+2*(x_max-b2)/3, x_max,
    ])
    y_controls=controls if increasing else (1-controls)
    pd.DataFrame({"control_index":np.arange(10),"x_control":x_controls,
                  "q_control_carbonaria_pheno":y_controls,
                  "break1":b1,"break2":b2}).to_csv(BEZIER_CONTROLS_FILE,index=False)
    print("\nThree-section Bezier historical fit:")
    print(f"  break1={b1:.3f}; break2={b2:.3f}; weighted RMSE={wrmse:.6g}")
    return fit


# ==============================================================================
# 7. RECENT DATA + TEMPORAL MODEL
# ==============================================================================
def load_moth_counts(filename: str):
    if not os.path.exists(filename):
        raise FileNotFoundError(f"{filename!r} was not found.")
    d=pd.read_csv(filename).dropna()
    required={"x","allele_frequency","Total"}
    missing=required.difference(d.columns)
    if missing: raise ValueError(f"{filename} is missing required columns: {sorted(missing)}")
    xx=d["x"].astype(float).to_numpy()
    qq=np.clip(d["allele_frequency"].astype(float).to_numpy(),0.0,1.0)
    nn=np.maximum(d["Total"].astype(float).to_numpy(),0.0)
    kk=np.clip(np.rint(qq*nn),0.0,nn)
    g=(pd.DataFrame({"x":xx,"k":kk,"n":nn}).groupby("x",as_index=False)
       .agg({"k":"sum","n":"sum"}).sort_values("x"))
    xo=g["x"].to_numpy(dtype=np.float64)
    ko=g["k"].to_numpy(dtype=np.float64)
    no=g["n"].to_numpy(dtype=np.float64)
    qo=np.where(no>0,ko/no,0.0)
    return d,xo,ko,no,qo


recent_df,recent_x_obs,recent_k_obs,recent_n_obs,recent_q_obs=load_moth_counts(RECENT_DATA_FILE)
recent_nmk_obs=recent_n_obs-recent_k_obs
RECENT_LOGCOMB_CONST=float(np.sum(
    gammaln(recent_n_obs+1)-gammaln(recent_k_obs+1)-gammaln(recent_nmk_obs+1)
))


def recent_loglik_from_allele_prediction(p_pred: np.ndarray) -> float:
    q=carbonaria_pheno_prob_from_allele_np(p_pred)
    ll=RECENT_LOGCOMB_CONST+np.sum(recent_k_obs*np.log(q)+recent_nmk_obs*np.log1p(-q))
    return float(ll) if np.isfinite(ll) else -1e100


class TemporalGPDWorkspace:
    """30-generation forward model using the SAME SOLVE_DX and implicit tridiagonal solver."""
    def __init__(self, xs: np.ndarray, p0: np.ndarray):
        self.xs=np.asarray(xs,dtype=np.float64)
        self.p0=np.asarray(p0,dtype=np.float64)
        self.dx=float(self.xs[1]-self.xs[0])
        self.n=int(self.xs.size)
        self.l_pad=_next_pow2(2*self.n-1)
        self.zeros_mid_len=int(self.l_pad-(2*self.n-1))
        idx=np.searchsorted(self.xs,recent_x_obs,side="right")-1
        idx=np.clip(idx,0,self.n-2).astype(np.int64)
        xl=self.xs[idx]; xr=self.xs[idx+1]
        self.interp_idx=idx
        self.interp_frac=((recent_x_obs-xl)/np.maximum(xr-xl,1e-300)).astype(np.float64)
        self.cache=OrderedDict()

    def interp_recent(self,p):
        i=self.interp_idx; f=self.interp_frac
        return p[i]*(1-f)+p[i+1]*f

    def _kernel_fft(self,m,gamma,xi,stilde):
        info=make_gpd_positive_kernel(m,gamma,xi,stilde,self.dx,self.n)
        kneg=info.k_pos[1:][::-1]
        kernel=np.concatenate([info.k_pos,np.zeros(self.zeros_mid_len),kneg])
        return info,np.fft.fft(kernel)

    def evolve_heavy_full(self,theta):
        theta=np.asarray(theta,dtype=np.float64).ravel()
        sigma,m,gamma,xi,stilde,sneg=[float(v) for v in theta]
        key=("T",)+tuple(round(float(v),CACHE_KEY_DIGITS) for v in theta)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key].copy()
        info,kfft=self._kernel_fft(m,gamma,xi,stilde)
        D=max(sigma/2.0,0.0)
        r=D/(self.dx**2)
        solver=SparseTridiagonalSolver(self.n,1.0+2.0*r,-r)
        p=self.p0.copy(); p[0]=0.0; p[-1]=0.0
        tail_active=info.grid_mass>1e-14
        for _ in range(int(TEMPORAL_GENERATIONS)):
            if tail_active:
                pad=np.zeros(self.l_pad,dtype=np.complex128); pad[:self.n]=p
                tail=np.fft.ifft(np.fft.fft(pad)*kfft).real[:self.n]
            else:
                tail=np.zeros_like(p)
            selection=-sneg*p*(1.0-p)**2
            rhs=p+tail-info.grid_mass*p+selection
            rhs[0]=0.0; rhs[-1]=0.0
            pn=solver.solve(rhs)
            if np.any(~np.isfinite(pn)) or np.min(pn)<-0.10 or np.max(pn)>1.10:
                return np.full(self.n,np.nan)
            p=np.clip(pn,0.0,1.0)
        self.cache[key]=p.copy(); self.cache.move_to_end(key)
        while len(self.cache)>PREDICTION_CACHE_SIZE: self.cache.popitem(last=False)
        return p

    def evolve_null_full(self,theta_null):
        sigma,sneg=[float(v) for v in np.asarray(theta_null).ravel()]
        return self.evolve_heavy_full([sigma,0.0,SOLVE_DX,0.0,SOLVE_DX,sneg])

    def predict_heavy(self,theta):
        p=self.evolve_heavy_full(theta)
        if np.any(~np.isfinite(p)): return np.full_like(recent_x_obs,np.nan)
        return np.clip(self.interp_recent(p),1e-12,1-1e-12)

    def predict_null(self,theta):
        p=self.evolve_null_full(theta)
        if np.any(~np.isfinite(p)): return np.full_like(recent_x_obs,np.nan)
        return np.clip(self.interp_recent(p),1e-12,1-1e-12)


TEMP_HEAVY_NAMES=["sigma_star_sq","m_tail","gamma","xi","sigma_tilde","s_neg"]
TEMP_NULL_NAMES=["sigma_star_sq","s_neg"]
TEMP_LOG_NAMES={"sigma_star_sq","gamma","sigma_tilde","s_neg"}
TEMP_LINEAR_NAMES={"m_tail","xi"}


def temporal_bounds(names):
    return [tuple(map(float,TEMPORAL_GRID_PARAMETER_BOUNDS[n])) for n in names]


def temporal_constraint_violation(theta):
    theta=np.asarray(theta,dtype=np.float64)
    sigma,m,gamma,xi,stilde,sneg=[float(v) for v in theta]
    viol=0.0
    for name,val in zip(TEMP_HEAVY_NAMES,theta):
        lo,hi=TEMPORAL_GRID_PARAMETER_BOUNDS[name]
        if not np.isfinite(val): return 1e6
        if val<lo: viol+=(lo-val)/max(abs(lo),1.0)
        elif val>hi: viol+=(val-hi)/max(abs(hi),1.0)
    if ENFORCE_RESOLUTION_FLOOR:
        if gamma<SOLVE_DX: viol+=(SOLVE_DX-gamma)/SOLVE_DX
        if stilde<SOLVE_DX: viol+=(SOLVE_DX-stilde)/SOLVE_DX
    if ENFORCE_SIGMA_STAR_TRUNCATION:
        cap=gamma*gamma*max(1.0-m,0.0)
        if sigma>cap*(1+CONSTRAINT_REL_TOL): viol+=(sigma-cap)/max(cap,1e-12)
    return float(viol)


def temporal_heavy_objective(theta,ws):
    viol=temporal_constraint_violation(theta)
    if viol>0: return CONSTRAINT_PENALTY_SCALE*(1.0+viol)
    pred=ws.predict_heavy(theta)
    if np.any(~np.isfinite(pred)): return 1e100
    return -recent_loglik_from_allele_prediction(pred)


def temporal_null_objective(theta,ws):
    theta=np.asarray(theta,dtype=np.float64)
    if theta.size!=2: return 1e100
    for name,val in zip(TEMP_NULL_NAMES,theta):
        lo,hi=TEMPORAL_GRID_PARAMETER_BOUNDS[name]
        if not np.isfinite(val) or val<lo or val>hi: return 1e100
    pred=ws.predict_null(theta)
    if np.any(~np.isfinite(pred)): return 1e100
    return -recent_loglik_from_allele_prediction(pred)


def generate_temporal_grid_candidates(n_points:int):
    """ONE temporal Sobol cloud. Both heavy and diffusion are scored from it."""
    n_points=int(max(1,n_points)); d=len(TEMP_HEAVY_NAMES)
    if QMC_AVAILABLE and n_points>=8:
        m=int(math.ceil(math.log2(n_points)))
        u=qmc.Sobol(d=d,scramble=True,seed=TEMPORAL_RANDOM_SEED).random_base2(m)[:n_points]
    else:
        u=np.random.default_rng(TEMPORAL_RANDOM_SEED).random((n_points,d))
    out=np.empty_like(u,dtype=np.float64)
    for j,name in enumerate(TEMP_HEAVY_NAMES):
        lo,hi=map(float,TEMPORAL_GRID_PARAMETER_BOUNDS[name])
        if name in TEMP_LOG_NAMES:
            out[:,j]=np.exp(np.log(lo)+u[:,j]*(np.log(hi)-np.log(lo)))
        else:
            out[:,j]=lo+u[:,j]*(hi-lo)
    return out


def _evaluate_temporal_shared_cpu(candidates,ws,score_heavy=True,score_null=True):
    heavy=[]; null=[]; t0=time.time()
    for i,theta in enumerate(candidates,start=1):
        if score_heavy and temporal_constraint_violation(theta)<=0:
            ll=-temporal_heavy_objective(theta,ws)
            if np.isfinite(ll) and ll>-1e90: heavy.append((float(ll),theta.copy()))
        if score_null:
            nt=np.array([theta[0],theta[5]],dtype=np.float64)
            ll=-temporal_null_objective(nt,ws)
            if np.isfinite(ll) and ll>-1e90: null.append((float(ll),nt))
        if i%max(1,int(TEMPORAL_GRID_PROGRESS_EVERY))==0 or i==len(candidates):
            bh=max((z[0] for z in heavy),default=-np.inf)
            bn=max((z[0] for z in null),default=-np.inf)
            print(f"  Temporal CPU grid {i}/{len(candidates)} | heavy={bh:.6f} | diffusion={bn:.6f} | {time.time()-t0:.1f}s")
    heavy.sort(key=lambda z:z[0],reverse=True); null.sort(key=lambda z:z[0],reverse=True)
    return heavy,null


def _evaluate_temporal_shared_gpu(candidates,ws,score_heavy=True,score_null=True,batch_size=512):
    if not GPU_AVAILABLE:
        return _evaluate_temporal_shared_cpu(candidates,ws,score_heavy,score_null)
    n=ws.n; lpad=ws.l_pad; dx=ws.dx; dx2=dx*dx
    p0=cp.asarray(ws.p0,dtype=cp.float64)
    idx=cp.asarray(ws.interp_idx,dtype=cp.int64)
    frac=cp.asarray(ws.interp_frac,dtype=cp.float64)
    rk=cp.asarray(recent_k_obs,dtype=cp.float64)
    rnk=cp.asarray(recent_nmk_obs,dtype=cp.float64)
    dist=cp.arange(n,dtype=cp.float64)*dx
    heavy_scored=[]; null_scored=[]; t0=time.time()
    total=len(candidates)
    for start in range(0,total,batch_size):
        end=min(total,start+batch_size)
        tb=cp.asarray(candidates[start:end],dtype=cp.float64); B=end-start
        sigma=tb[:,0]; mt=tb[:,1]; gamma=tb[:,2]; xi=tb[:,3]; st=tb[:,4]; sneg=tb[:,5]
        D=cp.maximum(sigma/2.0,0.0); r=D/dx2; diag=1.0+2.0*r; off=-r
        cprime=cp.empty((B,n),dtype=cp.float64); dprime=cp.empty((B,n),dtype=cp.float64); buf=cp.empty((B,n),dtype=cp.float64)

        # Heavy kernel (null deliberately ignores these four tail coordinates).
        if score_heavy:
            z=dist[None,:]-gamma[:,None]; mask=z>0; zp=cp.maximum(z,0.0)
            xiz=cp.abs(xi)<=XI_ZERO_EPS; xis=cp.where(xiz,1.0,xi)
            base=1.0+xis[:,None]*zp/st[:,None]; bok=base>0
            de=(mt[:,None]/(2*st[:,None]))*cp.exp(-zp/st[:,None])
            dg=(mt[:,None]/(2*st[:,None]))*cp.power(cp.maximum(base,1e-300),-1.0/xis[:,None]-1.0)
            dens=cp.where(xiz[:,None],de,dg); dens=cp.where(mask & bok,dens,0.0)
            kp=dens*dx; raw=2*cp.sum(kp,axis=1)
            ren=cp.where(raw>1e-14,mt/raw,0.0); kp*=ren[:,None]; gm=2*cp.sum(kp,axis=1)
            kpad=cp.zeros((B,lpad),dtype=cp.float64); kpad[:,:n]=kp; kpad[:,lpad-(n-1):]=kp[:,1:][:,::-1]
            kfft=cp.fft.fft(kpad,axis=1)
            ph=cp.broadcast_to(p0[None,:],(B,n)).copy(); ph[:,0]=0; ph[:,-1]=0
            validh=cp.ones(B,dtype=cp.bool_)
        if score_null:
            pn=cp.broadcast_to(p0[None,:],(B,n)).copy(); pn[:,0]=0; pn[:,-1]=0
            validn=cp.ones(B,dtype=cp.bool_)

        for _ in range(int(TEMPORAL_GENERATIONS)):
            if score_heavy:
                sp=cp.zeros((B,lpad),dtype=cp.float64); sp[:,:n]=ph
                tail=cp.fft.ifft(cp.fft.fft(sp,axis=1)*kfft,axis=1).real[:,:n]
                sel=-sneg[:,None]*ph*(1-ph)**2
                rhs=ph+tail-gm[:,None]*ph+sel; rhs[:,0]=0; rhs[:,-1]=0
                phn,cprime,dprime=_cupy_tridiag_solve_batch(off,diag,off,rhs,cp,cprime,dprime,buf)
                validh &= cp.all(cp.isfinite(phn),axis=1) & (cp.min(phn,axis=1)>=-0.10) & (cp.max(phn,axis=1)<=1.10)
                ph=cp.clip(cp.nan_to_num(phn,nan=0,posinf=1,neginf=0),0,1)
            if score_null:
                seln=-sneg[:,None]*pn*(1-pn)**2
                rhsn=pn+seln; rhsn[:,0]=0; rhsn[:,-1]=0
                pnn,cprime,dprime=_cupy_tridiag_solve_batch(off,diag,off,rhsn,cp,cprime,dprime,buf)
                validn &= cp.all(cp.isfinite(pnn),axis=1) & (cp.min(pnn,axis=1)>=-0.10) & (cp.max(pnn,axis=1)<=1.10)
                pn=cp.clip(cp.nan_to_num(pnn,nan=0,posinf=1,neginf=0),0,1)

        def ll_from_p(p,valid):
            po=cp.clip(p[:,idx]*(1-frac[None,:])+p[:,idx+1]*frac[None,:],1e-12,1-1e-12)
            q=cp.clip(po*(2-po),1e-12,1-1e-12)
            ll=RECENT_LOGCOMB_CONST+cp.sum(rk[None,:]*cp.log(q)+rnk[None,:]*cp.log1p(-q),axis=1)
            return cp.where(valid,ll,-cp.inf)
        if score_heavy:
            llh=cp.asnumpy(ll_from_p(ph,validh))
            # Exact same feasibility rule as CPU/polishing.
            for j,ll in enumerate(llh):
                th=candidates[start+j]
                if np.isfinite(ll) and temporal_constraint_violation(th)<=0:
                    heavy_scored.append((float(ll),th.copy()))
        if score_null:
            lln=cp.asnumpy(ll_from_p(pn,validn))
            for j,ll in enumerate(lln):
                if np.isfinite(ll):
                    null_scored.append((float(ll),np.array([candidates[start+j,0],candidates[start+j,5]],dtype=np.float64)))
        cp.get_default_memory_pool().free_all_blocks()
        bh=max((z[0] for z in heavy_scored),default=-np.inf); bn=max((z[0] for z in null_scored),default=-np.inf)
        print(f"  Temporal GPU grid {end}/{total} | heavy={bh:.6f} | diffusion={bn:.6f} | {time.time()-t0:.1f}s",flush=True)
    heavy_scored.sort(key=lambda z:z[0],reverse=True); null_scored.sort(key=lambda z:z[0],reverse=True)
    return heavy_scored,null_scored


def evaluate_temporal_shared_grid(candidates,ws,score_heavy=True,score_null=True):
    if GPU_AVAILABLE:
        return _evaluate_temporal_shared_gpu(candidates,ws,score_heavy,score_null,batch_size=512)
    return _evaluate_temporal_shared_cpu(candidates,ws,score_heavy,score_null)


def polish_temporal_heavy(ws,scored,label):
    if not scored: raise RuntimeError(f"No valid heavy temporal grid candidates for {label}.")
    starts=[th for _,th in scored[:max(1,int(TEMPORAL_TOP_GRID_STARTS))]]
    bounds=temporal_bounds(TEMP_HEAVY_NAMES)
    best_ll=float(scored[0][0]); best=starts[0].copy(); best_res=optimize.OptimizeResult(x=best.copy(),fun=-best_ll,success=True,message="grid",nfev=1,nit=0)
    for j,x0 in enumerate(starts,1):
        print(f"\nTemporal heavy {label} L-BFGS-B start {j}/{len(starts)}...")
        res=optimize.minimize(temporal_heavy_objective,np.asarray(x0),args=(ws,),method="L-BFGS-B",jac="3-point",bounds=bounds,options=_lbfgsb_options(POLISH_MAXITER,POLISH_MAXFUN))
        ll=-float(res.fun) if np.isfinite(res.fun) else -np.inf
        if temporal_constraint_violation(res.x)<=0 and ll>best_ll:
            best_ll=ll; best=np.asarray(res.x,dtype=np.float64).copy(); best_res=res
    return best,best_ll,best_res


def polish_temporal_null(ws,scored,label):
    if not scored: raise RuntimeError(f"No valid diffusion temporal grid candidates for {label}.")
    starts=[th for _,th in scored[:max(1,int(TEMPORAL_TOP_GRID_STARTS))]]
    bounds=temporal_bounds(TEMP_NULL_NAMES)
    best_ll=float(scored[0][0]); best=starts[0].copy(); best_res=optimize.OptimizeResult(x=best.copy(),fun=-best_ll,success=True,message="grid",nfev=1,nit=0)
    for j,x0 in enumerate(starts,1):
        print(f"\nTemporal diffusion {label} L-BFGS-B start {j}/{len(starts)}...")
        res=optimize.minimize(temporal_null_objective,np.asarray(x0),args=(ws,),method="L-BFGS-B",jac="3-point",bounds=bounds,options=_lbfgsb_options(POLISH_MAXITER,POLISH_MAXFUN))
        ll=-float(res.fun) if np.isfinite(res.fun) else -np.inf
        if ll>best_ll:
            best_ll=ll; best=np.asarray(res.x,dtype=np.float64).copy(); best_res=res
    return best,best_ll,best_res


def aic(loglik, k):
    """Akaike information criterion: AIC = 2k - 2 log L."""
    return float(2.0 * int(k) - 2.0 * float(loglik))


def _half_mask(x):
    """Mask for the displayed western half; inference still uses the full domain."""
    x = np.asarray(x, dtype=np.float64)
    return (x >= PLOT_X_MIN - 1e-12) & (x <= PLOT_X_MAX + 1e-12)


def _plot_half_line(x, y, *args, **kwargs):
    m = _half_mask(x)
    return plt.plot(np.asarray(x)[m], np.asarray(y)[m], *args, **kwargs)


def _plot_half_scatter(x, y, *args, **kwargs):
    m = _half_mask(x)
    return plt.scatter(np.asarray(x)[m], np.asarray(y)[m], *args, **kwargs)


def _finish_half_cline_axes():
    plt.xlim(PLOT_X_MIN, PLOT_X_MAX)
    plt.ylim(-0.02, 1.02)
    plt.xlabel("x (km)")
    plt.ylabel("Carbonaria phenotype frequency")


def _aic_parameter_counts():
    """Count ONLY parameters actually estimated in each stage.

    Early heavy/null counts follow active_heavy_names()/active_null_names(), so
    fixed selection coefficients and fixed k are automatically excluded.
    Temporal counts follow the actual temporal optimizer vectors; s_neg is fitted
    and therefore counted.
    """
    return {
        "early_heavy": len(active_heavy_names()),
        "early_diffusion": len(active_null_names()),
        "temporal_heavy": len(TEMP_HEAVY_NAMES),
        "temporal_diffusion": len(TEMP_NULL_NAMES),
    }


# ==============================================================================
# 8. EARLY EQUILIBRIUM FIT (UNCHANGED SOLVER / HYPERPARAMETERS)
# ==============================================================================
def fit_early_equilibrium():
    ws=MothCoupledQxWorkspace(x_obs=x_obs,solve_dx=SOLVE_DX,domain_bound=DOMAIN_BOUND,b_guess=B_PARAM_GUESS)
    gb,gll,top,ngb,ngll=grid_initialize(ws)
    if gb is None or ngb is None: raise RuntimeError("Early grid initialization failed.")
    starts=[th for _,th in top] or [gb]
    heavy,llh,rh=polish_heavy(ws,starts)
    null,lln,rn=fit_null(ws,ngb)
    ph,gm,ell,raw=ws.full_heavy_cline(heavy)
    pn=ws.full_null_cline(null)
    return ws,heavy,llh,rh,null,lln,rn,ph,pn,gll,ngll


# ==============================================================================
# 9. RUN ANALYSIS
# ==============================================================================
print("\n====================================================")
print("30-GENERATION TEMPORAL INFERENCE")
print("====================================================")
print(f"One spatial resolution: SOLVE_DX={SOLVE_DX}")
print(f"One domain: +/-{DOMAIN_BOUND}")
if USE_THREE_BEZIER_INITIAL_CONDITION:
    print("Historical initial condition: 3-piece Bezier (equilibrium grid is skipped).")
else:
    print(f"Equilibrium Sobol size: EQUILIBRIUM_GRID_INIT_POINTS={int(EQUILIBRIUM_GRID_INIT_POINTS)}")
    print(f"Equilibrium TOP starts: EQUILIBRIUM_TOP_GRID_STARTS={int(EQUILIBRIUM_TOP_GRID_STARTS)}")
print(f"Temporal Sobol size: TEMPORAL_GRID_INIT_POINTS={int(TEMPORAL_GRID_INIT_POINTS)}")
print(f"Temporal TOP starts: TEMPORAL_TOP_GRID_STARTS={int(TEMPORAL_TOP_GRID_STARTS)}")
print(f"One L-BFGS-B config: maxiter={POLISH_MAXITER}, ftol={POLISH_FTOL:g}, gtol={POLISH_GTOL:g}")
print("Temporal diffusion is always implicit; no second temporal solver configuration exists.")

# Generate the temporal Sobol cloud ONCE and reuse these exact coordinates for all temporal pipelines.
temporal_candidates=generate_temporal_grid_candidates(int(TEMPORAL_GRID_INIT_POINTS))

comparison_rows=[]
late_parameter_rows=[]
temporal_plot_frames=[]


def _temporal_plot_frame(x, frequency, series, series_type, timepoint, fit_mode, sample_size=None):
    """Create one long-format series for the publication-quality R plot."""
    x=np.asarray(x,dtype=np.float64).ravel()
    frequency=np.asarray(frequency,dtype=np.float64).ravel()
    if x.size != frequency.size:
        raise ValueError(f"Plot series {series!r} has mismatched x/frequency lengths.")
    if sample_size is None:
        n=np.full(x.size,np.nan,dtype=np.float64)
    else:
        n=np.asarray(sample_size,dtype=np.float64).ravel()
        if n.size != x.size:
            raise ValueError(f"Plot series {series!r} has mismatched sample-size length.")
    return pd.DataFrame({
        "x":x,
        "frequency":frequency,
        "series":series,
        "series_type":series_type,
        "timepoint":timepoint,
        "fit_mode":fit_mode,
        "sample_size":n,
    })


def _temporal_parameter_row(scenario, initial_cline, temporal_dispersal, theta, loglik):
    """One transparent row describing the fitted late-generation temporal model."""
    theta=np.asarray(theta,dtype=np.float64).ravel()
    if temporal_dispersal == "heavy":
        vals=dict(zip(TEMP_HEAVY_NAMES,theta))
        return {
            "scenario":scenario,
            "initial_cline":initial_cline,
            "temporal_dispersal":"heavy",
            "sigma_star_sq":float(vals["sigma_star_sq"]),
            "m_tail":float(vals["m_tail"]),
            "gamma":float(vals["gamma"]),
            "xi":float(vals["xi"]),
            "sigma_tilde":float(vals["sigma_tilde"]),
            "s_neg":float(vals["s_neg"]),
            "m_tail_status":"fitted",
            "recent_logLik":float(loglik),
            "k_temporal":len(TEMP_HEAVY_NAMES),
            "conditional_temporal_AIC":aic(loglik,len(TEMP_HEAVY_NAMES)),
        }
    vals=dict(zip(TEMP_NULL_NAMES,theta))
    return {
        "scenario":scenario,
        "initial_cline":initial_cline,
        "temporal_dispersal":"diffusion",
        "sigma_star_sq":float(vals["sigma_star_sq"]),
        "m_tail":0.0,
        "gamma":np.nan,
        "xi":np.nan,
        "sigma_tilde":np.nan,
        "s_neg":float(vals["s_neg"]),
        "m_tail_status":"fixed at 0",
        "recent_logLik":float(loglik),
        "k_temporal":len(TEMP_NULL_NAMES),
        "conditional_temporal_AIC":aic(loglik,len(TEMP_NULL_NAMES)),
    }


def _add_conditional_aic_group(rows, group_name):
    """Compute delta-AIC/weights only among models sharing EXACTLY the same p(x,0)."""
    idx=[i for i,r in enumerate(rows) if r.get("comparison_group")==group_name]
    if len(idx) < 2:
        for i in idx:
            rows[i]["delta_AIC"]=np.nan
            rows[i]["AIC_weight"]=np.nan
        return
    vals=np.array([rows[i]["AIC"] for i in idx],dtype=np.float64)
    delta=vals-np.min(vals)
    rel=np.exp(-0.5*delta)
    weights=rel/np.sum(rel)
    for ii,d,w in zip(idx,delta,weights):
        rows[ii]["delta_AIC"]=float(d)
        rows[ii]["AIC_weight"]=float(w)


if USE_THREE_BEZIER_INITIAL_CONDITION:
    bez=fit_three_bezier_early_cline()
    temporal_x=np.arange(-DOMAIN_BOUND,DOMAIN_BOUND+SOLVE_DX/2,SOLVE_DX,dtype=np.float64)
    q0=bez.predict_q_for_temporal_grid(temporal_x)
    p0=1.0-np.sqrt(np.clip(1.0-q0,0.0,1.0))
    tws=TemporalGPDWorkspace(temporal_x,p0)
    hs,ns=evaluate_temporal_shared_grid(temporal_candidates,tws,True,True)
    bh,bhll,bhr=polish_temporal_heavy(tws,hs,"Bezier->heavy")
    bd,bdll,bdr=polish_temporal_null(tws,ns,"Bezier->diffusion")

    # Same fitted Bezier historical cline for both models: this is a clean
    # conditional temporal comparison of the subsequent 30-generation dynamics.
    k_bh=len(TEMP_HEAVY_NAMES); k_bd=len(TEMP_NULL_NAMES)
    aic_bh=aic(bhll,k_bh); aic_bd=aic(bdll,k_bd)
    lrt=max(0.0,2.0*(bhll-bdll)); df_lrt=k_bh-k_bd; p_lrt=float(stats.chi2.sf(lrt,df_lrt))

    print("\n=== BH: Bezier -> heavy ===")
    print(f"sigma_star_sq={bh[0]:.6g}; m_tail={bh[1]:.6g}; gamma={bh[2]:.6g}; xi={bh[3]:.6g}; sigma_tilde={bh[4]:.6g}; s_neg={bh[5]:.6g}; LL={bhll:.6f}")
    print("=== BD: Bezier -> diffusion ===")
    print(f"sigma_star_sq={bd[0]:.6g}; m_tail=0 [FIXED]; s_neg={bd[1]:.6g}; LL={bdll:.6f}")
    print(f"LRT: 2DeltaLL={lrt:.6f}; df={df_lrt}; p={p_lrt:.6e}")

    group="Same Bezier historical cline"
    comparison_rows.extend([
        {"model":"BH","initial_cline":"Bezier","recent":"heavy","recent_logLik":float(bhll),"k_temporal":k_bh,"AIC":aic_bh,"comparison_group":group,"directly_comparable_same_p0":True,"LRT":lrt,"df":df_lrt,"p_value":p_lrt},
        {"model":"BD","initial_cline":"Bezier","recent":"diffusion","recent_logLik":float(bdll),"k_temporal":k_bd,"AIC":aic_bd,"comparison_group":group,"directly_comparable_same_p0":True,"LRT":lrt,"df":df_lrt,"p_value":p_lrt},
    ])
    _add_conditional_aic_group(comparison_rows,group)
    cdf=pd.DataFrame(comparison_rows).sort_values("AIC").reset_index(drop=True)
    comparison_rows=cdf.to_dict("records")
    print("\n=== CONDITIONAL TEMPORAL AIC: given the SAME Bezier historical cline ===")
    print("Question: which dispersal model best explains the subsequent 30-generation evolution?")
    print(cdf[["model","recent_logLik","k_temporal","AIC","delta_AIC","AIC_weight"]].to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    print(f"Best subsequent-dispersal model conditional on the Bezier historical cline: {cdf.iloc[0]['model']}")

    late_parameter_rows.append(_temporal_parameter_row("BH","Bezier historical cline","heavy",bh,bhll))
    late_parameter_rows.append(_temporal_parameter_row("BD","Bezier historical cline","diffusion",bd,bdll))

    q_bh=carbonaria_pheno_prob_from_allele_np(tws.evolve_heavy_full(bh))
    q_bd=carbonaria_pheno_prob_from_allele_np(tws.evolve_null_full(bd))
    temporal_plot_frames.extend([
        _temporal_plot_frame(x_obs,p_obs,"1970s observed","observed","1970s","bezier",n_obs),
        _temporal_plot_frame(temporal_x,q0,"1970s 3-piece Bezier","initial_fit","1970s","bezier"),
        _temporal_plot_frame(recent_x_obs,recent_q_obs,"2002 observed","observed","2002","bezier",recent_n_obs),
        _temporal_plot_frame(temporal_x,q_bh,"BH: Bezier -> heavy","temporal_fit","2002","bezier"),
        _temporal_plot_frame(temporal_x,q_bd,"BD: Bezier -> diffusion","temporal_fit","2002","bezier"),
    ])
    plt.figure(figsize=(8.5,6.5),dpi=150)
    _plot_half_scatter(x_obs,p_obs,s=28,alpha=.55,label="1970s observed")
    _plot_half_line(temporal_x,q0,linewidth=2.2,label="1970s 3-piece Bezier")
    _plot_half_scatter(recent_x_obs,recent_q_obs,s=30,alpha=.65,label="2002 observed")
    _plot_half_line(temporal_x,q_bh,linewidth=2.3,label="BH: Bezier -> heavy")
    _plot_half_line(temporal_x,q_bd,linewidth=2.1,linestyle="--",label="BD: Bezier -> diffusion")
    _finish_half_cline_axes(); plt.legend(fontsize=9); plt.tight_layout()
    plt.savefig("temporal_gpd_fit.png",dpi=300,bbox_inches="tight")
    if SHOW_PLOT: plt.show()
    else: plt.close()
else:
    ews,eh,ellh,ehr,en,elln,enr,p0h,p0d,egll,engll=fit_early_equilibrium()
    q0h=carbonaria_pheno_prob_from_allele_np(p0h); q0d=carbonaria_pheno_prob_from_allele_np(p0d)

    plt.figure(figsize=(8.5,6.5),dpi=150)
    _plot_half_scatter(x_obs,p_obs,s=28,alpha=.60,label="1970s observed")
    _plot_half_line(ews.xs,q0h,linewidth=2.3,label=f"1970s heavy fit (LL={ellh:.2f})")
    _plot_half_line(ews.xs,q0d,linewidth=2.1,linestyle="--",label=f"1970s diffusion fit (LL={elln:.2f})")
    _finish_half_cline_axes(); plt.legend(); plt.tight_layout()
    plt.savefig("temporal_initial_cline_comparison.png",dpi=300,bbox_inches="tight")
    if SHOW_PLOT: plt.show()
    else: plt.close()

    # GIVEN the heavy historical equilibrium cline, directly compare heavy vs
    # diffusion forward dynamics. HH and HD have exactly the same p(x,0).
    ws_h=TemporalGPDWorkspace(ews.xs,p0h)
    hs,nds=evaluate_temporal_shared_grid(temporal_candidates,ws_h,True,True)
    hh,hhll,hhr=polish_temporal_heavy(ws_h,hs,"H/H")
    hd,hdll,hdr=polish_temporal_null(ws_h,nds,"H/D")

    # DD is retained as a separate scenario. Its p(x,0) is the independently
    # inferred diffusion equilibrium cline, so it is NOT mixed into the HH-vs-HD
    # conditional AIC competition.
    ws_d=TemporalGPDWorkspace(ews.xs,p0d)
    _,dds=evaluate_temporal_shared_grid(temporal_candidates,ws_d,False,True)
    dd,ddll,ddr=polish_temporal_null(ws_d,dds,"D/D")

    k_h=len(TEMP_HEAVY_NAMES); k_d=len(TEMP_NULL_NAMES)
    group_h="Same fitted HEAVY historical cline"
    comparison_rows.extend([
        {"model":"HH","initial_cline":"heavy equilibrium","recent":"heavy","recent_logLik":float(hhll),"k_temporal":k_h,"AIC":aic(hhll,k_h),"comparison_group":group_h,"directly_comparable_same_p0":True},
        {"model":"HD","initial_cline":"heavy equilibrium","recent":"diffusion","recent_logLik":float(hdll),"k_temporal":k_d,"AIC":aic(hdll,k_d),"comparison_group":group_h,"directly_comparable_same_p0":True},
        {"model":"DD","initial_cline":"diffusion equilibrium","recent":"diffusion","recent_logLik":float(ddll),"k_temporal":k_d,"AIC":aic(ddll,k_d),"comparison_group":"Separate diffusion-initial-cline scenario","directly_comparable_same_p0":False},
    ])
    _add_conditional_aic_group(comparison_rows,group_h)
    _add_conditional_aic_group(comparison_rows,"Separate diffusion-initial-cline scenario")

    cdf=pd.DataFrame(comparison_rows)
    print("\n=== CONDITIONAL TEMPORAL AIC: given the fitted HEAVY historical cline ===")
    print("This is the direct dispersal test: HH vs HD have the SAME p(x,0).")
    sub=cdf[cdf["comparison_group"]==group_h].sort_values("AIC")
    print(sub[["model","recent_logLik","k_temporal","AIC","delta_AIC","AIC_weight"]].to_string(index=False,float_format=lambda x:f"{x:.4f}"))
    winner=sub.iloc[0]["model"]
    print(f"Best subsequent-dispersal model conditional on the heavy historical cline: {winner}")

    print("\n=== DD: separate diffusion-historical-cline scenario ===")
    print("DD starts from a DIFFERENT inferred p(x,0), so it is reported but not mixed into the HH-vs-HD conditional AIC test.")
    ddrow=cdf[cdf["model"]=="DD"]
    print(ddrow[["model","recent_logLik","k_temporal","AIC"]].to_string(index=False,float_format=lambda x:f"{x:.4f}"))

    comparison_rows=cdf.to_dict("records")
    late_parameter_rows.append(_temporal_parameter_row("HH","heavy equilibrium historical cline","heavy",hh,hhll))
    late_parameter_rows.append(_temporal_parameter_row("HD","heavy equilibrium historical cline","diffusion",hd,hdll))
    late_parameter_rows.append(_temporal_parameter_row("DD","diffusion equilibrium historical cline","diffusion",dd,ddll))

    qhh=carbonaria_pheno_prob_from_allele_np(ws_h.evolve_heavy_full(hh))
    qhd=carbonaria_pheno_prob_from_allele_np(ws_h.evolve_null_full(hd))
    qdd=carbonaria_pheno_prob_from_allele_np(ws_d.evolve_null_full(dd))
    temporal_plot_frames.extend([
        _temporal_plot_frame(x_obs,p_obs,"1970s observed","observed","1970s","equilibrium",n_obs),
        _temporal_plot_frame(ews.xs,q0h,"1970s heavy fit","initial_fit","1970s","equilibrium"),
        _temporal_plot_frame(ews.xs,q0d,"1970s diffusion fit","initial_fit","1970s","equilibrium"),
        _temporal_plot_frame(recent_x_obs,recent_q_obs,"2002 observed","observed","2002","equilibrium",recent_n_obs),
        _temporal_plot_frame(ews.xs,qhh,"HH","temporal_fit","2002","equilibrium"),
        _temporal_plot_frame(ews.xs,qhd,"HD","temporal_fit","2002","equilibrium"),
        _temporal_plot_frame(ews.xs,qdd,"DD","temporal_fit","2002","equilibrium"),
    ])
    plt.figure(figsize=(8.5,6.5),dpi=150)
    _plot_half_scatter(x_obs,p_obs,s=24,alpha=.45,label="1970s observed")
    _plot_half_line(ews.xs,q0h,linewidth=1.8,alpha=.75,label="1970s heavy fit")
    _plot_half_line(ews.xs,q0d,linewidth=1.8,linestyle=":",alpha=.75,label="1970s diffusion fit")
    _plot_half_scatter(recent_x_obs,recent_q_obs,s=30,alpha=.65,label="2002 observed")
    _plot_half_line(ews.xs,qhh,linewidth=2.3,label="HH")
    _plot_half_line(ews.xs,qhd,linewidth=2.1,linestyle="--",label="HD")
    _plot_half_line(ews.xs,qdd,linewidth=2.1,linestyle="-.",label="DD")
    _finish_half_cline_axes(); plt.legend(fontsize=9); plt.tight_layout()
    plt.savefig("temporal_gpd_fit.png",dpi=300,bbox_inches="tight")
    if SHOW_PLOT: plt.show()
    else: plt.close()

# Compact outputs only; no rendered table PNGs.
comparison_df=pd.DataFrame(comparison_rows)
comparison_df.to_csv("temporal_model_comparison.csv",index=False)

late_parameter_df=pd.DataFrame(late_parameter_rows)
# Bring the model-comparison diagnostics into the same easy-to-read parameter table.
if not comparison_df.empty:
    diag_cols=[c for c in ["model","comparison_group","directly_comparable_same_p0","delta_AIC","AIC_weight"] if c in comparison_df.columns]
    diag=comparison_df[diag_cols].rename(columns={"model":"scenario"})
    late_parameter_df=late_parameter_df.merge(diag,on="scenario",how="left")
late_parameter_df.to_csv("temporal_late_fitted_parameters.csv",index=False)

if not temporal_plot_frames:
    raise RuntimeError("No temporal cline series were generated for export.")
temporal_plot_df=pd.concat(temporal_plot_frames,ignore_index=True)
temporal_plot_df.to_csv(TEMPORAL_CLINES_FILE,index=False)
print("\n=== LATE-GENERATION FITTED PARAMETER SUMMARY ===")
print(late_parameter_df.to_string(index=False,float_format=lambda x:f"{x:.6g}"))

print("\nSaved: temporal_model_comparison.csv")
print("Saved: temporal_late_fitted_parameters.csv")
print(f"Saved: {TEMPORAL_CLINES_FILE}")
print("Saved: temporal_gpd_fit.png")
