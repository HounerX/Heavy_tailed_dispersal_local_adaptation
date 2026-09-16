# -*- coding: utf-8 -*-
# GPD SOURCE-DESTINATION IMPLEMENTATION & FAST PARALLEL INFERENCE
# ==============================================================================

import os

# Keep each worker single-threaded internally.  Parallelism is controlled by
# ProcessPoolExecutor below, so this avoids BLAS/OpenMP oversubscription when
# many solver workers are active at once.
for _thread_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_thread_var, "1")

import re
import time
import math
import platform
import multiprocessing as mp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.integrate import quad
from scipy.optimize import minimize_scalar, minimize, brentq
from scipy.special import gamma, gammainc, gammaincc, gammaln
from scipy.stats import chi2
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

try:
    from scipy.stats import qmc
    HAS_QMC = True
except Exception:
    HAS_QMC = False




# ==============================================================================
# 0. CONFIGURATION: TARGET / NORMAL FILES AND GROUPED GRID SETUP
# ==============================================================================
# Put every target cline CSV you want to analyze here.  Files may have different
# b, s1, and s2 values.  The script groups targets by the parsed b/s values and
# builds one shared inference grid per group.
target_csv_files = [
    "./additive_step/thecline_dexp_c0.20_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
    "./additive_step/thecline_dexp_c0.22_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
    "./additive_step/thecline_dexp_c0.24_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
    "./additive_step/thecline_dexp_c0.26_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
    "./additive_step/thecline_dexp_c0.28_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
    "./additive_step/thecline_dexp_c0.30_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
    "./additive_step/thecline_dexp_c0.32_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
    "./additive_step/thecline_dexp_c0.34_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
    "./additive_step/thecline_dexp_c0.36_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
    "./additive_step/thecline_dexp_c0.38_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
    "./additive_step/thecline_dexp_c0.40_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
    "./additive_step/thecline_dexp_c0.42_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
    "./additive_step/thecline_dexp_c0.44_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
    "./additive_step/thecline_dexp_c0.46_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
    "./additive_step/thecline_dexp_c0.48_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
    "./additive_step/thecline_dexp_c0.50_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
    "./additive_step/thecline_dexp_c1.00_1_b40_patch_s1_0.100_s2_-0.100_cline.csv",
]




# Optional.  Leave empty to infer the matching normal file for each target by
# replacing the c-value in the target filename with c2.  If inference fails, the
# legacy normal_csv_file below is used as a fallback.
normal_csv_files = []
normal_csv_file = "./thecline_dexp_c2_1_b40_patch_s1_0.100_s2_-0.100_cline.csv"

# Backward-compatible alias for old single-target logic.
target_csv_file = target_csv_files[0]

SELECTION_TYPE = "asym_step"
DOMINANCE_MODE = "additive"

USE_ORIGINAL_FY = False

# User-facing output control.  Keep all inference, logging, CSV output, and
# solver math unchanged, but suppress PDF/interactive plot output when False.
OUTPUT_PLOTS = False


def _parse_float_tag(filename_only, tag):
    match = re.search(rf'{tag}_?([+-]?[0-9]+(?:\.[0-9]+)?)', filename_only)
    if not match:
        return None
    return float(match.group(1))


def infer_normal_file_for_target(csv_file):
    """Infer the matching c=2 normal CSV filename for a target, if present."""
    directory = os.path.dirname(csv_file)
    base = os.path.basename(csv_file)
    inferred_base = re.sub(r'_c[0-9]+(?:\.[0-9]+)?_', '_c2_', base, count=1)
    inferred_path = os.path.join(directory, inferred_base) if directory else inferred_base
    return inferred_path


def parse_target_file_metadata(csv_file, normal_file_override=None):
    """
    Parse kernel, c, b, s1, s2, and output labels from a cline CSV filename.

    The model code uses positive magnitudes S_INNER and S_OUTER, with the outer
    region treated as negative selection through get_selection_vec().  Therefore
    a filename such as s2_-0.100 is parsed as S_OUTER=0.100.
    """
    filename_only = os.path.basename(csv_file).lower()

    kernel = "dweibull" if "dweibull" in filename_only else "dexp"

    b_match = re.search(r'b([0-9]+(?:\.[0-9]+)?)', filename_only)
    if b_match:
        b_val = float(b_match.group(1))
    else:
        raise ValueError(f"Could not parse patch size (b) from filename: {csv_file}")

    c_match = re.search(r'c([0-9]+(?:\.[0-9]+)?)', filename_only)
    if c_match:
        c_code = "c" + c_match.group(1)
        c_val = float(c_match.group(1))
    else:
        c_code = "c2"
        c_val = 2.0

    s1_raw = _parse_float_tag(filename_only, "s1")
    s2_raw = _parse_float_tag(filename_only, "s2")
    if s1_raw is None:
        raise ValueError(f"Could not parse s1 from filename: {csv_file}")
    if s2_raw is None:
        raise ValueError(f"Could not parse s2 from filename: {csv_file}")

    s_inner = abs(float(s1_raw))
    s_outer = abs(float(s2_raw))

    if normal_file_override is not None:
        normal_file = normal_file_override
    else:
        inferred_normal = infer_normal_file_for_target(csv_file)
        normal_file = inferred_normal if os.path.exists(inferred_normal) else normal_csv_file

    kernel_label = "Weibull" if kernel == "dweibull" else "Stretched exponential"
    target_fatness_label = f"{kernel_label} (c={c_val})"
    base_name = os.path.splitext(os.path.basename(csv_file))[0]

    group_key = (
        round(b_val, 12),
        round(s_inner, 12),
        round(s_outer, 12),
        SELECTION_TYPE,
        DOMINANCE_MODE,
    )

    return {
        "csv_file": csv_file,
        "normal_csv_file": normal_file,
        "filename_only": filename_only,
        "kernel": kernel,
        "b_val": b_val,
        "s1_raw": float(s1_raw),
        "s2_raw": float(s2_raw),
        "s_inner": s_inner,
        "s_outer": s_outer,
        "c_code": c_code,
        "c_val": c_val,
        "kernel_label": kernel_label,
        "target_fatness_label": target_fatness_label,
        "base_name": base_name,
        "group_key": group_key,
        "group_label": f"b{b_val:g}_s1{s_inner:g}_s2{s_outer:g}",
    }


def build_target_metadata():
    if len(target_csv_files) == 0:
        raise ValueError("target_csv_files is empty. Add at least one target CSV file.")

    if len(normal_csv_files) not in (0, len(target_csv_files)):
        raise ValueError(
            "normal_csv_files must either be empty or have exactly the same length as target_csv_files."
        )

    metas = []
    for i, csv_file in enumerate(target_csv_files):
        normal_override = normal_csv_files[i] if len(normal_csv_files) else None
        metas.append(parse_target_file_metadata(csv_file, normal_override))
    return metas


TARGET_METADATA = build_target_metadata()
TARGET_METADATA_1 = TARGET_METADATA[0]

# Initial global context.  These are reset before every b/s group by
# set_group_context(), so all solver, plotting, GPU, and CPU-worker globals point
# at the active group without changing the underlying math.
filename_only = TARGET_METADATA_1["filename_only"]
KERNEL = TARGET_METADATA_1["kernel"]
B_VAL = TARGET_METADATA_1["b_val"]
C_CODE = TARGET_METADATA_1["c_code"]
C_VAL = TARGET_METADATA_1["c_val"]
s1 = TARGET_METADATA_1["s_inner"]
s2 = TARGET_METADATA_1["s_outer"]
S_INNER = s1
S_OUTER = s2
kernel_label = TARGET_METADATA_1["kernel_label"]
target_fatness_label = TARGET_METADATA_1["target_fatness_label"]
normal_fatness_label = "Normal"


def get_current_group_context():
    return {
        "B_VAL": float(B_VAL),
        "S_INNER": float(S_INNER),
        "S_OUTER": float(S_OUTER),
        "s1": float(S_INNER),
        "s2": float(S_OUTER),
        "KERNEL": KERNEL,
        "C_CODE": C_CODE,
        "C_VAL": float(C_VAL),
        "target_fatness_label": target_fatness_label,
    }


def set_group_context(group_context, quiet=False):
    """Set all group-dependent globals before forward curves, grid precompute, or polishing."""
    global B_VAL, S_INNER, S_OUTER, s1, s2, KERNEL, C_CODE, C_VAL
    global target_fatness_label, kernel_label, _SOURCE_PROFILES_CACHE

    B_VAL = float(group_context["B_VAL"])
    S_INNER = float(group_context["S_INNER"])
    S_OUTER = float(group_context["S_OUTER"])
    s1 = S_INNER
    s2 = S_OUTER
    KERNEL = group_context.get("KERNEL", KERNEL)
    C_CODE = group_context.get("C_CODE", C_CODE)
    C_VAL = float(group_context.get("C_VAL", C_VAL))
    target_fatness_label = group_context.get("target_fatness_label", target_fatness_label)
    kernel_label = "Weibull" if KERNEL == "dweibull" else "Stretched exponential"

    # Critical: the source profile cache depends on b/s/selection.
    _SOURCE_PROFILES_CACHE = None

    if not quiet:
        print("\n----------------------------------------------------")
        print("ACTIVE B/S GROUP CONTEXT")
        print("----------------------------------------------------")
        print(f"B_VAL:   {B_VAL}")
        print(f"S_INNER: {S_INNER}")
        print(f"S_OUTER: {S_OUTER}")
        print(f"KERNEL reference for defaults: {KERNEL}")
        print("Source-profile cache reset for this group.")
        print("----------------------------------------------------")


def set_group_context_from_metadata(target_meta, quiet=False):
    set_group_context(
        {
            "B_VAL": target_meta["b_val"],
            "S_INNER": target_meta["s_inner"],
            "S_OUTER": target_meta["s_outer"],
            "KERNEL": target_meta["kernel"],
            "C_CODE": target_meta["c_code"],
            "C_VAL": target_meta["c_val"],
            "target_fatness_label": target_meta["target_fatness_label"],
        },
        quiet=quiet,
    )


def _worker_init_group_context(group_context):
    """Initializer used by process workers on fork/spawn platforms."""
    if group_context is not None:
        set_group_context(group_context, quiet=True)


def group_targets_by_b_and_s(target_metadata):
    grouped = {}
    order = []
    for meta in target_metadata:
        key = meta["group_key"]
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(meta)
    return [(key, grouped[key]) for key in order]


def validate_inputs_and_print_header():
    for i, meta in enumerate(TARGET_METADATA, start=1):
        if not os.path.exists(meta["csv_file"]):
            raise FileNotFoundError(f"Cannot find target file {i}: {meta['csv_file']}")
        if not os.path.exists(meta["normal_csv_file"]):
            raise FileNotFoundError(
                f"Cannot find normal file for target {i}: {meta['normal_csv_file']}\n"
                "Either add the matching c=2 file, set normal_csv_files explicitly, "
                "or update normal_csv_file fallback."
            )

    grouped = group_targets_by_b_and_s(TARGET_METADATA)

    print("====================================================")
    print("GROUPED TARGET FILES")
    print("====================================================")
    print(f"Target file count: {len(TARGET_METADATA)}")
    print(f"B/S group count:   {len(grouped)}")
    print(f" - DOMINANCE_MODE:  {DOMINANCE_MODE}")
    print(f" - SELECTION_TYPE:  {SELECTION_TYPE}")

    mode_str = "SSS approximation Exact M_L" if USE_ORIGINAL_FY else "SSS approximation Approximate M_L"
    print(f" - MODE:            {mode_str}")

    for group_idx, (_, group_metas) in enumerate(grouped, start=1):
        g0 = group_metas[0]
        print("----------------------------------------------------")
        print(
            f"Group {group_idx}: b={g0['b_val']}, "
            f"S_INNER={g0['s_inner']}, S_OUTER={g0['s_outer']}, files={len(group_metas)}"
        )
        for j, meta in enumerate(group_metas, start=1):
            print(f"  Target {j}: '{meta['csv_file']}'")
            print(f"    Normal: '{meta['normal_csv_file']}'")
            print(f"    Kernel: {meta['kernel']} | {meta['c_code']} (Val: {meta['c_val']})")
    print("====================================================\n")


domain_bound = 150
dx = 0.1
xs = np.arange(-domain_bound, domain_bound + dx, dx)
N = len(xs)

rel_tol = np.finfo(float).eps ** 0.10

# Numerical guards added for the continuous shifted-GPD xi -> 0 / zero-tail limit.
# These do not change the grid, optimizer settings, sampling settings, or solvers.
MIN_SCALE = 1e-12
XI_LIMIT_EPS = 1e-7
LOG_UNDERFLOW = -745.0
LOG_OVERFLOW_GUARD = 50.0

RENORMALIZE_GPD_TAIL_MASS = True
TAIL_EPS = 1e-10

# ==============================================================================
# 1. MATH HELPERS & SSS SOLVER
# ==============================================================================
def double_exponential_1(x, c, alpha, moment, kernel_type=KERNEL):
    moment_x = x**moment
    if kernel_type == "dweibull":
        x_abs = np.abs(x) + 1e-12
        inner = x_abs / alpha
        dens = (c / alpha) * (inner**(c - 1)) * np.exp(-(inner**c)) / 2
        return moment_x * dens
    else:
        dens = (c / (2 * alpha * gamma(1 / c))) * np.exp(-np.abs(x / alpha)**c)
        return moment_x * dens

def kernel_density(x, c, alpha, kernel_type=KERNEL):
    return double_exponential_1(x, c, alpha, 0, kernel_type)

def solve_alpha_unit_variance(c, kernel_type=KERNEL):
    if kernel_type == "dweibull":
        return 1 / np.sqrt(gamma(1 + 2 / c))
    else:
        return np.sqrt(gamma(1 / c) / gamma(3 / c))

def get_mass_analytic(L, R, c, alpha, kernel_type=KERNEL):
    if kernel_type == "dweibull":
        def cdf_sym(x):
            ax = np.abs(x)
            tail_term = np.exp(-(ax / alpha)**c)
            return np.where(x >= 0, 1 - 0.5 * tail_term, 0.5 * tail_term)
        return cdf_sym(R) - cdf_sym(L)
    else:
        cdf_R = 0.5 + 0.5 * np.sign(R) * gammainc(1 / c, np.abs(R / alpha)**c)
        cdf_L = 0.5 + 0.5 * np.sign(L) * gammainc(1 / c, np.abs(L / alpha)**c)
        return cdf_R - cdf_L


def kernel_log_density(x, c, alpha, kernel_type=KERNEL):
    """
    Log parent density, matching the R implementation.

    This is used for GPD parameter determination at the cutoff gamma without
    losing precision in light-tail / near-Gaussian edge cases.
    """
    ax = np.maximum(np.abs(x), MIN_SCALE)
    c = float(c)
    alpha = float(alpha)

    if kernel_type == "dweibull":
        return (
            np.log(c)
            - np.log(2.0)
            - np.log(alpha)
            + (c - 1.0) * (np.log(ax) - np.log(alpha))
            - (ax / alpha) ** c
        )

    return (
        np.log(c)
        - np.log(2.0)
        - np.log(alpha)
        - gammaln(1.0 / c)
        - (ax / alpha) ** c
    )


def kernel_cdf(x, c, alpha, kernel_type=KERNEL):
    """Symmetric parent-kernel CDF, matching the R code."""
    x = np.asarray(x, dtype=float)

    if kernel_type == "dweibull":
        ax = np.abs(x)
        tail_term = np.exp(-((ax / alpha) ** c))
        return np.where(x >= 0.0, 1.0 - 0.5 * tail_term, 0.5 * tail_term)

    return 0.5 + 0.5 * np.sign(x) * gammainc(1.0 / c, np.abs(x / alpha) ** c)


def kernel_interval_mass(a, b, c, alpha, kernel_type=KERNEL):
    """Mass of the parent kernel on [a,b]. Invalid/reversed intervals have zero mass."""
    a_arr = np.asarray(a, dtype=float)
    b_arr = np.asarray(b, dtype=float)
    out = kernel_cdf(b_arr, c, alpha, kernel_type) - kernel_cdf(a_arr, c, alpha, kernel_type)
    out = np.where(np.isfinite(a_arr) & np.isfinite(b_arr) & (b_arr > a_arr), out, 0.0)
    return np.maximum(out, 0.0)


def global_abs_moment(c, alpha, moment, kernel_type=KERNEL):
    """Closed-form E|X|^moment for the unit-variance parent kernel."""
    c = float(c)
    alpha = float(alpha)
    moment = float(moment)

    if kernel_type == "dweibull":
        return float(alpha ** moment * gamma(1.0 + moment / c))

    return float(alpha ** moment * gamma((moment + 1.0) / c) / gamma(1.0 / c))


def trunc_abs_moment(gamma_b, c, alpha, moment, kernel_type=KERNEL):
    """
    Closed-form E[|X|^moment 1{|X| <= gamma_b}].

    This replaces numerical quadrature for the cutoff and expected parameters,
    matching the R code's incomplete-gamma implementation.
    """
    gamma_b = float(gamma_b)
    if not np.isfinite(gamma_b):
        return global_abs_moment(c, alpha, moment, kernel_type)
    if gamma_b <= 0.0:
        return 0.0

    c = float(c)
    alpha = float(alpha)
    moment = float(moment)
    u = (gamma_b / alpha) ** c

    if kernel_type == "dweibull":
        shape = 1.0 + moment / c
        return float(alpha ** moment * gamma(shape) * gammainc(shape, u))

    shape = (moment + 1.0) / c
    return float(alpha ** moment * gamma(shape) / gamma(1.0 / c) * gammainc(shape, u))


def tail_mass_closed(gamma_b, c, alpha, kernel_type=KERNEL):
    """Closed-form two-sided tail mass P(|X| > gamma_b)."""
    gamma_b = float(gamma_b)
    if not np.isfinite(gamma_b):
        return 0.0
    if gamma_b <= 0.0:
        return 1.0

    u = (gamma_b / alpha) ** c
    if kernel_type == "dweibull":
        return float(np.exp(-u))

    return float(gammaincc(1.0 / c, u))


def find_gamma_cutoff(c_param, alpha_val, kernel_type=KERNEL):
    """
    R-equivalent gamma cutoff.

    gamma is defined by E[X^4 1{|X| <= gamma}] = 3.  If the global fourth
    moment is <= 3, there is no finite cutoff; this is the local Gaussian
    edge case and gamma is set to Inf.
    """
    global_m4 = global_abs_moment(c_param, alpha_val, 4, kernel_type)

    if (not np.isfinite(global_m4)) or global_m4 <= 3.0 + 1e-10:
        return np.inf

    def froot(g):
        return trunc_abs_moment(g, c_param, alpha_val, 4, kernel_type) - 3.0

    lo = 0.0
    hi = max(float(alpha_val), 1e-8)

    while froot(hi) < 0.0 and hi < 1e8:
        hi *= 2.0

    if hi >= 1e8 or (not np.isfinite(hi)):
        print("WARNING: Could not bracket gamma cutoff; using Gaussian/local fallback.")
        return np.inf

    return float(brentq(froot, lo, hi, xtol=1e-10, rtol=1e-10, maxiter=200))


def get_selection_vec(grid_x, s_in, s_out, b_val, type):
    if type == "linear":
        if b_val <= 0:
            return np.full_like(grid_x, -s_out)
        raw_s = s_in * (1 - np.abs(grid_x) / b_val)
        return np.maximum(raw_s, -s_out)
    else:
        return np.where(np.abs(grid_x) <= b_val, s_in, -s_out)

def selection_reaction_term(p, s_val):
    if DOMINANCE_MODE == "dominant":
        return (s_val * p * (1 - p)**2) / (1 + s_val * (2 * p - p**2))
    else:
        return s_val * p * (1 - p)

def compute_tail_moments(c_param, alpha_val, gamma_b, kernel_type=KERNEL):
    """
    Closed-form local/tail moments, matching the R implementation.

    For the Gaussian/local edge case gamma_b=Inf, the model has no long-distance
    tail: sigma_star_sq=1, m_tail=0, ell_tail_sq=0.
    """
    if not np.isfinite(gamma_b):
        return {
            'sigma_star_sq': 1.0,
            'm_tail': 0.0,
            'ell_tail_sq': 0.0,
            'gaussian_fallback': True
        }

    sigma_star_sq_val = trunc_abs_moment(
        gamma_b=gamma_b,
        c=c_param,
        alpha=alpha_val,
        moment=2,
        kernel_type=kernel_type
    )

    m_tail = tail_mass_closed(gamma_b, c_param, alpha_val, kernel_type)
    sigma_tail_sq_val = max(0.0, 1.0 - sigma_star_sq_val)
    ell_tail_sq = (sigma_tail_sq_val / (2.0 * m_tail)) if m_tail > TAIL_EPS else 0.0

    return {
        'sigma_star_sq': float(sigma_star_sq_val),
        'm_tail': float(m_tail),
        'ell_tail_sq': float(ell_tail_sq),
        'gaussian_fallback': bool(m_tail <= TAIL_EPS)
    }

def exp_log_or_zero(log_value):
    """Return exp(log_value), with exact zero below the float64 range."""
    log_value = float(log_value)
    if log_value < LOG_UNDERFLOW:
        return 0.0
    return float(np.exp(log_value))


def log_regularized_upper_gamma(a, x):
    """
    Stable log Q(a, x).

    This prevents gammaincc(a, x) underflow from turning a finite tail-ratio
    calculation into nan at the normal/zero-tail numerical boundary.
    """
    x = max(float(x), MIN_SCALE)
    q = float(gammaincc(a, x))
    if np.isfinite(q) and q > 0.0:
        return float(np.log(q))

    # Leading asymptotic log Q(a,x) for large x.
    return float(-x + (a - 1.0) * np.log(x) - gammaln(a))


def log_upper_gamma(a, x):
    return float(gammaln(a) + log_regularized_upper_gamma(a, x))


def log_tail_mass_two_sided(c_param, alpha_val, kernel_type, gamma_b):
    """Stable log two-sided tail mass P(|X| > gamma_b)."""
    if not np.isfinite(gamma_b):
        return -np.inf

    u = (float(gamma_b) / float(alpha_val)) ** float(c_param)

    if kernel_type == "dweibull":
        return float(-u)

    return log_regularized_upper_gamma(1.0 / c_param, u)


def log_kernel_density_positive(x, c_param, alpha_val, kernel_type):
    """Stable log parent density for x > 0."""
    return float(kernel_log_density(max(float(x), MIN_SCALE), c_param, alpha_val, kernel_type))


def compute_gpd_params(c_param, alpha_val, gamma_b, m_tail, kernel_type=KERNEL):
    """
    R-equivalent shifted-GPD tail fit.

    sigma_tilde = m_tail / (2 f(gamma)).
    xi          = 1 - sigma_tilde / E[X - gamma | X > gamma].

    Unlike the earlier Python version, this does not force xi to be nonnegative;
    the R formula can produce small negative xi for light-tailed cases.
    """
    c_param = float(c_param)
    alpha_val = float(alpha_val)
    gamma_b = float(gamma_b)
    m_tail = float(m_tail)

    if (not np.isfinite(gamma_b)) or (not np.isfinite(m_tail)) or m_tail <= TAIL_EPS:
        return {
            'm_tail': 0.0,
            'sigma_tilde': 0.0,
            'xi': 0.0,
            'mu1': 0.0,
            'log_m_tail': -np.inf,
            'valid': False
        }

    u = (gamma_b / alpha_val) ** c_param

    log_mtail = log_tail_mass_two_sided(c_param, alpha_val, kernel_type, gamma_b)
    if not np.isfinite(log_mtail):
        return {
            'm_tail': 0.0,
            'sigma_tilde': 0.0,
            'xi': 0.0,
            'mu1': 0.0,
            'log_m_tail': log_mtail,
            'valid': False
        }

    m_tail_stable = exp_log_or_zero(log_mtail)
    log_f_gamma = log_kernel_density_positive(gamma_b, c_param, alpha_val, kernel_type)

    if not np.isfinite(log_f_gamma):
        return {
            'm_tail': float(m_tail_stable),
            'sigma_tilde': 0.0,
            'xi': 0.0,
            'mu1': 0.0,
            'log_m_tail': float(log_mtail),
            'valid': False
        }

    log_sigma_tilde = log_mtail - np.log(2.0) - log_f_gamma
    sigma_tilde = float(np.exp(np.clip(log_sigma_tilde, np.log(MIN_SCALE), np.log(1e300))))

    try:
        if kernel_type == "dweibull":
            # E[X | X > gamma] = alpha * Gamma(1 + 1/c) * Q(1 + 1/c, u) / m_tail
            log_EX_tail = (
                np.log(alpha_val)
                + gammaln(1.0 + 1.0 / c_param)
                + log_regularized_upper_gamma(1.0 + 1.0 / c_param, u)
                - log_mtail
            )
        else:
            # E[X | X > gamma] = alpha * Gamma(2/c)/Gamma(1/c) * Q(2/c,u) / m_tail
            log_EX_tail = (
                np.log(alpha_val)
                + gammaln(2.0 / c_param)
                - gammaln(1.0 / c_param)
                + log_regularized_upper_gamma(2.0 / c_param, u)
                - log_mtail
            )

        EX_tail = float(np.exp(np.clip(log_EX_tail, -700.0, 700.0)))
        mu1_exact = EX_tail - gamma_b
    except Exception:
        mu1_exact = np.nan

    if (
        (not np.isfinite(mu1_exact)) or mu1_exact <= 0.0
        or (not np.isfinite(sigma_tilde)) or sigma_tilde <= 0.0
    ):
        return {
            'm_tail': float(m_tail_stable),
            'sigma_tilde': float(sigma_tilde) if np.isfinite(sigma_tilde) else 0.0,
            'xi': 0.0,
            'mu1': float(mu1_exact) if np.isfinite(mu1_exact) else 0.0,
            'log_m_tail': float(log_mtail),
            'valid': False
        }

    xi_val = float(1.0 - sigma_tilde / mu1_exact)

    return {
        'm_tail': float(m_tail_stable),
        'sigma_tilde': float(sigma_tilde),
        'xi': float(xi_val),
        'mu1': float(mu1_exact),
        'log_m_tail': float(log_mtail),
        'valid': bool(np.isfinite(xi_val))
    }


def gpd_excess_logpdf(z, xi_val, sigma_tilde):
    """Log density of the GPD excess distribution, including negative xi support."""
    z = np.maximum(np.asarray(z, dtype=float), 0.0)
    xi = float(xi_val)
    sigma = max(float(sigma_tilde), MIN_SCALE)

    if abs(xi) <= XI_LIMIT_EPS:
        log_pdf = -np.log(sigma) - z / sigma
    else:
        base = 1.0 + xi * z / sigma
        log_pdf = np.full_like(z, -np.inf, dtype=float)
        valid = base > 0.0
        log_pdf[valid] = -np.log(sigma) - (1.0 / xi + 1.0) * np.log(base[valid])

    return np.clip(log_pdf, LOG_UNDERFLOW, LOG_OVERFLOW_GUARD)

def make_gpd_positive_kernel(m_tail, sigma_tilde, xi_val, gamma_b, dx, N):
    """
    Fast discretized positive-side shifted-GPD tail kernel.

    This is the inference-time source construction used by the original Python
    pipeline: build a one-sided tail kernel on the solver grid, renormalize its
    discrete two-sided mass to m_tail, then use FFT convolution against w_P.
    It now supports xi < 0 correctly by assigning zero density beyond the finite
    GPD endpoint.
    """
    dist_vec = np.arange(N) * dx
    mask_vec = dist_vec > gamma_b
    k_pos = np.zeros(N, dtype=float)

    m_tail = max(float(m_tail), 0.0)
    sigma_tilde = max(float(sigma_tilde), MIN_SCALE)
    xi_val = float(xi_val)
    gamma_b = float(gamma_b)

    if (
        np.isfinite(m_tail)
        and np.isfinite(sigma_tilde)
        and np.isfinite(xi_val)
        and np.isfinite(gamma_b)
        and m_tail > 0.0
        and -1.0 < xi_val < 0.5
    ):
        d = dist_vec[mask_vec]
        if len(d) > 0:
            z = d - gamma_b

            if xi_val < -XI_LIMIT_EPS:
                # Negative xi has finite support: 0 <= z < -sigma/xi.
                support_mask = z < (-sigma_tilde / xi_val)
            else:
                support_mask = np.ones_like(z, dtype=bool)

            if np.any(support_mask):
                log_pdf = gpd_excess_logpdf(z[support_mask], xi_val, sigma_tilde)
                tmp = np.zeros_like(z, dtype=float)
                tmp[support_mask] = np.exp(log_pdf)
                k_pos[mask_vec] = (m_tail / 2.0) * tmp * dx

    raw_grid_mass = 2.0 * np.sum(k_pos)
    if RENORMALIZE_GPD_TAIL_MASS and raw_grid_mass > MIN_SCALE and m_tail > 0.0:
        k_pos = k_pos * (m_tail / raw_grid_mass)

    return {'k_pos': k_pos, 'dist_vec': dist_vec, 'grid_mass': 2.0 * np.sum(k_pos)}

def make_original_positive_kernel(c_param, alpha_val, gamma_b, dx, N, kernel_type):
    dist_vec = np.arange(N) * dx
    mask_vec = dist_vec > gamma_b
    k_pos = np.zeros(N)

    d = dist_vec[mask_vec]
    if len(d) > 0:
        k_pos[mask_vec] = kernel_density(d, c_param, alpha_val, kernel_type) * dx

    raw_grid_mass = 2 * np.sum(k_pos)
    mass_local = get_mass_analytic(-gamma_b, gamma_b, c_param, alpha_val, kernel_type)
    m_tail = max(0.0, 1.0 - mass_local)

    if RENORMALIZE_GPD_TAIL_MASS and raw_grid_mass > 1e-12 and m_tail > 0:
        k_pos = k_pos * (m_tail / raw_grid_mass)

    return {'k_pos': k_pos, 'dist_vec': dist_vec, 'grid_mass': 2 * np.sum(k_pos)}


def gpd_excess_survival(z, sigma_tilde, xi_val):
    """Survival S(z)=P(Z>z) for GPD excess Z, including xi -> 0 and xi < 0."""
    z = np.maximum(np.asarray(z, dtype=float), 0.0)
    sigma = max(float(sigma_tilde), MIN_SCALE)
    xi = float(xi_val)

    if abs(xi) <= XI_LIMIT_EPS:
        return np.exp(-z / sigma)

    base = 1.0 + xi * z / sigma
    out = np.zeros_like(z, dtype=float)
    valid = base > 0.0
    out[valid] = base[valid] ** (-1.0 / xi)
    return np.clip(out, 0.0, 1.0)


def gpd_positive_interval_mass(a, b, m_tail, sigma_tilde, xi_val, gamma_b):
    """Mass of the positive GPD tail over [a,b]."""
    if (not np.isfinite(a)) or (not np.isfinite(b)) or b <= a:
        return 0.0

    A = max(float(a), float(gamma_b))
    B = float(b)
    if B <= A:
        return 0.0

    zA = A - float(gamma_b)
    zB = B - float(gamma_b)

    mass = (float(m_tail) / 2.0) * (
        float(gpd_excess_survival(zA, sigma_tilde, xi_val))
        - float(gpd_excess_survival(zB, sigma_tilde, xi_val))
    )
    return max(0.0, float(mass))


def gpd_interval_mass(a, b, m_tail, sigma_tilde, xi_val, gamma_b):
    """Two-sided symmetric GPD tail mass over [a,b]."""
    if (not np.isfinite(a)) or (not np.isfinite(b)) or b <= a:
        return 0.0

    gamma_b = float(gamma_b)
    mass_pos = 0.0
    mass_neg = 0.0

    if b > gamma_b:
        mass_pos = gpd_positive_interval_mass(
            a=max(a, gamma_b),
            b=b,
            m_tail=m_tail,
            sigma_tilde=sigma_tilde,
            xi_val=xi_val,
            gamma_b=gamma_b
        )

    if a < -gamma_b:
        neg_upper = min(b, -gamma_b)
        if neg_upper > a:
            mass_neg = gpd_positive_interval_mass(
                a=-neg_upper,
                b=-a,
                m_tail=m_tail,
                sigma_tilde=sigma_tilde,
                xi_val=xi_val,
                gamma_b=gamma_b
            )

    return float(mass_pos + mass_neg)


def compute_exact_ML_vec(grid_x, b_val, gamma_b, c_param, alpha_val, kernel_type=KERNEL):
    """
    Closed-form original-kernel M_L(x), matching the R implementation.

    M_L(x) is the mass of long-distance moves whose source is inside [-b,b]
    and whose jump length is outside [-gamma,gamma].
    """
    grid_x = np.asarray(grid_x, dtype=float)
    if not np.isfinite(gamma_b):
        return np.zeros_like(grid_x, dtype=float)

    out = np.zeros_like(grid_x, dtype=float)
    for i, x in enumerate(grid_x):
        Lx = min(float(b_val), float(x) - float(gamma_b))
        Rx = max(-float(b_val), float(x) + float(gamma_b))

        left_mass = 0.0
        right_mass = 0.0

        if Lx >= -float(b_val):
            left_mass = float(kernel_interval_mass(
                a=float(x) - Lx,
                b=float(x) + float(b_val),
                c=c_param,
                alpha=alpha_val,
                kernel_type=kernel_type
            ))

        if Rx <= float(b_val):
            right_mass = float(kernel_interval_mass(
                a=float(x) - float(b_val),
                b=float(x) - Rx,
                c=c_param,
                alpha=alpha_val,
                kernel_type=kernel_type
            ))

        out[i] = left_mass + right_mass

    return np.maximum(out, 0.0)


def compute_gpd_ML_vec(grid_x, b_val, gamma_b, m_tail, sigma_tilde, xi_val):
    """Closed-form GPD M_L(x), matching the R implementation."""
    grid_x = np.asarray(grid_x, dtype=float)

    if (
        (not np.isfinite(gamma_b))
        or (not np.isfinite(m_tail))
        or float(m_tail) <= TAIL_EPS
        or (not np.isfinite(sigma_tilde))
        or float(sigma_tilde) <= 0.0
        or (not np.isfinite(xi_val))
    ):
        return np.zeros_like(grid_x, dtype=float)

    out = np.zeros_like(grid_x, dtype=float)
    b_val = float(b_val)
    gamma_b = float(gamma_b)

    for i, x in enumerate(grid_x):
        x = float(x)
        Lx = min(b_val, x - gamma_b)
        Rx = max(-b_val, x + gamma_b)

        left_mass = 0.0
        right_mass = 0.0

        if Lx >= -b_val:
            left_mass = gpd_interval_mass(
                a=x - Lx,
                b=x + b_val,
                m_tail=m_tail,
                sigma_tilde=sigma_tilde,
                xi_val=xi_val,
                gamma_b=gamma_b
            )

        if Rx <= b_val:
            right_mass = gpd_interval_mass(
                a=x - b_val,
                b=x - Rx,
                m_tail=m_tail,
                sigma_tilde=sigma_tilde,
                xi_val=xi_val,
                gamma_b=gamma_b
            )

        out[i] = left_mass + right_mass

    return np.maximum(out, 0.0)


def compute_gpd_ell_tail_sq(gamma_b, sigma_tilde, xi_val, exact_fallback_ell_tail_sq=None):
    """
    Closed-form ell_tail_sq for the shifted GPD tail.

    If xi >= 0.5, the GPD second moment is infinite.  When an exact-kernel
    fallback is available, use it just like the R code; otherwise return nan so
    the caller can reject or explicitly fall back.
    """
    if (
        (not np.isfinite(gamma_b))
        or (not np.isfinite(sigma_tilde))
        or float(sigma_tilde) <= 0.0
        or (not np.isfinite(xi_val))
    ):
        return float(exact_fallback_ell_tail_sq) if exact_fallback_ell_tail_sq is not None else np.nan

    xi_val = float(xi_val)
    sigma_tilde = float(sigma_tilde)
    gamma_b = float(gamma_b)

    if xi_val >= 0.5:
        return float(exact_fallback_ell_tail_sq) if exact_fallback_ell_tail_sq is not None else np.nan

    EZ = sigma_tilde / (1.0 - xi_val)
    EZ2 = 2.0 * sigma_tilde**2 / ((1.0 - xi_val) * (1.0 - 2.0 * xi_val))
    EX2 = gamma_b**2 + 2.0 * gamma_b * EZ + EZ2
    return float(EX2 / 2.0)

def compute_proxy_tail_moments(kernel_info):
    proxy_grid_mass = float(kernel_info['grid_mass'])
    sigma_tail_proxy_sq = 2.0 * np.sum(
        (kernel_info['dist_vec'] ** 2) * kernel_info['k_pos']
    )

    if proxy_grid_mass > MIN_SCALE:
        ell_tail_sq_proxy = sigma_tail_proxy_sq / (2.0 * proxy_grid_mass)
    else:
        ell_tail_sq_proxy = 0.0

    return {'ell_tail_sq_proxy': float(ell_tail_sq_proxy)}

def build_fft_kernel(kernel_info, N):
    L_pad = 2**int(np.ceil(np.log2(2 * N - 1)))
    k_pos = kernel_info['k_pos']
    k_neg = k_pos[1:][::-1]
    zeros_mid = np.zeros(L_pad - (2 * N - 1))

    kernel_padded = np.concatenate([k_pos, zeros_mid, k_neg])
    kernel_fft = np.fft.fft(kernel_padded)
    return {'kernel_fft': kernel_fft, 'L_pad': L_pad}

def fft_conv_real(source_vec, kernel_fft, L_pad):
    src_pad = np.pad(source_vec, (0, L_pad - len(source_vec)))
    F_src = np.fft.fft(src_pad)
    conv = np.fft.ifft(F_src * kernel_fft)
    return np.real(conv[:len(source_vec)])

def compute_source_profiles(grid_x, s_in, s_out, b_val, sel_type):
    s_vec = get_selection_vec(grid_x, s_in, s_out, b_val, sel_type)
    w_P = np.where(np.abs(grid_x) <= b_val, 1.0, 0.0)
    return {'w_P': w_P, 's_vec': s_vec}

_SOURCE_PROFILES_CACHE = None
def get_cached_source_profiles():
    global _SOURCE_PROFILES_CACHE
    if _SOURCE_PROFILES_CACHE is None:
        _SOURCE_PROFILES_CACHE = compute_source_profiles(
            grid_x=xs,
            s_in=S_INNER,
            s_out=S_OUTER,
            b_val=B_VAL,
            sel_type=SELECTION_TYPE
        )
    return _SOURCE_PROFILES_CACHE

def solve_pde_iterative_core(sigma_star_sq, s_in, s_out, Influx_vec, ml_val, grid_x, b_val, sel_type):
    n = len(grid_x)
    dx = grid_x[1] - grid_x[0]
    s_vec = get_selection_vec(grid_x, s_in, s_out, b_val, sel_type)

    D_local = max(sigma_star_sq / 2, 1e-8)
    dt = 2.0
    diag_val = (1 / dt) + (2 * D_local / (dx**2)) + ml_val
    off_val  = -D_local / (dx**2)

    M = diags([off_val, diag_val, off_val], [-1, 0, 1], shape=(n, n), format='lil')
    M[0, :] = 0; M[0, 0] = 1
    M[-1, :] = 0; M[-1, -1] = 1
    lu_M = splu(M.tocsc())

    p_curr = np.where(np.abs(grid_x) <= b_val, 1.0, 0.0)

    for _ in range(2000):
        reac = selection_reaction_term(p_curr, s_vec)
        rhs  = (1 / dt) * p_curr + reac + Influx_vec
        rhs[0] = 0; rhs[-1] = 0

        p_next = lu_M.solve(rhs)
        p_next = np.clip(p_next, 0, 1)

        if np.max(np.abs(p_next - p_curr)) < 1e-7:
            break
        p_curr = p_next

    return p_curr

def solve_pde_sss_approx(sigma_star_sq, m_tail, ell_tail_sq, s_in, s_out, grid_x, b_val, sel_type, J_base_vec):
    if sel_type == "asym_step":
        return solve_pde_iterative_core(sigma_star_sq, s_in, s_out, J_base_vec, m_tail, grid_x, b_val, sel_type)

    n = len(grid_x)
    dx = grid_x[1] - grid_x[0]
    source_profiles = compute_source_profiles(grid_x, s_in, s_out, b_val, sel_type)

    D_local = max(sigma_star_sq / 2, 1e-8)
    dt = 2.0

    diag_A = 1 + 2 * ell_tail_sq / (dx**2)
    off_A  = -ell_tail_sq / (dx**2)
    A = diags([off_A, diag_A, off_A], [-1, 0, 1], shape=(n, n), format='lil')
    A[0, :] = 0; A[0, 0] = 1
    A[-1, :] = 0; A[-1, -1] = 1
    lu_A = splu(A.tocsc())

    diag_B = (1 / dt) + (2 * D_local / (dx**2)) + m_tail
    off_B  = -D_local / (dx**2)
    B = diags([off_B, diag_B, off_B], [-1, 0, 1], shape=(n, n), format='lil')
    B[0, :] = 0; B[0, 0] = 1
    B[-1, :] = 0; B[-1, -1] = 1
    lu_B = splu(B.tocsc())

    p_curr = np.where(np.abs(grid_x) <= b_val, 1.0, 0.0)

    for _ in range(2000):
        rhs_q = p_curr - source_profiles['w_P']
        rhs_q[0] = 0; rhs_q[-1] = 0
        q_curr = lu_A.solve(rhs_q)

        reac = selection_reaction_term(p_curr, source_profiles['s_vec'])
        rhs_p = (1 / dt) * p_curr + reac + J_base_vec + m_tail * q_curr
        rhs_p[0] = 0; rhs_p[-1] = 0

        p_next = lu_B.solve(rhs_p)
        p_next = np.clip(p_next, 0, 1)

        if np.max(np.abs(p_next - p_curr)) < 1e-6:
            break
        p_curr = p_next

    return p_curr

# ------------------------------------------------------------------------------
# NULL / ZERO-TAIL LIMIT HELPERS FOR LRT
# ------------------------------------------------------------------------------
def solve_cline_null(sigma_star_sq):
    """Local Gaussian/null limit: no long-distance tail, no M_L influx."""
    J_base_vec = np.zeros(N)
    p_grid = solve_pde_iterative_core(
        sigma_star_sq=sigma_star_sq,
        s_in=S_INNER,
        s_out=S_OUTER,
        Influx_vec=J_base_vec,
        ml_val=0.0,
        grid_x=xs,
        b_val=B_VAL,
        sel_type=SELECTION_TYPE
    )
    if not np.all(np.isfinite(p_grid)):
        raise FloatingPointError("Null solver returned non-finite p(x).")
    return np.clip(p_grid, 1e-12, 1 - 1e-12)


def predict_sample_p_null(sigma_star_sq, obs_x):
    p_grid = solve_cline_null(sigma_star_sq)
    if np.min(obs_x) < xs[0] or np.max(obs_x) > xs[-1]:
        raise ValueError("Observed x range outside solver grid. Increase domain_bound.")

    p_obs = np.interp(obs_x, xs, p_grid)
    return np.clip(p_obs, 1e-12, 1 - 1e-12)


def check_zero_tail_limit_solver(sigma_star_sq):
    """Run one explicit m_tail=sigma_tilde=xi=0 sanity check without touching the grid."""
    gamma_edge = max(DEFAULT_DISP_BOUNDS["gamma"][0], 1.0)
    theta_edge = np.array([float(sigma_star_sq), 0.0, gamma_edge, 0.0, 0.0], dtype=float)
    p_grid = solve_cline_for_dispersion(theta_edge)
    return {
        "zero_tail_solver_ok": bool(np.all(np.isfinite(p_grid))),
        "zero_tail_min_p": float(np.min(p_grid)),
        "zero_tail_max_p": float(np.max(p_grid))
    }


# ==============================================================================
# 2. RUN COMPUTE PIPELINE
# ==============================================================================
def generate_sss_solution(c_value, label_str, use_orig_fy=False, kernel_type=None):
    use_kernel = "dexp" if c_value == 2 else (kernel_type if kernel_type is not None else KERNEL)

    alpha_val = solve_alpha_unit_variance(c_value, use_kernel)
    gamma_b = find_gamma_cutoff(c_value, alpha_val, use_kernel)
    tail_info = compute_tail_moments(c_value, alpha_val, gamma_b, use_kernel)

    print(
        f"\n[SSS: {label_str}] c={c_value:.6g} | alpha={alpha_val:.8g} | "
        f"gamma={'Inf' if not np.isfinite(gamma_b) else f'{gamma_b:.8g}'} | "
        f"sigma_star_sq={tail_info['sigma_star_sq']:.8g} | "
        f"m_tail={tail_info['m_tail']:.8g} | ell_tail_sq={tail_info['ell_tail_sq']:.8g}"
    )

    if tail_info.get('gaussian_fallback', False):
        print("  -> Local Gaussian limit: tail mass is effectively zero. M_L(x)=0.")
        J_base_vec = np.zeros(N, dtype=float)
        ell_tail_for_solver = 0.0
        model_lbl = (
            "SSS approximation Exact M_L local limit"
            if use_orig_fy else
            "SSS approximation GPD M_L local limit"
        )

    elif use_orig_fy:
        J_base_vec = compute_exact_ML_vec(
            grid_x=xs,
            b_val=B_VAL,
            gamma_b=gamma_b,
            c_param=c_value,
            alpha_val=alpha_val,
            kernel_type=use_kernel
        )
        ell_tail_for_solver = tail_info['ell_tail_sq']
        model_lbl = "SSS approximation Exact M_L"

        print(
            "  -> Exact closed-form M_L: "
            f"min={np.nanmin(J_base_vec):.8g} | max={np.nanmax(J_base_vec):.8g} | "
            f"integral≈{np.nansum(J_base_vec) * dx:.8g}"
        )

    else:
        gpd_info = compute_gpd_params(c_value, alpha_val, gamma_b, tail_info['m_tail'], use_kernel)

        if not gpd_info.get('valid', False):
            print("  -> GPD parameters invalid. Falling back to exact closed-form original M_L.")
            J_base_vec = compute_exact_ML_vec(
                grid_x=xs,
                b_val=B_VAL,
                gamma_b=gamma_b,
                c_param=c_value,
                alpha_val=alpha_val,
                kernel_type=use_kernel
            )
            ell_tail_for_solver = tail_info['ell_tail_sq']
            model_lbl = "SSS approximation Exact M_L fallback"

        else:
            J_base_vec = compute_gpd_ML_vec(
                grid_x=xs,
                b_val=B_VAL,
                gamma_b=gamma_b,
                m_tail=tail_info['m_tail'],
                sigma_tilde=gpd_info['sigma_tilde'],
                xi_val=gpd_info['xi']
            )
            ell_tail_for_solver = compute_gpd_ell_tail_sq(
                gamma_b=gamma_b,
                sigma_tilde=gpd_info['sigma_tilde'],
                xi_val=gpd_info['xi'],
                exact_fallback_ell_tail_sq=tail_info['ell_tail_sq']
            )
            model_lbl = "SSS approximation GPD M_L"

            print(
                "  -> GPD closed-form M_L: "
                f"m_tail={tail_info['m_tail']:.8g} | "
                f"sigma_tilde={gpd_info['sigma_tilde']:.8g} | "
                f"xi={gpd_info['xi']:.8g} | mu1={gpd_info['mu1']:.8g} | "
                f"ell_tail_sq={ell_tail_for_solver:.8g} | "
                f"M_L integral≈{np.nansum(J_base_vec) * dx:.8g}"
            )

    sol_final = solve_pde_sss_approx(
        sigma_star_sq = tail_info['sigma_star_sq'],
        m_tail        = tail_info['m_tail'],
        ell_tail_sq   = ell_tail_for_solver,
        s_in          = S_INNER,
        s_out         = S_OUTER,
        grid_x        = xs,
        b_val         = B_VAL,
        sel_type      = SELECTION_TYPE,
        J_base_vec    = J_base_vec
    )

    return pd.DataFrame({
        'x': xs,
        'response': sol_final,
        'model_label': model_lbl,
        'fatness_label': label_str
    })


# Styling and log-tail plot controls.
TAIL_PLOT_MIN_RESPONSE = 1e-12
TAIL_PLOT_MAX_X_EXTERIOR = 80

def get_region(x, b_val):
    if 0 < x < b_val: return "Interior half (0 < x < b)"
    if x >= b_val: return "Exterior tail (x >= b)"
    return np.nan

def get_response_plot(x, response, b_val):
    if 0 < x < b_val: return 1 - response
    if x >= b_val: return response
    return np.nan

def build_forward_solution_dataframes(target_meta):
    """Compute SSS curves and load simulation curves once in the main process."""
    print(f"Computing SSS Approximation for Target Kernel: {target_meta['csv_file']}")
    df_csic_target = generate_sss_solution(
        target_meta["c_val"],
        target_meta["target_fatness_label"],
        USE_ORIGINAL_FY,
        kernel_type=target_meta["kernel"]
    )

    print("Computing SSS Approximation for Normal Kernel (c=2)...")
    df_csic_normal = generate_sss_solution(2, normal_fatness_label, USE_ORIGINAL_FY, kernel_type="dexp")

    print("Loading Simulation Data...")
    raw_sim_target = pd.read_csv(target_meta["csv_file"])
    df_sim_target = pd.DataFrame({
        'x': raw_sim_target['x'],
        'response': raw_sim_target.iloc[:, 1],
        'model_label': "Simulation",
        'fatness_label': target_meta["target_fatness_label"]
    })

    print(f"Loading matched Normal Simulation Data: {target_meta['normal_csv_file']}")
    raw_sim_normal = pd.read_csv(target_meta["normal_csv_file"])
    df_sim_normal = pd.DataFrame({
        'x': raw_sim_normal['x'],
        'response': raw_sim_normal.iloc[:, 1],
        'model_label': "Simulation",
        'fatness_label': normal_fatness_label
    })

    return df_csic_target, df_csic_normal, df_sim_target, df_sim_normal

def make_log_plot_subsets(df_plot):
    df_plot = df_plot.copy()
    df_plot['region_label'] = df_plot['x'].apply(lambda x: get_region(x, B_VAL))
    df_plot['response_plot'] = df_plot.apply(
        lambda row: get_response_plot(row['x'], row['response'], B_VAL),
        axis=1
    )

    df_log = df_plot.dropna(subset=['region_label']).copy()
    df_log = df_log[df_log['response_plot'] > TAIL_PLOT_MIN_RESPONSE]

    if TAIL_PLOT_MAX_X_EXTERIOR is not None:
        df_log = df_log[~((df_log['region_label'].str.contains("Exterior")) & (df_log['x'] > TAIL_PLOT_MAX_X_EXTERIOR))]

    df_int = df_log[df_log['region_label'].str.contains("Interior")]
    df_ext = df_log[df_log['region_label'].str.contains("Exterior")]
    return df_plot, df_int, df_ext

def plot_forward_comparison(df_csic_target, df_csic_normal, df_sim_target, df_sim_normal, target_meta, output_base_name=None):
    base_name = output_base_name if output_base_name is not None else target_meta["base_name"]
    if not OUTPUT_PLOTS:
        print("Plot output disabled; skipping 3-panel forward diagnostic plot.")
        return base_name

    print("Generating 3-Panel Composite Plot...")

    target_label = target_meta["target_fatness_label"]

    df_plot = pd.concat(
        [df_csic_target, df_csic_normal, df_sim_target, df_sim_normal],
        ignore_index=True
    )
    df_plot['fatness_label'] = pd.Categorical(
        df_plot['fatness_label'],
        categories=[normal_fatness_label, target_label],
        ordered=True
    )
    df_plot['combo_label'] = df_plot['fatness_label'].astype(str) + " - " + df_plot['model_label'].astype(str)
    combo_levels = df_plot['combo_label'].unique()
    df_plot, df_int, df_ext = make_log_plot_subsets(df_plot)

    colors = {k: "y" if normal_fatness_label in k else "#E41A1C" for k in combo_levels}
    linestyles = {k: "-" if "Simulation" in k else "--" for k in combo_levels}
    linewidths = {k: 1.2 if "Simulation" in k else 2.0 for k in combo_levels}

    fig = plt.figure(figsize=(10, 8))
    gs = GridSpec(2, 2, height_ratios=[1.5, 1])

    ax_A = fig.add_subplot(gs[0, :])
    ax_A.set_xlim(-B_VAL * 2, B_VAL * 2)
    ax_A.set_ylim(0, 1)
    ax_A.axhline(y=S_OUTER / (S_INNER + S_OUTER), color="lightgray", linewidth=1)

    grad_x = np.linspace(-B_VAL * 3, B_VAL * 3, 1000)
    grad_s = get_selection_vec(grad_x, S_INNER, S_OUTER, B_VAL, SELECTION_TYPE)
    grad_s_norm = (grad_s + S_OUTER) / (S_INNER + S_OUTER)
    ax_A.plot(grad_x, grad_s_norm, color="gray", linestyle="--", linewidth=1.5, alpha=0.8)

    for combo, group in df_plot.groupby('combo_label'):
        ax_A.plot(group['x'], group['response'], color=colors[combo],
                  linestyle=linestyles[combo], linewidth=linewidths[combo], label=combo)

    ax_A.set_title(f"Spatial cline (2b = {B_VAL * 2})", fontweight='bold')
    ax_A.set_xlabel("Distance from patch center (x)")
    ax_A.set_ylabel("Allele frequency p(x)")

    ax_A2 = ax_A.twinx()
    ax_A2.set_ylim(-S_OUTER, S_INNER)
    ax_A2.set_yticks([-S_OUTER, 0, S_INNER])
    ax_A2.set_ylabel("Selection gradient s(x)", color="gray")
    ax_A2.tick_params(axis='y', colors='gray')

    handles, labels = ax_A.get_legend_handles_labels()
    ax_A.legend(handles, labels, title="Dispersal & Model", bbox_to_anchor=(1.05, 1), loc='upper left')

    ax_B = fig.add_subplot(gs[1, 0])
    for combo, group in df_int.groupby('combo_label'):
        ax_B.plot(group['x'], group['response_plot'], color=colors[combo],
                  linestyle=linestyles[combo], linewidth=linewidths[combo])
    ax_B.set_yscale('log')
    ax_B.set_title("Interior half (0 < x < b)", fontweight='bold', fontsize=10)
    ax_B.set_xlabel("Spatial position x")
    ax_B.set_ylabel("1 - p(x), log scale")

    ax_C = fig.add_subplot(gs[1, 1])
    for combo, group in df_ext.groupby('combo_label'):
        ax_C.plot(group['x'], group['response_plot'], color=colors[combo],
                  linestyle=linestyles[combo], linewidth=linewidths[combo])
    ax_C.set_yscale('log')
    ax_C.set_title("Exterior tail (x >= b)", fontweight='bold', fontsize=10)
    ax_C.set_xlabel("Spatial position x")
    ax_C.set_ylabel("p(x), log scale")

    plt.tight_layout()

    base_name = output_base_name if output_base_name is not None else target_meta["base_name"]
    out_prefix = f"plot_3panel_{base_name}_ogkernel_{USE_ORIGINAL_FY}"
    plt.savefig(f"{out_prefix}.pdf", format='pdf', bbox_inches='tight')
    print(f"Successfully saved 3-panel composite plot to: {out_prefix}.pdf")
    plt.show()
    return base_name


# ==============================================================================
# BINOMIAL DISPERSAL PARAMETER INFERENCE BLOCK (DENSE L-BFGS-B PARALLEL)
# ==============================================================================


DEFAULT_SAMPLE_FLANK = 20.0

def make_sampling_sites(b_val, flank=None, sample_dx=1.0):
    """
    Sampling grid for binomial observations.

    The flank is the distance sampled outside each patch edge, so observations
    run from -b - flank to +b + flank.  Keep this helper as the single source
    of truth so grid precomputation and simulated replicates always have the
    same number and location of sampling sites.
    """
    if flank is None:
        flank = DEFAULT_SAMPLE_FLANK

    b_val = float(b_val)
    flank = float(flank)
    sample_dx = float(sample_dx)

    if flank < 0.0:
        raise ValueError("Sampling flank must be non-negative.")
    if sample_dx <= 0.0:
        raise ValueError("sample_dx must be positive.")

    x0 = -b_val - flank
    x1 =  b_val + flank
    num_points = int(np.round((x1 - x0) / sample_dx)) + 1
    return np.linspace(x0, x1, num_points)

def simulate_binomial_observations_from_curve(
    curve_x, curve_p, b_val, n_per_site=130, flank=None, sample_dx=1.0, seed=123
):
    rng = np.random.default_rng(seed)
    obs_x = make_sampling_sites(b_val=b_val, flank=flank, sample_dx=sample_dx)

    if obs_x.min() < np.min(curve_x) or obs_x.max() > np.max(curve_x):
        raise ValueError("Sampling range is outside cline range. Increase domain_bound.")

    p_true = np.interp(obs_x, curve_x, curve_p)
    p_true = np.clip(p_true, 1e-12, 1 - 1e-12)
    k_obs = rng.binomial(n=n_per_site, p=p_true)

    return pd.DataFrame({
        "x": obs_x,
        "n": int(n_per_site),
        "k": k_obs,
        "p_true": p_true,
        "p_hat": k_obs / float(n_per_site)
    })

def binomial_neg_loglik(k, n, p, include_constant=True):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)

    ll = k * np.log(p) + (n - k) * np.log1p(-p)
    if include_constant:
        ll += gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)
    return -float(np.sum(ll))

DISP_PARAM_NAMES = ["sigma_star_sq", "m_tail", "gamma", "sigma_tilde", "xi"]

DEFAULT_DISP_BOUNDS = {
    "sigma_star_sq": (1e-4, 5.0),
    "m_tail":        (1e-5, 0.95),
    "gamma":         (0.05, min(80.0, 0.90 * domain_bound)),
    "sigma_tilde":   (1e-4, min(100.0, 0.95 * domain_bound)),
    "xi":            (-0.95, 0.49) # finite-second-moment GPD shape range
}

def theta_array_to_dict(theta):
    return {name: float(theta[i]) for i, name in enumerate(DISP_PARAM_NAMES)}

def theta_dict_to_array(d):
    return np.array([float(d[name]) for name in DISP_PARAM_NAMES], dtype=float)

def bounds_to_arrays(bounds_dict):
    lo = np.array([bounds_dict[name][0] for name in DISP_PARAM_NAMES], dtype=float)
    hi = np.array([bounds_dict[name][1] for name in DISP_PARAM_NAMES], dtype=float)
    return lo, hi

def is_valid_dispersion_params(theta, bounds_dict=DEFAULT_DISP_BOUNDS):
    if not np.all(np.isfinite(theta)):
        return False

    pars = theta_array_to_dict(theta)

    # Exact zero-tail limit allowed for direct solver/LRT sanity checks.
    # This does not change DEFAULT_DISP_BOUNDS or how the QMC/grid is sampled.
    zero_tail_limit = (
        0.0 <= pars["m_tail"] <= MIN_SCALE
        and 0.0 <= pars["sigma_tilde"] <= MIN_SCALE
        and -1.0 < pars["xi"] < 0.5
    )

    for name in DISP_PARAM_NAMES:
        lo, hi = bounds_dict[name]
        if zero_tail_limit and name in {"m_tail", "sigma_tilde"}:
            if pars[name] < 0.0 or pars[name] > hi:
                return False
        else:
            if pars[name] < lo or pars[name] > hi:
                return False

    if pars["sigma_star_sq"] <= 0:
        return False
    if pars["gamma"] <= 0:
        return False

    if zero_tail_limit:
        return True

    if not (0 < pars["m_tail"] < 1):
        return False
    if pars["sigma_tilde"] <= 0:
        return False
    if not (-1.0 < pars["xi"] < 0.5):
        return False
    return True

def build_J_and_ell_from_dispersion(theta):
    """
    Fast inference-time source construction.

    Expected true parameters are computed with the R-style closed-form cutoff,
    moment, and GPD formulas, but likelihood evaluation and L-BFGS polishing use
    the original fast Python route: discretized shifted-GPD tail kernel + FFT
    convolution against the patch source profile.  This restores the old speed
    while keeping the corrected xi < 0 and Gaussian/local edge-case behavior.
    """
    pars = theta_array_to_dict(theta)

    kernel_info = make_gpd_positive_kernel(
        m_tail=pars["m_tail"],
        sigma_tilde=pars["sigma_tilde"],
        xi_val=pars["xi"],
        gamma_b=pars["gamma"],
        dx=dx,
        N=N
    )

    grid_mass = float(kernel_info["grid_mass"])
    if not np.isfinite(grid_mass) or grid_mass < 0.0:
        raise FloatingPointError("Invalid GPD grid mass.")

    proxy_tail_info = compute_proxy_tail_moments(kernel_info)
    ell_tail_sq_proxy = float(proxy_tail_info["ell_tail_sq_proxy"])

    if not np.isfinite(ell_tail_sq_proxy) or ell_tail_sq_proxy < 0.0:
        raise FloatingPointError("Invalid ell_tail_sq_proxy.")

    fft_info = build_fft_kernel(kernel_info, N)
    source_profiles = get_cached_source_profiles()

    J_base_vec = fft_conv_real(
        source_vec=source_profiles["w_P"],
        kernel_fft=fft_info["kernel_fft"],
        L_pad=fft_info["L_pad"]
    )

    if not np.all(np.isfinite(J_base_vec)):
        raise FloatingPointError("Invalid FFT GPD M_L vector.")

    return J_base_vec, ell_tail_sq_proxy, kernel_info

def solve_cline_for_dispersion(theta):
    if not is_valid_dispersion_params(theta):
        raise ValueError("Invalid dispersal parameters.")

    pars = theta_array_to_dict(theta)
    J_base_vec, ell_tail_sq_proxy, kernel_info = build_J_and_ell_from_dispersion(theta)

    p_grid = solve_pde_sss_approx(
        sigma_star_sq=pars["sigma_star_sq"], m_tail=pars["m_tail"],
        ell_tail_sq=ell_tail_sq_proxy, s_in=S_INNER, s_out=S_OUTER,
        grid_x=xs, b_val=B_VAL, sel_type=SELECTION_TYPE, J_base_vec=J_base_vec
    )

    if not np.all(np.isfinite(p_grid)):
        raise FloatingPointError("Solver returned non-finite p(x).")
    return np.clip(p_grid, 1e-12, 1 - 1e-12)

def predict_sample_p_for_dispersion(theta, obs_x):
    p_grid = solve_cline_for_dispersion(theta)
    if np.min(obs_x) < xs[0] or np.max(obs_x) > xs[-1]:
        raise ValueError("Observed x range outside solver grid. Increase domain_bound.")

    p_obs = np.interp(obs_x, xs, p_grid)
    return np.clip(p_obs, 1e-12, 1 - 1e-12), p_grid

def dispersion_nll(theta, obs_df, bounds_dict=DEFAULT_DISP_BOUNDS, include_constant=True):
    theta = np.asarray(theta, dtype=float)
    if not is_valid_dispersion_params(theta, bounds_dict): return 1e100

    obs_x = obs_df["x"].to_numpy(dtype=float)
    k_obs = obs_df["k"].to_numpy(dtype=float)
    n_obs = obs_df["n"].to_numpy(dtype=float)

    try:
        p_obs, _ = predict_sample_p_for_dispersion(theta, obs_x)
        nll = binomial_neg_loglik(k_obs, n_obs, p_obs, include_constant=include_constant)
    except Exception:
        return 1e100

    if not np.isfinite(nll): return 1e100
    return float(nll)


def null_nll(sigma_star_sq, obs_df, bounds_dict=DEFAULT_DISP_BOUNDS, include_constant=True):
    sigma_star_sq = float(sigma_star_sq)
    lo, hi = bounds_dict["sigma_star_sq"]
    if sigma_star_sq < lo or sigma_star_sq > hi:
        return 1e100

    obs_x = obs_df["x"].to_numpy(dtype=float)
    k_obs = obs_df["k"].to_numpy(dtype=float)
    n_obs = obs_df["n"].to_numpy(dtype=float)

    try:
        p_obs = predict_sample_p_null(sigma_star_sq, obs_x)
        nll = binomial_neg_loglik(k_obs, n_obs, p_obs, include_constant=include_constant)
    except Exception:
        return 1e100

    if not np.isfinite(nll): return 1e100
    return float(nll)


def make_focused_bounds(expected_theta, bounds_dict=DEFAULT_DISP_BOUNDS, spread_factor=3.0):
    focused_bounds = {}
    for name in DISP_PARAM_NAMES:
        lo_hard, hi_hard = bounds_dict[name]
        expected_val = float(expected_theta[name])

        # Boundary guard: if a true edge value is outside the unchanged hard
        # bounds, pin the focused box to the hard boundary rather than creating
        # reversed intervals. This does not inject any candidate into the grid.
        if not np.isfinite(expected_val):
            expected_val = hi_hard if name == "gamma" else (0.0 if lo_hard <= 0.0 <= hi_hard else lo_hard)
        elif expected_val < lo_hard:
            expected_val = lo_hard
        elif expected_val > hi_hard:
            expected_val = hi_hard

        # Ensure symmetrical bounds around the expected value.
        # For positive log-scaled parameters, spread_factor >= 1 keeps the old
        # multiplicative interpretation.  For spread_factor < 1, use a fractional
        # spread, so spread_factor=0.5 means a 1.5x log-symmetric window rather
        # than an invalid reversed interval.
        if name in ["sigma_star_sq", "gamma", "sigma_tilde"]:
            log_spread_factor = float(spread_factor) if float(spread_factor) >= 1.0 else 1.0 + float(spread_factor)
            max_factor_lo = expected_val / lo_hard if lo_hard > 0 else np.inf
            max_factor_hi = hi_hard / expected_val if expected_val > 0 else np.inf
            actual_factor = max(1.0, min(log_spread_factor, max_factor_lo, max_factor_hi))
            focused_bounds[name] = (expected_val / actual_factor, expected_val * actual_factor)
        else:
            # Linear-symmetric bounding.  For spread_factor=0.5 this is +/- 50%
            # around the expected value, clipped to the unchanged hard bounds.
            max_delta_lo = expected_val - lo_hard
            max_delta_hi = hi_hard - expected_val
            desired_delta = np.abs(expected_val) * float(spread_factor) if expected_val != 0 else 0.5
            actual_delta = min(desired_delta, max_delta_lo, max_delta_hi)
            focused_bounds[name] = (expected_val - actual_delta, expected_val + actual_delta)

    return focused_bounds

def make_dense_localized_grid(expected_theta, n_candidates=50000, bounds_dict=DEFAULT_DISP_BOUNDS, seed=123, focused_bounds_override=None):
    if focused_bounds_override is None:
        focused_bounds = make_focused_bounds(expected_theta, bounds_dict)
    else:
        focused_bounds = focused_bounds_override
    lo, hi = bounds_to_arrays(focused_bounds)
    dim = len(DISP_PARAM_NAMES)

    if HAS_QMC:
        m = int(np.ceil(np.log2(n_candidates)))
        sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
        U = sampler.random_base2(m=m)[:n_candidates, :]
    else:
        rng = np.random.default_rng(seed)
        U = rng.random((n_candidates, dim))

    # The grid is now 100% natural sampling.
    # The expected true parameters dictate the bounding box geometry,
    # but are not explicitly injected into the matrix.

    candidates = np.empty_like(U)
    log_names = {"sigma_star_sq", "gamma", "sigma_tilde"}
    linear_names = {"m_tail", "xi"}

    for j, name in enumerate(DISP_PARAM_NAMES):
        if name in log_names:
            candidates[:, j] = np.exp(np.log(lo[j]) + U[:, j] * (np.log(hi[j]) - np.log(lo[j])))
        elif name in linear_names:
            candidates[:, j] = lo[j] + U[:, j] * (hi[j] - lo[j])

    return candidates

def compute_expected_true_theta_for_target(target_meta):
    """
    Compute the expected true GPD/SSS parameter vector for one target file.

    Expected values now use the same closed-form cutoff, moment, and GPD rules as
    the R code.  In the local Gaussian edge case, gamma is not identifiable; for
    inference summaries and focused grid construction we place it at the finite
    upper hard bound while setting tail parameters to zero.
    """
    true_alpha = solve_alpha_unit_variance(target_meta["c_val"], target_meta["kernel"])
    true_gamma_b = find_gamma_cutoff(target_meta["c_val"], true_alpha, target_meta["kernel"])
    true_tail = compute_tail_moments(target_meta["c_val"], true_alpha, true_gamma_b, target_meta["kernel"])

    if true_tail.get("gaussian_fallback", False) or (not np.isfinite(true_gamma_b)) or true_tail["m_tail"] <= TAIL_EPS:
        return {
            "sigma_star_sq": float(true_tail['sigma_star_sq']),
            "m_tail":        0.0,
            "gamma":         float(DEFAULT_DISP_BOUNDS["gamma"][1]),
            "sigma_tilde":   0.0,
            "xi":            0.0
        }

    true_gpd = compute_gpd_params(
        target_meta["c_val"],
        true_alpha,
        true_gamma_b,
        true_tail['m_tail'],
        target_meta["kernel"]
    )

    if not true_gpd.get("valid", False):
        return {
            "sigma_star_sq": float(true_tail['sigma_star_sq']),
            "m_tail":        float(true_tail['m_tail']),
            "gamma":         float(true_gamma_b),
            "sigma_tilde":   0.0,
            "xi":            0.0
        }

    # Clip only to the hard inferential support.  This preserves the R formula
    # while preventing the grid builder from centering outside its legal range.
    xi_expected = float(np.clip(true_gpd['xi'], DEFAULT_DISP_BOUNDS["xi"][0], DEFAULT_DISP_BOUNDS["xi"][1]))

    return {
        "sigma_star_sq": float(true_tail['sigma_star_sq']),
        "m_tail":        float(true_tail['m_tail']),
        "gamma":         float(true_gamma_b),
        "sigma_tilde":   float(true_gpd['sigma_tilde']),
        "xi":            xi_expected
    }


def merge_focused_bounds_for_targets(expected_theta_by_target, bounds_dict=DEFAULT_DISP_BOUNDS, spread_factor=3.0):
    """
    Build one shared focused search box from both target-specific focused boxes.

    For each parameter, the shared grid spans the union of target-specific boxes:
    lower edge = the lower of the target lower edges, upper edge = the higher of
    the target upper edges, clipped to the unchanged hard DEFAULT_DISP_BOUNDS.
    """
    per_target_bounds = [
        make_focused_bounds(expected_theta, bounds_dict=bounds_dict, spread_factor=spread_factor)
        for expected_theta in expected_theta_by_target
    ]

    merged_bounds = {}
    for name in DISP_PARAM_NAMES:
        hard_lo, hard_hi = bounds_dict[name]
        merged_lo = min(float(tb[name][0]) for tb in per_target_bounds)
        merged_hi = max(float(tb[name][1]) for tb in per_target_bounds)

        merged_lo = max(float(hard_lo), merged_lo)
        merged_hi = min(float(hard_hi), merged_hi)

        if merged_lo > merged_hi:
            raise ValueError(f"Invalid merged bounds for {name}: {merged_lo} > {merged_hi}")

        merged_bounds[name] = (merged_lo, merged_hi)

    return merged_bounds, per_target_bounds


def print_bounds_table(title, bounds_dict):
    rows = []
    for name in DISP_PARAM_NAMES:
        lo, hi = bounds_dict[name]
        rows.append({"Parameter": name, "Low": float(lo), "High": float(hi)})
    print(title)
    print(pd.DataFrame(rows).to_string(index=False))




def polish_best_grid_point_lbfgs(best_theta, best_grid_nll, obs_df, bounds_dict=DEFAULT_DISP_BOUNDS, maxiter=250, include_constant=True):
    lo, hi = bounds_to_arrays(bounds_dict)
    scipy_bounds = [(lo[i], hi[i]) for i in range(len(lo))]

    def obj(theta):
        return dispersion_nll(theta=theta, obs_df=obs_df, bounds_dict=bounds_dict, include_constant=include_constant)

    res = minimize(
        obj,
        x0=np.asarray(best_theta, dtype=float),
        method="L-BFGS-B",
        jac="3-point",
        bounds=scipy_bounds,
        options={"maxiter": int(maxiter), "ftol": 1e-6, "gtol": 1e-5, "disp": False}
    )

    opt_theta = np.asarray(res.x, dtype=float)
    opt_nll = float(res.fun)

    if (not res.success) or (not np.isfinite(opt_nll)) or (opt_nll >= best_grid_nll):
        return {
            "theta": np.asarray(best_theta, dtype=float),
            "NLL": float(best_grid_nll),
            "source": "grid",
            "optimizer_success": bool(res.success),
            "optimizer_message": str(res.message),
            "optimizer_NLL": opt_nll
        }

    return {
        "theta": opt_theta,
        "NLL": opt_nll,
        "source": "polished_lbfgs",
        "optimizer_success": bool(res.success),
        "optimizer_message": str(res.message),
        "optimizer_NLL": opt_nll
    }


# ------------------------------------------------------------------------------
# Parallel/GPU inference helpers
# ------------------------------------------------------------------------------
def _safe_cpu_count():
    return max(1, int(os.cpu_count() or 1))

def get_cuda_status(verbose=False):
    """
    Detect whether a CUDA-capable NVIDIA GPU is usable through CuPy.

    CuPy is the CUDA/NVIDIA array library used here.  It is not the same as
    NumPy's ``copy`` argument.  When enabled, CuPy accelerates both the grid
    solution pre-computation and the dense binomial likelihood matrix stage.
    """
    status = {
        "cupy_available": False,
        "cuda_available": False,
        "device_count": 0,
        "device_id": None,
        "device_name": None,
        "total_memory_gb": None,
        "free_memory_gb": None,
        "cuda_runtime_version": None,
        "reason": None,
    }

    try:
        import cupy as cp
        status["cupy_available"] = True
    except Exception as exc:
        status["reason"] = f"CuPy import failed: {exc}"
        return status

    try:
        device_count = int(cp.cuda.runtime.getDeviceCount())
        status["device_count"] = device_count
        if device_count <= 0:
            status["reason"] = "CuPy imported, but no CUDA devices were reported."
            return status

        device_id = int(cp.cuda.Device().id)
        props = cp.cuda.runtime.getDeviceProperties(device_id)
        raw_name = props.get("name", b"unknown")
        if isinstance(raw_name, bytes):
            device_name = raw_name.decode("utf-8", errors="replace")
        else:
            device_name = str(raw_name)

        free_mem, total_mem = cp.cuda.runtime.memGetInfo()
        status.update({
            "cuda_available": True,
            "device_id": device_id,
            "device_name": device_name,
            "total_memory_gb": float(total_mem) / (1024 ** 3),
            "free_memory_gb": float(free_mem) / (1024 ** 3),
            "cuda_runtime_version": int(cp.cuda.runtime.runtimeGetVersion()),
            "reason": "CUDA ready through CuPy.",
        })

        if verbose:
            # A tiny allocation catches broken driver/runtime combinations early.
            x = cp.asarray([1.0, 2.0, 3.0])
            _ = float(cp.asnumpy(cp.sum(x))[0]) if cp.asnumpy(cp.sum(x)).shape else float(cp.asnumpy(cp.sum(x)))
            cp.cuda.Device().synchronize()

        return status

    except Exception as exc:
        status["reason"] = f"CUDA/CuPy runtime check failed: {exc}"
        return status

def print_hardware_execution_banner(n_workers, use_gpu_precompute_requested, use_gpu_likelihood_requested):
    cuda_status = get_cuda_status(verbose=True)
    gpu_precompute_enabled = bool(use_gpu_precompute_requested and cuda_status["cuda_available"])
    gpu_likelihood_enabled = bool(use_gpu_likelihood_requested and cuda_status["cuda_available"])

    print("\n====================================================")
    print("HARDWARE EXECUTION MODE")
    print("====================================================")
    print(f"CPU logical cores detected: {_safe_cpu_count()}")
    print(f"CPU workers available for fallback/polish: {int(n_workers)}")

    if cuda_status["cuda_available"]:
        print(f"CUDA device: {cuda_status['device_name']}")
        print(f"GPU memory: {cuda_status['free_memory_gb']:.2f} GB free / {cuda_status['total_memory_gb']:.2f} GB total")
        print(f"CUDA runtime version: {cuda_status['cuda_runtime_version']}")
    else:
        print("CUDA device: unavailable")
        print(f"Reason: {cuda_status['reason']}")

    if gpu_precompute_enabled:
        print("Grid solution pre-computation: CUDA/CuPy ENABLED")
        print("  - Candidate GPD kernel construction: GPU")
        print("  - Candidate FFT source influx J(x): GPU")
        print("  - SSS/PDE fixed-point tridiagonal solves: GPU")
        print("  - Solver equations/tolerances are unchanged from the CPU solver.")
    else:
        print("Grid solution pre-computation: CPU fallback")

    if gpu_likelihood_enabled:
        print("Grid likelihood evaluation: CUDA/CuPy ENABLED")
    else:
        print("Grid likelihood evaluation: CPU BLAS/thread fallback")

    print("L-BFGS-B polishing and null-model fits: CPU/SciPy")
    print("Note: CuPy is the CUDA/NVIDIA array library used for GPU arrays/kernels.")
    print("====================================================\n")
    return gpu_precompute_enabled, gpu_likelihood_enabled, cuda_status

def _make_mp_context():
    """
    Use fork on Unix-like systems when available because the solver globals are large.
    Fall back to the platform default if fork is not available.
    """
    try:
        if platform.system().lower() != "windows" and "fork" in mp.get_all_start_methods():
            return mp.get_context("fork")
    except Exception:
        pass
    return mp.get_context()

def chunk_slices(n_items, chunk_size):
    chunk_size = max(1, int(chunk_size))
    for start in range(0, int(n_items), chunk_size):
        end = min(int(n_items), start + chunk_size)
        yield start, end

def _precompute_grid_chunk_worker(args):
    """
    CPU fallback worker for a chunk of candidate parameters.

    This keeps the original SciPy sparse-LU implementation exactly available for
    fallback, debugging, and L-BFGS polishing.
    """
    start_idx, theta_block, obs_x = args
    obs_x = np.asarray(obs_x, dtype=float)
    theta_block = np.asarray(theta_block, dtype=float)

    p_block = np.full((theta_block.shape[0], obs_x.shape[0]), np.nan, dtype=np.float64)

    for local_i, theta in enumerate(theta_block):
        try:
            p_obs, _ = predict_sample_p_for_dispersion(theta, obs_x)
            p_block[local_i, :] = p_obs
        except Exception:
            # Leave this row as nan; invalid rows are filtered after precompute.
            pass

    return int(start_idx), p_block

def precompute_grid_predictor_matrix_cpu(candidates, obs_x, n_workers, chunk_size=64):
    candidates = np.asarray(candidates, dtype=float)
    obs_x = np.asarray(obs_x, dtype=float)
    n_candidates = candidates.shape[0]

    P_matrix = np.full((n_candidates, obs_x.shape[0]), np.nan, dtype=np.float64)
    work_items = [
        (start, candidates[start:end, :].copy(), obs_x.copy())
        for start, end in chunk_slices(n_candidates, chunk_size)
    ]

    t0 = time.time()
    print(
        f"[Step 1] Pre-computing PDE solutions for {n_candidates} grid points "
        f"using {n_workers} CPU workers and chunk_size={chunk_size}..."
    )

    ctx = _make_mp_context()
    completed = 0
    worker_group_context = get_current_group_context()
    with ProcessPoolExecutor(
        max_workers=int(n_workers),
        mp_context=ctx,
        initializer=_worker_init_group_context,
        initargs=(worker_group_context,),
    ) as ex:
        futures = [ex.submit(_precompute_grid_chunk_worker, item) for item in work_items]
        for fut in as_completed(futures):
            start_idx, p_block = fut.result()
            end_idx = start_idx + p_block.shape[0]
            P_matrix[start_idx:end_idx, :] = p_block

            completed += p_block.shape[0]
            if completed % max(1, chunk_size * 20) == 0 or completed == n_candidates:
                elapsed = time.time() - t0
                rate = completed / max(elapsed, 1e-12)
                print(f"  CPU pre-computed {completed}/{n_candidates} grids ({rate:.1f} grids/s, elapsed {elapsed:.1f}s)")

    valid_mask = ~np.isnan(P_matrix).any(axis=1)
    valid_candidates = candidates[valid_mask]
    P_matrix_valid = P_matrix[valid_mask]

    print(f"  -> CPU pre-computation complete. {len(valid_candidates)} valid grid points retained.")
    return valid_candidates, P_matrix_valid

_TRIDIAG_RAW_KERNEL = None

def _get_tridiag_raw_kernel(cp):
    """
    Batched tridiagonal solve on CUDA.

    One CUDA thread solves one candidate's tridiagonal linear system using the
    Thomas forward/backward sweeps.  The linear system is the same finite-
    difference system solved by SciPy's sparse LU in the CPU path; this only
    changes the numerical backend.
    """
    global _TRIDIAG_RAW_KERNEL
    if _TRIDIAG_RAW_KERNEL is not None:
        return _TRIDIAG_RAW_KERNEL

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

        // First and last rows are identity boundary rows, matching the CPU matrix.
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
    _TRIDIAG_RAW_KERNEL = cp.RawKernel(code, "tridiag_solve_const_kernel")
    return _TRIDIAG_RAW_KERNEL

def _cupy_tridiag_solve_const_batch(lower, diag, upper, rhs, cp, cprime_buf=None, dprime_buf=None, out_buf=None):
    rhs = cp.ascontiguousarray(rhs, dtype=cp.float64)
    B, n = rhs.shape
    lower = cp.ascontiguousarray(lower, dtype=cp.float64)
    diag = cp.ascontiguousarray(diag, dtype=cp.float64)
    upper = cp.ascontiguousarray(upper, dtype=cp.float64)

    if cprime_buf is None or cprime_buf.shape != rhs.shape:
        cprime_buf = cp.empty_like(rhs)
    if dprime_buf is None or dprime_buf.shape != rhs.shape:
        dprime_buf = cp.empty_like(rhs)
    if out_buf is None or out_buf.shape != rhs.shape:
        out_buf = cp.empty_like(rhs)

    kernel = _get_tridiag_raw_kernel(cp)
    threads = 128
    blocks = int((B + threads - 1) // threads)
    kernel(
        (blocks,),
        (threads,),
        (
            lower,
            diag,
            upper,
            rhs,
            cprime_buf,
            dprime_buf,
            out_buf,
            np.int32(B),
            np.int32(n),
        ),
    )
    return out_buf, cprime_buf, dprime_buf

def _cupy_valid_dispersion_mask(theta, cp):
    theta = cp.asarray(theta, dtype=cp.float64)
    finite = cp.all(cp.isfinite(theta), axis=1)

    sigma_star_sq = theta[:, 0]
    m_tail = theta[:, 1]
    gamma_b = theta[:, 2]
    sigma_tilde = theta[:, 3]
    xi_val = theta[:, 4]

    zero_tail_limit = (
        (m_tail >= 0.0) & (m_tail <= MIN_SCALE) &
        (sigma_tilde >= 0.0) & (sigma_tilde <= MIN_SCALE) &
        (xi_val > -1.0) & (xi_val < 0.5)
    )

    valid = finite
    for j, name in enumerate(DISP_PARAM_NAMES):
        lo, hi = DEFAULT_DISP_BOUNDS[name]
        if name in {"m_tail", "sigma_tilde"}:
            valid = valid & cp.where(zero_tail_limit, (theta[:, j] >= 0.0) & (theta[:, j] <= hi), (theta[:, j] >= lo) & (theta[:, j] <= hi))
        else:
            valid = valid & (theta[:, j] >= lo) & (theta[:, j] <= hi)

    valid = valid & (sigma_star_sq > 0.0) & (gamma_b > 0.0)
    valid = valid & cp.where(zero_tail_limit, True, (m_tail > 0.0) & (m_tail < 1.0) & (sigma_tilde > 0.0) & (xi_val > -1.0) & (xi_val < 0.5))
    return valid

def _cupy_selection_vector(x_gpu, cp):
    if SELECTION_TYPE == "linear":
        if B_VAL <= 0:
            return cp.full_like(x_gpu, -S_OUTER, dtype=cp.float64)
        raw_s = S_INNER * (1.0 - cp.abs(x_gpu) / B_VAL)
        return cp.maximum(raw_s, -S_OUTER)
    return cp.where(cp.abs(x_gpu) <= B_VAL, S_INNER, -S_OUTER).astype(cp.float64)

def _cupy_selection_reaction_term(p, s_vec, cp):
    if DOMINANCE_MODE == "dominant":
        return (s_vec[None, :] * p * (1.0 - p) ** 2) / (1.0 + s_vec[None, :] * (2.0 * p - p ** 2))
    return s_vec[None, :] * p * (1.0 - p)

def _cupy_gpd_survival(z, sigma_tilde, xi_val, cp):
    """Vectorized GPD survival on GPU, including xi -> 0 and xi < 0."""
    z = cp.maximum(z, 0.0)
    sigma_tilde = cp.maximum(sigma_tilde, MIN_SCALE)

    exp_surv = cp.exp(-z / sigma_tilde)
    base = 1.0 + xi_val * z / sigma_tilde
    general = cp.where(base > 0.0, cp.power(base, -1.0 / xi_val), 0.0)

    out = cp.where(cp.abs(xi_val) <= XI_LIMIT_EPS, exp_surv, general)
    return cp.clip(out, 0.0, 1.0)


def _cupy_build_gpd_influx_and_ell(theta, valid_mask, cp):
    """
    Fast batched GPU source construction: discretized shifted-GPD tail kernel +
    FFT convolution against the patch source profile.

    This mirrors the restored CPU inference path.  The closed-form R-style GPD
    formulas are still used for expected values; the candidate grid and polish
    likelihoods use this fast FFT approximation.
    """
    theta = cp.asarray(theta, dtype=cp.float64)
    B = int(theta.shape[0])

    m_tail = cp.maximum(theta[:, 1], 0.0)
    gamma_b = theta[:, 2]
    sigma_tilde = cp.maximum(theta[:, 3], MIN_SCALE)
    xi_val = theta[:, 4]

    dist_vec = cp.arange(N, dtype=cp.float64) * float(dx)
    z = dist_vec[None, :] - gamma_b[:, None]
    mask = dist_vec[None, :] > gamma_b[:, None]

    sigma_col = sigma_tilde[:, None]
    xi_col = xi_val[:, None]
    m_col = m_tail[:, None]

    exp_logpdf = -cp.log(sigma_col) - cp.maximum(z, 0.0) / sigma_col

    base = 1.0 + xi_col * cp.maximum(z, 0.0) / sigma_col
    general_logpdf = cp.full((B, N), LOG_UNDERFLOW, dtype=cp.float64)
    general_valid = base > 0.0
    general_logpdf = cp.where(
        general_valid,
        -cp.log(sigma_col) - (1.0 / xi_col + 1.0) * cp.log(cp.maximum(base, MIN_SCALE)),
        LOG_UNDERFLOW
    )

    log_pdf = cp.where(cp.abs(xi_col) <= XI_LIMIT_EPS, exp_logpdf, general_logpdf)
    log_pdf = cp.clip(log_pdf, LOG_UNDERFLOW, LOG_OVERFLOW_GUARD)

    finite_negative_support = cp.where(
        xi_col < -XI_LIMIT_EPS,
        cp.maximum(z, 0.0) < (-sigma_col / xi_col),
        True
    )

    valid_tail = (
        valid_mask[:, None]
        & cp.isfinite(gamma_b[:, None])
        & cp.isfinite(m_col)
        & (m_col > 0.0)
        & cp.isfinite(sigma_col)
        & (sigma_col > 0.0)
        & cp.isfinite(xi_col)
        & (xi_col > -1.0)
        & (xi_col < 0.5)
    )

    k_pos = cp.where(
        mask & finite_negative_support & valid_tail,
        (m_col / 2.0) * cp.exp(log_pdf) * float(dx),
        0.0
    )

    raw_grid_mass = 2.0 * cp.sum(k_pos, axis=1)
    if RENORMALIZE_GPD_TAIL_MASS:
        scale = cp.where(raw_grid_mass > MIN_SCALE, m_tail / raw_grid_mass, 0.0)
        k_pos = k_pos * scale[:, None]

    grid_mass = 2.0 * cp.sum(k_pos, axis=1)
    sigma_tail_proxy_sq = 2.0 * cp.sum((dist_vec[None, :] ** 2) * k_pos, axis=1)
    ell_tail_sq_proxy = cp.where(
        grid_mass > MIN_SCALE,
        sigma_tail_proxy_sq / (2.0 * grid_mass),
        0.0
    )
    ell_tail_sq_proxy = cp.where(
        valid_mask & cp.isfinite(ell_tail_sq_proxy) & (ell_tail_sq_proxy >= 0.0),
        ell_tail_sq_proxy,
        0.0
    )

    L_pad = 2 ** int(np.ceil(np.log2(2 * N - 1)))
    kernel_padded = cp.zeros((B, L_pad), dtype=cp.float64)
    kernel_padded[:, :N] = k_pos
    if N > 1:
        kernel_padded[:, L_pad - (N - 1):] = k_pos[:, 1:][:, ::-1]

    w_P_cpu = get_cached_source_profiles()["w_P"]
    src_pad = cp.zeros(L_pad, dtype=cp.float64)
    src_pad[:N] = cp.asarray(w_P_cpu, dtype=cp.float64)

    kernel_fft = cp.fft.fft(kernel_padded, axis=1)
    src_fft = cp.fft.fft(src_pad)[None, :]
    conv = cp.fft.ifft(kernel_fft * src_fft, axis=1).real
    J_base_vec = conv[:, :N]
    J_base_vec = cp.where(valid_mask[:, None] & cp.isfinite(J_base_vec), J_base_vec, 0.0)

    return J_base_vec.astype(cp.float64, copy=False), ell_tail_sq_proxy.astype(cp.float64, copy=False)

def _cupy_interpolate_observations(p_grid, obs_x, cp):
    obs_x_cpu = np.asarray(obs_x, dtype=np.float64)
    if np.min(obs_x_cpu) < xs[0] or np.max(obs_x_cpu) > xs[-1]:
        raise ValueError("Observed x range outside solver grid. Increase domain_bound.")

    obs_x_gpu = cp.asarray(obs_x_cpu, dtype=cp.float64)
    pos = (obs_x_gpu - float(xs[0])) / float(dx)
    idx0 = cp.floor(pos).astype(cp.int64)
    idx0 = cp.clip(idx0, 0, N - 2)
    frac = pos - idx0.astype(cp.float64)

    p0 = p_grid[:, idx0]
    p1 = p_grid[:, idx0 + 1]
    p_obs = p0 * (1.0 - frac[None, :]) + p1 * frac[None, :]
    return cp.clip(p_obs, 1e-12, 1.0 - 1e-12)

def _cupy_solve_pde_batch(theta, J_base_vec, ell_tail_sq_proxy, valid_mask, cp):
    """
    Batched GPU version of solve_pde_sss_approx.

    The equations, time step, boundary rows, clipping, and convergence tolerances
    match the CPU solver.  Only the backend is changed from SciPy sparse LU to a
    CUDA batched Thomas tridiagonal solve.
    """
    theta = cp.asarray(theta, dtype=cp.float64)
    B = int(theta.shape[0])
    x_gpu = cp.asarray(xs, dtype=cp.float64)
    s_vec = _cupy_selection_vector(x_gpu, cp)
    w_P = cp.where(cp.abs(x_gpu) <= B_VAL, 1.0, 0.0).astype(cp.float64)

    sigma_star_sq = theta[:, 0]
    m_tail = theta[:, 1]
    D_local = cp.maximum(sigma_star_sq / 2.0, 1e-8)
    dx2 = float(dx) ** 2
    dt = 2.0

    p0 = cp.where(cp.abs(x_gpu) <= B_VAL, 1.0, 0.0).astype(cp.float64)
    p_curr = cp.broadcast_to(p0[None, :], (B, N)).copy()
    p_curr = cp.where(valid_mask[:, None], p_curr, 0.0)

    cprime_buf = cp.empty((B, N), dtype=cp.float64)
    dprime_buf = cp.empty((B, N), dtype=cp.float64)
    solve_out_buf = cp.empty((B, N), dtype=cp.float64)

    if SELECTION_TYPE == "asym_step":
        diag_M = (1.0 / dt) + (2.0 * D_local / dx2) + m_tail
        off_M = -D_local / dx2

        for _ in range(2000):
            reac = _cupy_selection_reaction_term(p_curr, s_vec, cp)
            rhs = (1.0 / dt) * p_curr + reac + J_base_vec
            rhs[:, 0] = 0.0
            rhs[:, -1] = 0.0

            p_next, cprime_buf, dprime_buf = _cupy_tridiag_solve_const_batch(
                off_M, diag_M, off_M, rhs, cp,
                cprime_buf=cprime_buf, dprime_buf=dprime_buf, out_buf=solve_out_buf
            )
            p_next = cp.clip(p_next, 0.0, 1.0)
            p_next = cp.where(valid_mask[:, None], p_next, 0.0)

            max_diff = float(cp.asnumpy(cp.max(cp.abs(p_next - p_curr))))
            p_curr, solve_out_buf = p_next, p_curr
            if max_diff < 1e-7:
                break

        return cp.clip(cp.where(valid_mask[:, None], p_curr, cp.nan), 1e-12, 1.0 - 1e-12)

    # General/non-asym-step path: same q/p split as solve_pde_sss_approx.
    diag_A = 1.0 + 2.0 * ell_tail_sq_proxy / dx2
    off_A = -ell_tail_sq_proxy / dx2

    diag_B = (1.0 / dt) + (2.0 * D_local / dx2) + m_tail
    off_B = -D_local / dx2

    q_buf = cp.empty((B, N), dtype=cp.float64)
    cprime_q = cp.empty((B, N), dtype=cp.float64)
    dprime_q = cp.empty((B, N), dtype=cp.float64)

    for _ in range(2000):
        rhs_q = p_curr - w_P[None, :]
        rhs_q[:, 0] = 0.0
        rhs_q[:, -1] = 0.0
        q_curr, cprime_q, dprime_q = _cupy_tridiag_solve_const_batch(
            off_A, diag_A, off_A, rhs_q, cp,
            cprime_buf=cprime_q, dprime_buf=dprime_q, out_buf=q_buf
        )

        reac = _cupy_selection_reaction_term(p_curr, s_vec, cp)
        rhs_p = (1.0 / dt) * p_curr + reac + J_base_vec + m_tail[:, None] * q_curr
        rhs_p[:, 0] = 0.0
        rhs_p[:, -1] = 0.0

        p_next, cprime_buf, dprime_buf = _cupy_tridiag_solve_const_batch(
            off_B, diag_B, off_B, rhs_p, cp,
            cprime_buf=cprime_buf, dprime_buf=dprime_buf, out_buf=solve_out_buf
        )
        p_next = cp.clip(p_next, 0.0, 1.0)
        p_next = cp.where(valid_mask[:, None], p_next, 0.0)

        max_diff = float(cp.asnumpy(cp.max(cp.abs(p_next - p_curr))))
        p_curr, solve_out_buf = p_next, p_curr
        if max_diff < 1e-6:
            break

    return cp.clip(cp.where(valid_mask[:, None], p_curr, cp.nan), 1e-12, 1.0 - 1e-12)

def _gpu_precompute_predictor_block(theta_block, obs_x):
    import cupy as cp

    theta_block = np.asarray(theta_block, dtype=np.float64)
    with cp.cuda.Device():
        theta_gpu = cp.asarray(theta_block, dtype=cp.float64)
        valid_mask = _cupy_valid_dispersion_mask(theta_gpu, cp)

        J_base_vec, ell_tail_sq_proxy = _cupy_build_gpd_influx_and_ell(theta_gpu, valid_mask, cp)
        p_grid = _cupy_solve_pde_batch(theta_gpu, J_base_vec, ell_tail_sq_proxy, valid_mask, cp)
        p_obs = _cupy_interpolate_observations(p_grid, obs_x, cp)
        p_obs = cp.where(valid_mask[:, None], p_obs, cp.nan)
        cp.cuda.Device().synchronize()
        return cp.asnumpy(p_obs).astype(np.float64, copy=False)

def precompute_grid_predictor_matrix_gpu(candidates, obs_x, gpu_batch_size=512):
    import cupy as cp

    candidates = np.asarray(candidates, dtype=np.float64)
    obs_x = np.asarray(obs_x, dtype=np.float64)
    n_candidates = candidates.shape[0]
    P_matrix = np.full((n_candidates, obs_x.shape[0]), np.nan, dtype=np.float64)

    t0 = time.time()
    free_mem, total_mem = cp.cuda.runtime.memGetInfo()
    print(
        f"[Step 1] Pre-computing PDE/SSS grid solutions for {n_candidates} candidates on CUDA GPU "
        f"with gpu_batch_size={int(gpu_batch_size)}..."
    )
    print(f"  GPU memory at start: {free_mem/(1024**3):.2f} GB free / {total_mem/(1024**3):.2f} GB total")
    print("  Solver backend: CuPy FFT + CUDA batched Thomas tridiagonal solve; same SSS equations.")

    completed = 0
    for start, end in chunk_slices(n_candidates, gpu_batch_size):
        block = candidates[start:end, :]
        p_block = _gpu_precompute_predictor_block(block, obs_x)
        P_matrix[start:end, :] = p_block

        completed += p_block.shape[0]
        if completed % max(1, int(gpu_batch_size) * 10) == 0 or completed == n_candidates:
            elapsed = time.time() - t0
            rate = completed / max(elapsed, 1e-12)
            print(f"  GPU pre-computed {completed}/{n_candidates} grids ({rate:.1f} grids/s, elapsed {elapsed:.1f}s)")

        # Release temporary CuPy blocks aggressively between batches.
        cp.get_default_memory_pool().free_all_blocks()

    valid_mask = ~np.isnan(P_matrix).any(axis=1)
    valid_candidates = candidates[valid_mask]
    P_matrix_valid = P_matrix[valid_mask]

    print(f"  -> GPU pre-computation complete. {len(valid_candidates)} valid grid points retained.")
    return valid_candidates, P_matrix_valid

def precompute_grid_predictor_matrix(
    candidates,
    obs_x,
    n_workers,
    chunk_size=64,
    use_gpu=False,
    gpu_batch_size=512
):
    """
    Precompute p(obs_x | theta_grid) for the full candidate grid.

    If CUDA/CuPy is enabled, the candidate GPD kernels, source influx FFTs, and
    SSS/PDE fixed-point solves are computed on the GPU.  If GPU execution fails,
    the original CPU/SciPy implementation is used as a safe fallback.
    """
    if use_gpu:
        try:
            return precompute_grid_predictor_matrix_gpu(
                candidates=candidates,
                obs_x=obs_x,
                gpu_batch_size=gpu_batch_size,
            )
        except Exception as exc:
            print(f"  GPU grid pre-computation failed ({exc}). Falling back to CPU/SciPy pre-computation.")

    return precompute_grid_predictor_matrix_cpu(
        candidates=candidates,
        obs_x=obs_x,
        n_workers=n_workers,
        chunk_size=chunk_size,
    )

def simulate_replicate_batch(curve_x, curve_p, b_val, n_replicates, n_per_site, sample_dx, flank=None, seed0=1000):
    replicate_data = []
    K_matrix = []
    N_matrix = []

    for rep in range(int(n_replicates)):
        obs_df = simulate_binomial_observations_from_curve(
            curve_x    = curve_x,
            curve_p    = curve_p,
            b_val      = b_val,
            n_per_site = n_per_site,
            flank      = flank,
            sample_dx  = sample_dx,
            seed       = int(seed0 + rep)
        )
        replicate_data.append(obs_df)
        K_matrix.append(obs_df["k"].to_numpy(dtype=np.float64))
        N_matrix.append(obs_df["n"].to_numpy(dtype=np.float64))

    return (
        replicate_data,
        np.vstack(K_matrix).astype(np.float64, copy=False),
        np.vstack(N_matrix).astype(np.float64, copy=False)
    )

def get_shared_obs_x_from_replicates(replicate_data, tol=1e-10):
    """Return the common observation grid used by all simulated replicates.

    The replicate data are the source of truth for the likelihood sampling design.
    This makes the grid precomputation automatically adapt to any SAMPLE_FLANK
    and SAMPLE_DX values used to generate the observations.
    """
    if len(replicate_data) == 0:
        raise ValueError("No replicate data were generated.")

    obs_x = replicate_data[0]["x"].to_numpy(dtype=np.float64)
    if obs_x.ndim != 1 or obs_x.size == 0:
        raise ValueError("Replicate 1 has an invalid observation grid.")

    for rep_idx, obs_df in enumerate(replicate_data[1:], start=2):
        rep_x = obs_df["x"].to_numpy(dtype=np.float64)
        if rep_x.shape != obs_x.shape or not np.allclose(rep_x, obs_x, rtol=0.0, atol=tol):
            raise ValueError(
                f"Replicate {rep_idx} does not use the same x sampling grid as replicate 1. "
                "Use one SAMPLE_FLANK and one SAMPLE_DX for a batched likelihood run."
            )

    return obs_x


def validate_grid_likelihood_inputs(P_matrix, K_matrix, N_matrix):
    """Validate candidate-by-site predictions against replicate-by-site counts."""
    P = np.asarray(P_matrix)
    K = np.asarray(K_matrix)
    Nmat = np.asarray(N_matrix)

    if P.ndim != 2:
        raise ValueError(f"P_matrix must be 2D, got shape {P.shape}.")
    if K.ndim != 2 or Nmat.ndim != 2:
        raise ValueError(f"K_matrix and N_matrix must be 2D, got shapes {K.shape} and {Nmat.shape}.")
    if K.shape != Nmat.shape:
        raise ValueError(f"K_matrix and N_matrix shapes differ: {K.shape} vs {Nmat.shape}.")
    if P.shape[1] != K.shape[1]:
        raise ValueError(
            "Internal sampling-grid error: predictor matrix and observations have different "
            f"numbers of sites ({P.shape[1]} vs {K.shape[1]}). The main pipeline should build "
            "obs_x from the generated replicate data before precomputing P_matrix, so this "
            "indicates a manual/custom call reused an old P_matrix. Recompute the predictor "
            "matrix from get_shared_obs_x_from_replicates(replicate_data)."
        )
    if P.shape[0] == 0:
        raise ValueError("No valid grid candidates were retained after precomputation.")

def _grid_best_cpu(P_matrix, candidates, K_matrix, N_matrix, batch_candidates=4096, n_threads=None):
    """
    CPU likelihood evaluation using candidate blocks and a ThreadPool.

    This uses the already-computed P matrix and evaluates all replicates
    together.  Each block computes a BLAS dot product; NumPy releases the GIL,
    so multiple blocks can run concurrently without copying P_matrix to child
    processes.
    """
    P_matrix = np.asarray(P_matrix, dtype=np.float64)
    K = np.asarray(K_matrix, dtype=np.float64)
    Nmat = np.asarray(N_matrix, dtype=np.float64)
    NminusK = Nmat - K

    n_candidates = P_matrix.shape[0]
    n_reps = K.shape[0]
    n_threads = max(1, int(n_threads or _safe_cpu_count()))

    K_T = K.T
    NminusK_T = NminusK.T
    constants = np.sum(gammaln(Nmat + 1.0) - gammaln(K + 1.0) - gammaln(NminusK + 1.0), axis=1)

    def eval_block(start, end):
        P = np.clip(P_matrix[start:end, :], 1e-12, 1.0 - 1e-12)
        logP = np.log(P)
        logQ = np.log1p(-P)

        # Shape: (candidate_batch, n_replicates)
        ll = logP @ K_T + logQ @ NminusK_T
        nll = -ll - constants[None, :]

        local_best = np.argmin(nll, axis=0)
        local_best_nll = nll[local_best, np.arange(n_reps)]
        return start, local_best.astype(np.int64), local_best_nll.astype(np.float64)

    best_nll = np.full(n_reps, np.inf, dtype=np.float64)
    best_idx = np.full(n_reps, -1, dtype=np.int64)
    blocks = list(chunk_slices(n_candidates, batch_candidates))

    t0 = time.time()
    completed = 0
    with ThreadPoolExecutor(max_workers=n_threads) as ex:
        futures = [ex.submit(eval_block, start, end) for start, end in blocks]
        for fut in as_completed(futures):
            start, local_best, local_best_nll = fut.result()
            improved = local_best_nll < best_nll
            best_nll[improved] = local_best_nll[improved]
            best_idx[improved] = start + local_best[improved]

            completed += 1
            if completed % 10 == 0 or completed == len(blocks):
                done_candidates = min(n_candidates, completed * batch_candidates)
                print(f"  CPU likelihood blocks {completed}/{len(blocks)} (~{done_candidates}/{n_candidates} candidates, elapsed {time.time()-t0:.1f}s)")

    return best_idx, best_nll

def _grid_best_gpu(P_matrix, candidates, K_matrix, N_matrix, batch_candidates=32768):
    try:
        import cupy as cp
    except Exception as exc:
        raise RuntimeError(f"CuPy is not available: {exc}")

    device = cp.cuda.Device()
    with device:
        props = cp.cuda.runtime.getDeviceProperties(device.id)
        raw_name = props.get("name", b"unknown")
        gpu_name = raw_name.decode("utf-8", errors="replace") if isinstance(raw_name, bytes) else str(raw_name)
        free_mem, total_mem = cp.cuda.runtime.memGetInfo()
        print(f"  CUDA device {device.id}: {gpu_name} ({free_mem/(1024**3):.2f} GB free / {total_mem/(1024**3):.2f} GB total)")

    P_matrix = np.asarray(P_matrix, dtype=np.float64)
    K_cpu = np.asarray(K_matrix, dtype=np.float64)
    N_cpu = np.asarray(N_matrix, dtype=np.float64)
    NminusK_cpu = N_cpu - K_cpu

    K = cp.asarray(K_cpu)
    NminusK = cp.asarray(NminusK_cpu)
    constants = cp.asarray(
        np.sum(gammaln(N_cpu + 1.0) - gammaln(K_cpu + 1.0) - gammaln(NminusK_cpu + 1.0), axis=1)
    )

    n_candidates = P_matrix.shape[0]
    n_reps = K_cpu.shape[0]
    best_nll = cp.full(n_reps, cp.inf, dtype=cp.float64)
    best_idx = cp.full(n_reps, -1, dtype=cp.int64)

    cp.cuda.Device().synchronize()
    t0 = time.time()

    for start, end in chunk_slices(n_candidates, batch_candidates):
        P = cp.asarray(P_matrix[start:end, :])
        P = cp.clip(P, 1e-12, 1.0 - 1e-12)
        logP = cp.log(P)
        logQ = cp.log1p(-P)

        # Shape: (candidate_batch, n_replicates)
        ll = logP @ K.T + logQ @ NminusK.T
        nll = -ll - constants[None, :]

        block_best_local = cp.argmin(nll, axis=0)
        block_best_nll = nll[block_best_local, cp.arange(n_reps)]

        improved = block_best_nll < best_nll
        best_nll = cp.where(improved, block_best_nll, best_nll)
        best_idx = cp.where(improved, start + block_best_local, best_idx)

        if end == n_candidates or (end // max(1, batch_candidates)) % 10 == 0:
            cp.cuda.Device().synchronize()
            print(f"  GPU likelihood batch {end}/{n_candidates} candidates (elapsed {time.time()-t0:.1f}s)")

        # Let CuPy release temporary block memory sooner.
        del P, logP, logQ, ll, nll, block_best_local, block_best_nll, improved

    cp.cuda.Device().synchronize()
    return cp.asnumpy(best_idx).astype(np.int64), cp.asnumpy(best_nll).astype(np.float64)

def find_best_grid_points_for_replicates(
    P_matrix_valid,
    valid_candidates,
    K_matrix,
    N_matrix,
    use_gpu=True,
    cpu_batch_candidates=4096,
    gpu_batch_candidates=32768,
    cpu_threads=None
):
    """
    Evaluate every grid candidate against every replicate in one batched matrix
    calculation.

    CPU path: uses BLAS matrix multiplication.
    GPU path: uses CuPy if installed and a CUDA GPU is visible.
    """
    validate_grid_likelihood_inputs(P_matrix_valid, K_matrix, N_matrix)

    if use_gpu:
        try:
            print("[Step 2] Evaluating grid likelihoods on CUDA GPU with CuPy...")
            return _grid_best_gpu(
                P_matrix_valid,
                valid_candidates,
                K_matrix,
                N_matrix,
                batch_candidates=gpu_batch_candidates
            )
        except Exception as exc:
            print(f"  GPU path unavailable/failed ({exc}). Falling back to CPU BLAS.")

    print(f"[Step 2] Evaluating grid likelihoods on CPU with vectorized BLAS/threading ({cpu_threads or _safe_cpu_count()} threads)...")
    return _grid_best_cpu(
        P_matrix_valid,
        valid_candidates,
        K_matrix,
        N_matrix,
        batch_candidates=cpu_batch_candidates,
        n_threads=cpu_threads
    )

def build_grid_best_results(best_idx, best_nll, valid_candidates):
    grid_best_results = []
    for rep, idx in enumerate(best_idx):
        best_theta = valid_candidates[int(idx)]
        rep_result = {
            "Replicate": rep + 1,
            "Grid_NLL": float(best_nll[rep])
        }
        rep_result.update({name: float(best_theta[i]) for i, name in enumerate(DISP_PARAM_NAMES)})
        grid_best_results.append(rep_result)
    return grid_best_results


def add_expected_columns_to_replicate_df(final_df, expected_true_theta):
    """Duplicate expected true dispersal-parameter values onto every replicate row."""
    final_df = final_df.copy()
    for name in DISP_PARAM_NAMES:
        final_df[f"expected_{name}"] = float(expected_true_theta[name])
    return final_df

def _polish_worker(args):
    rep_idx, best_theta, best_nll, obs_df = args
    final = polish_best_grid_point_lbfgs(
        best_theta=best_theta,
        best_grid_nll=best_nll,
        obs_df=obs_df,
        bounds_dict=DEFAULT_DISP_BOUNDS,
        maxiter=250
    )

    # LRT null fit: one-parameter local/null model with no long-distance tail.
    start_sigma = float(np.clip(
        final["theta"][DISP_PARAM_NAMES.index("sigma_star_sq")],
        DEFAULT_DISP_BOUNDS["sigma_star_sq"][0],
        DEFAULT_DISP_BOUNDS["sigma_star_sq"][1]
    ))

    res_null = minimize(
        lambda s: null_nll(s[0], obs_df),
        x0=np.array([start_sigma], dtype=float),
        bounds=[DEFAULT_DISP_BOUNDS["sigma_star_sq"]],
        method="L-BFGS-B",
        options={"maxiter": 250, "ftol": 1e-6, "gtol": 1e-5, "disp": False}
    )

    if res_null.success and np.isfinite(res_null.fun):
        null_nll_val = float(res_null.fun)
        null_sigma = float(res_null.x[0])
        null_success = True
    else:
        null_nll_val = null_nll(start_sigma, obs_df)
        null_sigma = start_sigma
        null_success = False

    heavy_nll = float(final["NLL"])
    lrt_stat = max(0.0, 2.0 * (null_nll_val - heavy_nll))
    p_value = float(chi2.sf(lrt_stat, df=4))

    res = {
        "Replicate": rep_idx + 1,
        "Final_NLL": heavy_nll,
        "Success": final["optimizer_success"],
        "Null_NLL": null_nll_val,
        "Null_sigma_star_sq": null_sigma,
        "Null_Success": null_success,
        "LRT": lrt_stat,
        "LRT_df": 4,
        "p_value": p_value
    }
    res.update(theta_array_to_dict(final["theta"]))
    return res

def polish_replicates_parallel(grid_best_results, replicate_data, n_workers):
    polish_tasks = []
    for rep in range(len(grid_best_results)):
        best_theta = np.array([grid_best_results[rep][name] for name in DISP_PARAM_NAMES], dtype=float)
        best_nll = float(grid_best_results[rep]["Grid_NLL"])
        obs_df = replicate_data[rep]
        polish_tasks.append((rep, best_theta, best_nll, obs_df))

    final_results = []
    t2 = time.time()
    ctx = _make_mp_context()
    worker_group_context = get_current_group_context()
    with ProcessPoolExecutor(
        max_workers=int(n_workers),
        mp_context=ctx,
        initializer=_worker_init_group_context,
        initargs=(worker_group_context,),
    ) as ex:
        futures = [ex.submit(_polish_worker, task) for task in polish_tasks]
        for j, fut in enumerate(as_completed(futures), start=1):
            final_results.append(fut.result())
            print(f"  Optimized {j}/{len(polish_tasks)} replicates...")

    print(f"  -> Optimization complete in {time.time()-t2:.1f} seconds!")
    return final_results

def plot_inference_vs_simulation(df_sim_target, mean_p_fit_grid, output_base_name):
    # ==============================================================================
    # STEP 5: GENERATE FINAL INFERENCE VS SIMULATION PLOT
    # ==============================================================================
    if not OUTPUT_PLOTS:
        print("\n[Step 5] Plot output disabled; skipping final inference-vs-simulation plot.")
        return

    print("\n[Step 5] Generating Final Inference vs Simulation 3-Panel Plot...")

    # 1. Prepare DataFrames for plotting
    df_plot_sim = df_sim_target.copy()
    df_plot_sim['curve_type'] = "Simulation (True)"

    df_plot_fit = pd.DataFrame({
        'x': xs,
        'response': mean_p_fit_grid,
        'curve_type': "Mean Fitted Model"
    })

    df_final_plot = pd.concat([df_plot_sim, df_plot_fit], ignore_index=True)

    df_final_plot['curve_type'] = pd.Categorical(
        df_final_plot['curve_type'],
        categories=["Simulation (True)", "Mean Fitted Model"],
        ordered=True
    )

    # 2. Apply log-scale region logic
    df_final_plot['region_label'] = df_final_plot['x'].apply(lambda x: get_region(x, B_VAL))
    df_final_plot['response_plot'] = df_final_plot.apply(lambda row: get_response_plot(row['x'], row['response'], B_VAL), axis=1)

    df_log_final = df_final_plot.dropna(subset=['region_label']).copy()
    df_log_final = df_log_final[df_log_final['response_plot'] > TAIL_PLOT_MIN_RESPONSE]

    if TAIL_PLOT_MAX_X_EXTERIOR is not None:
        df_log_final = df_log_final[~((df_log_final['region_label'].str.contains("Exterior")) & (df_log_final['x'] > TAIL_PLOT_MAX_X_EXTERIOR))]

    df_int_final = df_log_final[df_log_final['region_label'].str.contains("Interior")]
    df_ext_final = df_log_final[df_log_final['region_label'].str.contains("Exterior")]

    # 3. Generate the Plot
    colors_final = {"Simulation (True)": "black", "Mean Fitted Model": "#E41A1C"}
    linestyles_final = {"Simulation (True)": "-", "Mean Fitted Model": "--"}
    linewidths_final = {"Simulation (True)": 1.5, "Mean Fitted Model": 2.0}

    fig2 = plt.figure(figsize=(10, 8))
    gs2 = GridSpec(2, 2, height_ratios=[1.5, 1])

    # --- Panel A: Full Spatial Cline ---
    ax2_A = fig2.add_subplot(gs2[0, :])
    ax2_A.set_xlim(-B_VAL * 2, B_VAL * 2)
    ax2_A.set_ylim(0, 1)
    ax2_A.axhline(y=S_OUTER / (S_INNER + S_OUTER), color="lightgray", linewidth=1)

    grad_x_final = np.linspace(-B_VAL * 3, B_VAL * 3, 1000)
    grad_s_final = get_selection_vec(grad_x_final, S_INNER, S_OUTER, B_VAL, SELECTION_TYPE)
    grad_s_norm_final = (grad_s_final + S_OUTER) / (S_INNER + S_OUTER)
    ax2_A.plot(grad_x_final, grad_s_norm_final, color="gray", linestyle=":", linewidth=1.5, alpha=0.8)

    for ctype, group in df_final_plot.groupby('curve_type'):
        ax2_A.plot(group['x'], group['response'], color=colors_final[ctype],
                  linestyle=linestyles_final[ctype], linewidth=linewidths_final[ctype], label=ctype)

    ax2_A.set_title(f"Inference Fit vs Simulation (2b = {B_VAL * 2})", fontweight='bold')
    ax2_A.set_xlabel("Distance from patch center (x)")
    ax2_A.set_ylabel("Allele frequency p(x)")

    ax2_A2 = ax2_A.twinx()
    ax2_A2.set_ylim(-S_OUTER, S_INNER)
    ax2_A2.set_yticks([-S_OUTER, 0, S_INNER])
    ax2_A2.set_ylabel("Selection gradient s(x)", color="gray")
    ax2_A2.tick_params(axis='y', colors='gray')

    handles2, labels2 = ax2_A.get_legend_handles_labels()
    ax2_A.legend(handles2, labels2, loc='upper right')

    # --- Panel B: Interior Half ---
    ax2_B = fig2.add_subplot(gs2[1, 0])
    for ctype, group in df_int_final.groupby('curve_type'):
        ax2_B.plot(group['x'], group['response_plot'], color=colors_final[ctype],
                  linestyle=linestyles_final[ctype], linewidth=linewidths_final[ctype])
    ax2_B.set_yscale('log')
    ax2_B.set_title("Interior half (0 < x < b)", fontweight='bold', fontsize=10)
    ax2_B.set_xlabel("Spatial position x")
    ax2_B.set_ylabel("1 - p(x), log scale")

    # --- Panel C: Exterior Tail ---
    ax2_C = fig2.add_subplot(gs2[1, 1])
    for ctype, group in df_ext_final.groupby('curve_type'):
        ax2_C.plot(group['x'], group['response_plot'], color=colors_final[ctype],
                  linestyle=linestyles_final[ctype], linewidth=linewidths_final[ctype])
    ax2_C.set_yscale('log')
    ax2_C.set_title("Exterior tail (x >= b)", fontweight='bold', fontsize=10)
    ax2_C.set_xlabel("Spatial position x")
    ax2_C.set_ylabel("p(x), log scale")

    plt.tight_layout()

    out_prefix_fit = f"plot_inference_vs_sim_{output_base_name}"
    plt.savefig(f"{out_prefix_fit}.pdf", format='pdf', bbox_inches='tight')
    print(f"Successfully saved 3-panel inference plot to: {out_prefix_fit}.pdf")
    plt.show()


def run_distinct_inference_for_target(
    target_index,
    target_meta,
    output_base_name,
    df_csic_target,
    df_sim_target,
    expected_true_theta,
    shared_obs_x,
    valid_candidates,
    P_matrix_valid,
    n_replicates,
    n_workers,
    sample_dx,
    sample_flank,
    n_samples_per_site,
    use_gpu_likelihood,
    cpu_likelihood_batch_candidates,
    gpu_likelihood_batch_candidates
):
    print("\n====================================================")
    print(f"TARGET {target_index} DISTINCT INFERENCE RUN")
    print("====================================================")
    print(f"Target File: {target_meta['csv_file']}")
    print(f"Output base: {output_base_name}")
    print(f"Target c:    {target_meta['c_val']}")
    print(f"Target type: {target_meta['target_fatness_label']}")
    print("This target uses the shared parameter grid and shared precomputed predictor matrix.")
    print("Optimization/polishing is still distinct for this target's own binomial replicates.")
    print("====================================================")

    print("\n[Step 2] Generating all replicates...")
    t1 = time.time()
    replicate_data, K_matrix, N_matrix = simulate_replicate_batch(
        curve_x      = df_csic_target["x"].to_numpy(dtype=float),
        curve_p      = df_csic_target["response"].to_numpy(dtype=float),
        b_val        = B_VAL,
        n_replicates = n_replicates,
        n_per_site   = n_samples_per_site,
        sample_dx    = sample_dx,
        flank        = sample_flank,
        seed0        = 1000 + (target_index - 1) * 100000
    )

    obs_x_this_target = get_shared_obs_x_from_replicates(replicate_data)
    if len(obs_x_this_target) != len(shared_obs_x) or not np.allclose(obs_x_this_target, shared_obs_x, rtol=0.0, atol=1e-10):
        raise ValueError(
            "Replicate sampling grid for this target does not match the shared grid. "
            "This should not happen if both targets use the same B_VAL, SAMPLE_FLANK, and SAMPLE_DX."
        )

    print(f"  -> Generated {n_replicates} binomial replicates in {time.time()-t1:.2f} seconds.")
    print(f"  -> Sampling range: [{obs_x_this_target[0]:.6g}, {obs_x_this_target[-1]:.6g}]")
    print(f"  -> Sampling sites per replicate: {len(obs_x_this_target)}")

    print("\n[Step 2c] Performing batched grid likelihood evaluation across all replicates...")
    t1b = time.time()
    best_idx, best_nll = find_best_grid_points_for_replicates(
        P_matrix_valid=P_matrix_valid,
        valid_candidates=valid_candidates,
        K_matrix=K_matrix,
        N_matrix=N_matrix,
        use_gpu=use_gpu_likelihood,
        cpu_batch_candidates=cpu_likelihood_batch_candidates,
        gpu_batch_candidates=gpu_likelihood_batch_candidates,
        cpu_threads=n_workers
    )
    grid_best_results = build_grid_best_results(best_idx, best_nll, valid_candidates)
    print(f"  -> All {n_replicates} replicates evaluated against grid in {time.time()-t1b:.2f} seconds!")

    grid_df = pd.DataFrame(grid_best_results)

    print("\n====================================================")
    print(f"PHASE 1 SUMMARY: GRID-ONLY INFERENCE — TARGET {target_index}")
    print("====================================================")
    mean_grid = grid_df[DISP_PARAM_NAMES].mean()

    summary_data_grid = []
    for name in DISP_PARAM_NAMES:
        summary_data_grid.append({
            "Parameter": name,
            "True_Value": expected_true_theta[name],
            "Grid_Mean": mean_grid[name],
            "Grid_Bias": mean_grid[name] - expected_true_theta[name]
        })
    print(pd.DataFrame(summary_data_grid).to_string(index=False))

    print("\n[Step 3] Launching Parallel L-BFGS-B Optimization from best grid points...")
    final_results = polish_replicates_parallel(
        grid_best_results=grid_best_results,
        replicate_data=replicate_data,
        n_workers=min(n_workers, n_replicates)
    )

    final_df = pd.DataFrame(final_results).sort_values("Replicate").reset_index(drop=True)
    final_df = add_expected_columns_to_replicate_df(final_df, expected_true_theta)

    print("\n====================================================")
    print(f"PHASE 2 SUMMARY: POST-OPTIMIZATION INFERENCE — TARGET {target_index}")
    print("====================================================")
    mean_opt = final_df[DISP_PARAM_NAMES].mean()
    std_opt = final_df[DISP_PARAM_NAMES].std()

    summary_data_final = []
    for name in DISP_PARAM_NAMES:
        true_val = expected_true_theta[name]
        inferred_avg = mean_opt[name]
        bias = inferred_avg - true_val
        summary_data_final.append({
            "Parameter": name,
            "True_Value": true_val,
            "Optimized_Mean": inferred_avg,
            "Std_Dev": std_opt[name],
            "Absolute_Bias": bias
        })

    final_comparison_df = pd.DataFrame(summary_data_final)
    print(final_comparison_df.to_string(index=False))

    print("\n=== LIKELIHOOD RATIO TEST SUMMARY ===")
    mean_lrt = final_df["LRT"].mean()
    mean_pval = final_df["p_value"].mean()
    sig_count = (final_df["p_value"] < 0.05).sum()
    print(f"Mean LRT Statistic:     {mean_lrt:.4f}")
    print(f"LRT degrees of freedom: 4")
    print(f"Mean P-value:           {mean_pval:.4e}")
    print(f"Replicates w/ p < 0.05: {sig_count} / {n_replicates}")

    out_csv = f"replicate_study_final_parameters_{output_base_name}.csv"
    final_df.to_csv(out_csv, index=False)
    print(f"\nDetailed results saved to '{out_csv}'")

    if target_index == 1:
        # Compatibility copy preserving the original single-target output filename.
        final_df.to_csv("replicate_study_final_parameters.csv", index=False)
        print("Compatibility copy saved to 'replicate_study_final_parameters.csv'")

    # 1. Generate the mean fitted curve across the spatial grid
    mean_opt_theta = np.array([mean_opt[name] for name in DISP_PARAM_NAMES], dtype=float)
    _, mean_p_fit_grid = predict_sample_p_for_dispersion(mean_opt_theta, shared_obs_x)

    plot_inference_vs_simulation(
        df_sim_target=df_sim_target,
        mean_p_fit_grid=mean_p_fit_grid,
        output_base_name=output_base_name
    )

    return {
        "target_index": target_index,
        "target_file": target_meta["csv_file"],
        "file_name": os.path.basename(target_meta["csv_file"]),
        "group_label": target_meta["group_label"],
        "b_val": target_meta["b_val"],
        "s_inner": target_meta["s_inner"],
        "s_outer": target_meta["s_outer"],
        "c_val": target_meta["c_val"],
        "kernel": target_meta["kernel"],
        "output_base_name": output_base_name,
        "expected_true_theta": expected_true_theta,
        "grid_df": grid_df,
        "final_df": final_df,
        "final_comparison_df": final_comparison_df
    }


def build_replicate_parameter_summary_table(all_target_results):
    """
    Build the requested replicate-level parameter table.

    Each row is unique by file_name + Replicate.  For every dispersal parameter,
    the table includes:
      - expected_<parameter>: the expected true value for that file/model
      - optimized_<parameter>: the replicate-specific optimized value
      - optimized_mean_<parameter>: the file-level mean across replicates
      - optimized_sd_<parameter>: the file-level standard deviation across replicates
    """
    rows = []

    for result in all_target_results:
        final_df = result["final_df"].copy()
        expected = result["expected_true_theta"]
        mean_opt = final_df[DISP_PARAM_NAMES].mean()
        std_opt = final_df[DISP_PARAM_NAMES].std()

        for _, row in final_df.iterrows():
            out = {
                "file_name": result["file_name"],
                "file_path": result["target_file"],
                "group_label": result["group_label"],
                "b_val": result["b_val"],
                "s_inner": result["s_inner"],
                "s_outer": result["s_outer"],
                "kernel": result["kernel"],
                "c_val": result["c_val"],
                "Replicate": int(row["Replicate"]),
                "Final_NLL": float(row["Final_NLL"]),
                "Null_NLL": float(row["Null_NLL"]),
                "LRT": float(row["LRT"]),
                "p_value": float(row["p_value"]),
            }

            for name in DISP_PARAM_NAMES:
                out[f"expected_{name}"] = float(expected[name])
                out[f"optimized_{name}"] = float(row[name])
                out[f"optimized_mean_{name}"] = float(mean_opt[name])
                out[f"optimized_sd_{name}"] = float(std_opt[name])

            rows.append(out)

    summary_df = pd.DataFrame(rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values(["group_label", "file_name", "Replicate"]).reset_index(drop=True)
    return summary_df


if __name__ == "__main__":
    mp.freeze_support()
    validate_inputs_and_print_header()

    # ==============================================================================
    # REPLICATE STUDY CONFIGURATION
    # ==============================================================================
    N_REPLICATES = 1000
    N_GRID_CANDIDATES = 100000
    N_WORKERS = _safe_cpu_count()          # full CPU by default
    GRID_CHUNK_SIZE = 64                   # solver candidates per CPU task
    SAMPLE_DX = 1                        # distance between sampled sites
    SAMPLE_FLANK = 40.0                    # sample from -b-SAMPLE_FLANK to +b+SAMPLE_FLANK
    N_SAMPLES_PER_SITE = 104             # sampled chromosomes/individuals per site
    GRID_SPREAD_FACTOR = 0.5               # requested per-file spread before group-level bound union

    # GPU acceleration switches.  The grid-solution precompute now has a CUDA
    # implementation of the same SSS/PDE fixed-point equations.  If CUDA/CuPy is
    # unavailable or fails at runtime, the original CPU/SciPy path is used.
    USE_GPU_FOR_GRID_PRECOMPUTE = True
    USE_GPU_FOR_GRID_LIKELIHOOD = True

    # Keep this conservative on consumer GPUs. Increase to 1024/2048 only if GPU
    # memory is comfortable. If you hit out-of-memory, lower it to 128 or 256.
    GPU_PRECOMPUTE_BATCH_CANDIDATES = 512

    CPU_LIKELIHOOD_BATCH_CANDIDATES = 4096
    GPU_LIKELIHOOD_BATCH_CANDIDATES = 32768

    GPU_PRECOMPUTE_ACTIVE, GPU_LIKELIHOOD_ACTIVE, CUDA_STATUS = print_hardware_execution_banner(
        n_workers=N_WORKERS,
        use_gpu_precompute_requested=USE_GPU_FOR_GRID_PRECOMPUTE,
        use_gpu_likelihood_requested=USE_GPU_FOR_GRID_LIKELIHOOD
    )

    grouped_targets = group_targets_by_b_and_s(TARGET_METADATA)
    all_target_results = []
    seen_base_names = {}

    for target_global_index, meta in enumerate(TARGET_METADATA, start=1):
        meta["target_index"] = target_global_index

    print("\n====================================================")
    print(f"FAST GROUPED REPLICATE STUDY: {N_REPLICATES} REPLICATES PER FILE")
    print(f"Configured sampling: SAMPLE_FLANK={SAMPLE_FLANK}, SAMPLE_DX={SAMPLE_DX}")
    print(f"Per-file focused-grid spread before group merge: {GRID_SPREAD_FACTOR}")
    print("One shared grid is built per parsed b/s group, then reused for each file in that group.")
    print("Each file still gets distinct binomial replicates and distinct optimization/polishing.")
    print("====================================================")

    for group_index, (group_key, group_metas) in enumerate(grouped_targets, start=1):
        group_reference = group_metas[0]
        set_group_context_from_metadata(group_reference)

        print("\n====================================================")
        print(f"BEGIN B/S GROUP {group_index}/{len(grouped_targets)}")
        print("====================================================")
        print(f"Group label: {group_reference['group_label']}")
        print(f"Files in group: {len(group_metas)}")
        print(f"b={B_VAL}, S_INNER={S_INNER}, S_OUTER={S_OUTER}")
        print("====================================================")

        # ----------------------------------------------------------------------
        # Forward curves and original 3-panel diagnostic plots for each file.
        # ----------------------------------------------------------------------
        target_runs = []
        for target_meta in group_metas:
            target_index = target_meta["target_index"]

            print("\n====================================================")
            print(f"FORWARD CURVES AND DIAGNOSTIC PLOT — TARGET {target_index} | GROUP {group_index}")
            print("====================================================")

            # Keep the group context explicit in case a previous operation changed globals.
            set_group_context_from_metadata(target_meta, quiet=True)

            base_name = target_meta["base_name"]
            seen_base_names[base_name] = seen_base_names.get(base_name, 0) + 1
            output_base_name = base_name if seen_base_names[base_name] == 1 else f"{base_name}_target{target_index}"

            df_csic_target, df_csic_normal, df_sim_target, df_sim_normal = build_forward_solution_dataframes(target_meta)
            base_name = plot_forward_comparison(
                df_csic_target,
                df_csic_normal,
                df_sim_target,
                df_sim_normal,
                target_meta=target_meta,
                output_base_name=output_base_name
            )

            target_runs.append({
                "target_index": target_index,
                "target_meta": target_meta,
                "output_base_name": output_base_name,
                "df_csic_target": df_csic_target,
                "df_sim_target": df_sim_target,
                "base_name": base_name,
            })

        # ----------------------------------------------------------------------
        # Expected parameters and one group-level shared grid.
        # ----------------------------------------------------------------------
        expected_true_theta_by_target = []

        for run in target_runs:
            target_index = run["target_index"]
            target_meta = run["target_meta"]

            set_group_context_from_metadata(target_meta, quiet=True)

            print(f"\n[Step 0] Calculating Exact Expected True Parameters from Target {target_index} Model...")
            expected_true_theta = compute_expected_true_theta_for_target(target_meta)
            run["expected_true_theta"] = expected_true_theta
            expected_true_theta_by_target.append(expected_true_theta)
            print(pd.DataFrame([expected_true_theta]).to_string(index=False))

            print(f"\n[Step 0b] Checking zero-tail solver boundary for Target {target_index} (m_tail=0, sigma_tilde=0, xi=0)...")
            zero_tail_check = check_zero_tail_limit_solver(expected_true_theta["sigma_star_sq"])
            print(pd.DataFrame([zero_tail_check]).to_string(index=False))

        shared_focused_bounds, per_target_focused_bounds = merge_focused_bounds_for_targets(
            expected_theta_by_target=expected_true_theta_by_target,
            bounds_dict=DEFAULT_DISP_BOUNDS,
            spread_factor=GRID_SPREAD_FACTOR
        )

        for run, target_bounds in zip(target_runs, per_target_focused_bounds):
            print_bounds_table(
                f"\n[Step 0c] Target {run['target_index']} focused grid bounds before group merge:",
                target_bounds
            )

        print_bounds_table(
            f"\n[Step 0d] Shared focused grid bounds used for GROUP {group_index} ({group_reference['group_label']}):",
            shared_focused_bounds
        )

        print("\n====================================================")
        print(f"GROUP {group_index} GRID AND REPLICATE STUDY")
        print(f"Configured sampling: SAMPLE_FLANK={SAMPLE_FLANK}, SAMPLE_DX={SAMPLE_DX}")
        print("The same replicate x-grid is used as the source of truth for this group's grid precomputation.")
        print("Each file gets distinct binomial replicates and distinct optimization/polishing.")
        print("====================================================")

        set_group_context_from_metadata(group_reference, quiet=True)
        shared_obs_x = make_sampling_sites(b_val=B_VAL, flank=SAMPLE_FLANK, sample_dx=SAMPLE_DX)
        print(f"  -> Group sampling range: [{shared_obs_x[0]:.6g}, {shared_obs_x[-1]:.6g}]")
        print(f"  -> Group sampling sites per replicate: {len(shared_obs_x)}")

        print(f"\n[Step 1] Generating dense shared grid for group {group_index} ({N_GRID_CANDIDATES} candidates)...")
        candidates = make_dense_localized_grid(
            expected_theta=expected_true_theta_by_target[0],
            n_candidates=N_GRID_CANDIDATES,
            bounds_dict=DEFAULT_DISP_BOUNDS,
            seed=120 + group_index - 1,
            focused_bounds_override=shared_focused_bounds
        )

        print("\n[Step 2b] Pre-computing shared grid predictor matrix on the group replicate sampling grid...")
        valid_candidates, P_matrix_valid = precompute_grid_predictor_matrix(
            candidates=candidates,
            obs_x=shared_obs_x,
            n_workers=N_WORKERS,
            chunk_size=GRID_CHUNK_SIZE,
            use_gpu=GPU_PRECOMPUTE_ACTIVE,
            gpu_batch_size=GPU_PRECOMPUTE_BATCH_CANDIDATES
        )

        # ----------------------------------------------------------------------
        # Distinct inference for each file in this group using the shared group grid.
        # ----------------------------------------------------------------------
        for run in target_runs:
            set_group_context_from_metadata(run["target_meta"], quiet=True)

            result = run_distinct_inference_for_target(
                target_index=run["target_index"],
                target_meta=run["target_meta"],
                output_base_name=run["output_base_name"],
                df_csic_target=run["df_csic_target"],
                df_sim_target=run["df_sim_target"],
                expected_true_theta=run["expected_true_theta"],
                shared_obs_x=shared_obs_x,
                valid_candidates=valid_candidates,
                P_matrix_valid=P_matrix_valid,
                n_replicates=N_REPLICATES,
                n_workers=N_WORKERS,
                sample_dx=SAMPLE_DX,
                sample_flank=SAMPLE_FLANK,
                n_samples_per_site=N_SAMPLES_PER_SITE,
                use_gpu_likelihood=GPU_LIKELIHOOD_ACTIVE,
                cpu_likelihood_batch_candidates=CPU_LIKELIHOOD_BATCH_CANDIDATES,
                gpu_likelihood_batch_candidates=GPU_LIKELIHOOD_BATCH_CANDIDATES
            )
            result["group_index"] = group_index
            all_target_results.append(result)

        print("\n====================================================")
        print(f"B/S GROUP {group_index} COMPLETE")
        print("====================================================")

    # --------------------------------------------------------------------------
    # Requested combined replicate-level table across all files.
    # --------------------------------------------------------------------------
    combined_summary_df = build_replicate_parameter_summary_table(all_target_results)
    combined_summary_csv = "all_files_replicate_parameter_summary.csv"
    combined_summary_df.to_csv(combined_summary_csv, index=False)

    print("\n====================================================")
    print("ALL TARGET INFERENCE RUNS COMPLETE")
    print("====================================================")
    for result in all_target_results:
        print(
            f"Target {result['target_index']}: "
            f"{result['target_file']} -> replicate_study_final_parameters_{result['output_base_name']}.csv"
        )

    print("\n====================================================")
    print("COMBINED REPLICATE PARAMETER SUMMARY TABLE")
    print("====================================================")
    print(f"Rows: {len(combined_summary_df)}")
    print(f"Saved to: {combined_summary_csv}")
    if len(combined_summary_df) > 0:
        preview_cols = ["file_name", "group_label", "Replicate"]
        for name in DISP_PARAM_NAMES:
            preview_cols.extend([f"expected_{name}", f"optimized_{name}", f"optimized_mean_{name}", f"optimized_sd_{name}"])
        print(combined_summary_df[preview_cols].head(min(10, len(combined_summary_df))).to_string(index=False))

