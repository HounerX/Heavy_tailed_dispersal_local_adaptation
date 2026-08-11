# GPD proxy SSS approximation

library(ggplot2)
library(dplyr)
library(tidyr)
library(patchwork)
library(Matrix)

# ==============================================================================
# 0. CONFIGURATION
# ==============================================================================
file_sims <- "./dominant///"

SOLVER_TYPE <- "sss_approx"
if (!identical(SOLVER_TYPE, "sss_approx")) {
  stop("This script is configured for the SSS approximation solver only.")
}

# Options: "asym_step", "sigmoid"
SELECTION_TYPE <- "asym_step"

# Used only when SELECTION_TYPE is "asym_step".
# Options: "hard_donor", "local_cline"
STEP_DONOR_MODE <- "hard_donor"
if (!STEP_DONOR_MODE %in% c("hard_donor", "local_cline")) {
  stop("STEP_DONOR_MODE must be either 'hard_donor' or 'local_cline'.")
}

SIGMOID_K <- 0.38

b_seq <- c(0:20)
profile_bs <- c(6,20)

zoom_in=FALSE

s1 <- 0.05
s2 <- 0.05

DOMINANCE_MODE <- "dominant"
if (!DOMINANCE_MODE %in% c("additive", "dominant")) {
  stop("DOMINANCE_MODE must be either 'additive' or 'dominant'.")
}

DOMINANT_REACTION_FORM <- "cpp_euler"
if (!DOMINANT_REACTION_FORM %in% c("cpp_euler", "exact_viability")) {
  stop("DOMINANT_REACTION_FORM must be either 'cpp_euler' or 'exact_viability'.")
}

KERNEL <- "dexp"
if (!KERNEL %in% c("dexp", "dweibull")) {
  stop("KERNEL must be either 'dexp' or 'dweibull'.")
}
kernel_prefix <- ifelse(KERNEL == "dweibull", "dweibull", "dexp")
kernel_label  <- ifelse(KERNEL == "dweibull", "Weibull", "Stretched exponential")
CENTER_ZOOM_MIN_2B <- 30

fatness_vals  <- c(0.2,0.3)
fatness_codes <- c("c0.2","c0.3")

S_INNER <- s1
S_OUTER <- s2

# Plot dimensions (inches)
PLOT_4PANEL_WIDTH  <- 11
PLOT_4PANEL_HEIGHT <- 8


# ==============================================================================
# 1. MATH HELPERS & SSS SOLVER
# ==============================================================================
domain_bound <- 250
dx <- 0.25

NORMAL_CODE <- "c2"
NORMAL_CVAL <- 2

parse_c_from_code <- function(code) as.numeric(sub("^c", "", code))

# Legend labels
fatness_label_from_code <- function(code) {
  if (code == NORMAL_CODE) {
    "Normal"
  } else {
    paste0(kernel_label, " (c=", sub("^c", "", code), ")")
  }
}

double_exponential_1 <- function(x, c, alpha, moment, kernel_type = KERNEL) {
  moment_x <- x^moment
  if (kernel_type == "dweibull") {
    x_abs <- abs(x) + 1e-12
    inner <- x_abs / alpha
    dens  <- (c / alpha) * (inner^(c - 1)) * exp(-(inner^c)) / 2
    return(moment_x * dens)
  } else {
    dens <- (c / (2 * alpha * gamma(1 / c))) * exp(-abs(x / alpha)^c)
    return(moment_x * dens)
  }
}


solve_alpha_unit_variance <- function(c, kernel_type = KERNEL) {
  if (kernel_type == "dweibull") {
    return(1 / sqrt(gamma(1 + 2 / c)))
  } else {
    return(sqrt(gamma(1 / c) / gamma(3 / c)))
  }
}

get_mass_analytic <- function(L, R, c, alpha, kernel_type = KERNEL) {
  if (kernel_type == "dweibull") {
    cdf_sym <- function(x) {
      ax <- abs(x)
      tail_term <- exp(-(ax / alpha)^c)
      ifelse(x >= 0, 1 - 0.5 * tail_term, 0.5 * tail_term)
    }
    return(cdf_sym(R) - cdf_sym(L))
  } else {
    cdf_R <- 0.5 + 0.5 * sign(R) * pgamma(abs(R / alpha)^c, shape = 1 / c)
    cdf_L <- 0.5 + 0.5 * sign(L) * pgamma(abs(L / alpha)^c, shape = 1 / c)
    return(cdf_R - cdf_L)
  }
}

objective <- function(thex, alpha, target, c, moment, kernel_type = KERNEL) {
  val <- integrate(
    double_exponential_1, lower = -thex, upper =  thex,
    c = c, alpha = alpha, moment = moment, kernel_type = kernel_type,
    rel.tol = .Machine$double.eps^0.10, subdivisions = 2000L
  )$value
  (val - target)^2
}

find_gamma_cutoff <- function(c_param, alpha_val, kernel_type = KERNEL) {
  opt <- optimize(
    f = objective, interval = c(1e-6, 500), alpha = alpha_val,
    target = 3, c = c_param, moment = 4, kernel_type = kernel_type
  )
  opt$minimum
}

get_selection_vec <- function(grid_x, s_in, s_out, b_val, type) {
  s_out_mag <- abs(s_out)
  if (type == "sigmoid") {
    if (b_val <= 0) return(rep(-s_out_mag, length(grid_x)))
    in_mag  <- max(s_in, 1e-12)
    out_mag <- max(s_out_mag, 1e-12)
    shift   <- log(out_mag / in_mag)
    z       <- SIGMOID_K * (abs(grid_x) - b_val) - shift
    fraction <- ifelse(z >= 0, 1.0 / (1.0 + exp(-z)), exp(z) / (1.0 + exp(z)))
    return(s_in + (-s_out_mag - s_in) * fraction)
  } else {
    return(ifelse(abs(grid_x) <= b_val, s_in, -s_out_mag))
  }
}

selection_reaction_term <- function(p, s_val) {
  if (DOMINANCE_MODE == "dominant") {
    if (DOMINANT_REACTION_FORM == "cpp_euler") {
      return(s_val * p * (1 - p)^2)
    }
    return((s_val * p * (1 - p)^2) / (1 + s_val * (2 * p - p^2)))
  } else {
    return(s_val * p * (1 - p))
  }
}

compute_tail_moments <- function(c_param, alpha_val, gamma_b, kernel_type = KERNEL) {
  sigma_global_val <- 1.0
  sigma_star_sq_val <- integrate(
    double_exponential_1, lower = -gamma_b, upper =  gamma_b,
    c = c_param, alpha = alpha_val, moment = 2, kernel_type = kernel_type,
    rel.tol = .Machine$double.eps^0.10, subdivisions = 2000L
  )$value
  
  mass_local <- get_mass_analytic(-gamma_b, gamma_b, c_param, alpha_val, kernel_type)
  m_tail <- max(0, 1 - mass_local)
  sigma_tail_sq_val <- max(0, sigma_global_val - sigma_star_sq_val)
  ell_tail_sq <- if (m_tail > 1e-12) sigma_tail_sq_val / (2 * m_tail) else 0
  
  list(sigma_global = sigma_global_val, sigma_star_sq = sigma_star_sq_val, 
       m_tail = m_tail, sigma_tail_sq = sigma_tail_sq_val, ell_tail_sq = ell_tail_sq)
}

make_gpd_positive_kernel <- function(c_param, alpha_val, gamma_b, m_tail, dx, N, kernel_type) { 
  dist_vec <- (0:(N - 1)) * dx
  k_pos <- rep(0, N)
  
  # Match the GPD scale at the cutoff.
  if (kernel_type == "dweibull") {
    lambda <- abs((c_param - 1) / gamma_b - (c_param / alpha_val) * (gamma_b / alpha_val)^(c_param - 1))
  } else {
    lambda <- (c_param / alpha_val) * (gamma_b / alpha_val)^(c_param - 1)
  }
  
  scale_param <- 1.0 / lambda
  
  # Match the GPD shape.
  shape_param <- 1.0 - c_param
  
  for (i in 1:N) {
    z_left <- max(0, dist_vec[i] - dx/2)
    z_right <- dist_vec[i] + dx/2
    
    if (z_right > gamma_b) {
      eff_left <- max(gamma_b, z_left)
      eff_right <- z_right
      
      y_left <- eff_left - gamma_b
      y_right <- eff_right - gamma_b
      
      gpd_cdf <- function(y) {
        if (abs(shape_param) < 1e-6) {
          1 - exp(-y / scale_param)
        } else {
          1 - (1 + shape_param * y / scale_param)^(-1 / shape_param)
        }
      }
      
      mass_in_bin <- (m_tail / 2) * (gpd_cdf(y_right) - gpd_cdf(y_left))
      k_pos[i] <- mass_in_bin
    }
  }
  list(k_pos = k_pos, dist_vec = dist_vec, grid_mass = 2 * sum(k_pos), scale = scale_param, shape = shape_param)
}

gpd_survival_excess <- function(z, scale_param, shape_param) {
  z <- pmax(z, 0)
  
  if (abs(shape_param) < 1e-6) {
    return(exp(-z / scale_param))
  }
  
  base <- 1 + shape_param * z / scale_param
  ans <- numeric(length(z))
  valid <- base > 0
  ans[valid] <- base[valid]^(-1 / shape_param)
  ans
}

gpd_patch_influx_closed <- function(grid_x, b_val, gamma_b, m_tail,
                                    scale_param, shape_param) {
  # Closed-form GPD influx from a hard donor.
  if (
    b_val <= 0 ||
    !is.finite(gamma_b) ||
    !is.finite(m_tail) ||
    m_tail <= 1e-12
  ) {
    return(rep(0, length(grid_x)))
  }
  
  Lx <- pmin(b_val, grid_x - gamma_b)
  Rx <- pmax(-b_val, grid_x + gamma_b)
  
  left_term <- numeric(length(grid_x))
  use_left <- Lx >= -b_val
  if (any(use_left)) {
    z_near <- pmax(0, grid_x[use_left] - Lx[use_left] - gamma_b)
    z_far  <- pmax(0, grid_x[use_left] + b_val - gamma_b)
    left_term[use_left] <- (m_tail / 2) * (
      gpd_survival_excess(z_near, scale_param, shape_param) -
        gpd_survival_excess(z_far, scale_param, shape_param)
    )
  }
  
  right_term <- numeric(length(grid_x))
  use_right <- Rx <= b_val
  if (any(use_right)) {
    z_near <- pmax(0, Rx[use_right] - grid_x[use_right] - gamma_b)
    z_far  <- pmax(0, b_val - grid_x[use_right] - gamma_b)
    right_term[use_right] <- (m_tail / 2) * (
      gpd_survival_excess(z_near, scale_param, shape_param) -
        gpd_survival_excess(z_far, scale_param, shape_param)
    )
  }
  
  pmax(left_term + right_term, 0)
}


# Effective hard-donor width under dominant step selection.
dominant_hard_donor_correction <- function(sigma_star_sq, s_in, s_out) {
  s_in_mag  <- max(as.numeric(s_in), 1e-12)
  s_out_mag <- max(abs(as.numeric(s_out)), 1e-12)
  D_local   <- max(as.numeric(sigma_star_sq) / 2, 1e-12)
  
  # Boundary frequency from matching the first integrals.
  target <- s_in_mag / (s_in_mag + s_out_mag)
  p_boundary <- uniroot(
    function(p) p^2 * (3 * p^2 - 8 * p + 6) - target,
    interval = c(0, 1),
    tol = 1e-12
  )$root
  
  # Closed-form inside and outside boundary-layer areas.
  inside_area <- -4 * asin(sqrt(3 * (1 - p_boundary) / 4))
  outside_area <- 2 * (
    asinh((3 * p_boundary - 4) / sqrt(2)) + asinh(2 * sqrt(2))
  )
  
  delta_b <-
    sqrt(D_local / (2 * s_in_mag))  * inside_area +
    sqrt(D_local / (2 * s_out_mag)) * outside_area
  
  list(
    p_boundary = p_boundary,
    delta_b = delta_b,
    inside_area = inside_area,
    outside_area = outside_area
  )
}

compute_proxy_tail_moments <- function(kernel_info) {
  proxy_grid_mass <- kernel_info$grid_mass
  if (!is.finite(proxy_grid_mass) || proxy_grid_mass <= 1e-12) {
    return(list(ell_tail_sq_proxy = 0, sigma_tail_proxy_sq = 0, proxy_grid_mass = proxy_grid_mass))
  }
  sigma_tail_proxy_sq <- 2 * sum((kernel_info$dist_vec^2) * kernel_info$k_pos)
  ell_tail_sq_proxy <- sigma_tail_proxy_sq / (2 * proxy_grid_mass)
  list(ell_tail_sq_proxy = ell_tail_sq_proxy, sigma_tail_proxy_sq = sigma_tail_proxy_sq, proxy_grid_mass = proxy_grid_mass)
}

build_fft_kernel <- function(kernel_info, N) {
  L_pad <- 2^ceiling(log2(2 * N - 1))
  k_pos <- kernel_info$k_pos
  k_neg <- rev(k_pos[-1])
  zeros_mid <- rep(0, L_pad - (2 * N - 1))
  list(kernel_fft = fft(c(k_pos, zeros_mid, k_neg)), L_pad = L_pad)
}

fft_conv_real <- function(source_vec, kernel_fft, L_pad) {
  src_pad <- c(source_vec, rep(0, L_pad - length(source_vec)))
  F_src   <- fft(src_pad)
  conv    <- fft(F_src * kernel_fft, inverse = TRUE) / L_pad
  Re(conv[1:length(source_vec)])
}

# Local solvers
solve_pde_iterative_core <- function(sigma_star_sq, s_in, s_out, Influx_vec, ml_val,
                                     grid_x, b_val, selection_type,
                                     start_full = NULL) {
  n       <- length(grid_x)
  curr_dx <- grid_x[2] - grid_x[1]
  s_vec   <- get_selection_vec(grid_x, s_in, s_out, b_val, selection_type)
  D_local <- max(sigma_star_sq / 2, 1e-8)
  
  dt <- 2.0
  diag_val <- (1 / dt) + (2 * D_local / (curr_dx^2)) + ml_val
  off_val  <- -D_local / (curr_dx^2)
  
  M <- Matrix::bandSparse(
    n,
    k = c(-1, 0, 1),
    diagonals = list(rep(off_val, n - 1), rep(diag_val, n), rep(off_val, n - 1)),
    symmetric = FALSE
  )
  
  M[1, ] <- 0; M[1, 1] <- 1
  M[n, ] <- 0; M[n, n] <- 1
  lu_M <- Matrix::lu(M)
  
  if (!is.null(start_full) && length(start_full) == n) {
    p_curr <- start_full
  } else {
    p_curr <- ifelse(abs(grid_x) <= b_val, 1.0, 0.0)
  }
  
  for (iter in 1:2000) {
    reac <- selection_reaction_term(p_curr, s_vec)
    rhs  <- (1 / dt) * p_curr + reac + Influx_vec
    
    rhs[1] <- 0
    rhs[n] <- 0
    
    p_next <- as.numeric(Matrix::solve(lu_M, rhs))
    p_next <- pmax(pmin(p_next, 1), 0)
    
    if (max(abs(p_next - p_curr)) < 1e-7) {
      break
    }
    p_curr <- p_next
  }
  p_curr
}

compute_source_profiles <- function(grid_x, s_in, s_out, b_val, sel_type, sigma_star_sq) {
  s_vec <- get_selection_vec(grid_x, s_in, s_out, b_val, sel_type)
  
  # Local diffusion-selection cline used as the donor profile.
  w_P <- solve_pde_iterative_core(
    sigma_star_sq  = sigma_star_sq,
    s_in           = s_in,
    s_out          = s_out,
    Influx_vec     = rep(0, length(grid_x)),
    ml_val         = 0,
    grid_x         = grid_x,
    b_val          = b_val,
    selection_type = sel_type
  )
  
  w_C <- 1 - w_P
  list(w_P = w_P, w_C = w_C, s_vec = s_vec)
}

solve_pde_sss_approx <- function(sigma_star_sq, m_tail, ell_tail_sq,
                                 s_in, s_out, grid_x, b_val, sel_type,
                                 J_base_vec, source_profiles = NULL) {
  
  if (sel_type == "asym_step" && STEP_DONOR_MODE == "hard_donor") {
    return(
      solve_pde_iterative_core(
        sigma_star_sq  = sigma_star_sq,
        s_in           = s_in,
        s_out          = s_out,
        Influx_vec     = J_base_vec,
        ml_val         = m_tail,
        grid_x         = grid_x,
        b_val          = b_val,
        selection_type = sel_type,
        start_full     = ifelse(abs(grid_x) <= b_val, 1.0, 0.0)
      )
    )
  }
  
  n  <- length(grid_x)
  dx <- grid_x[2] - grid_x[1]
  
  if (is.null(source_profiles)) {
    source_profiles <- compute_source_profiles(grid_x, s_in, s_out, b_val, sel_type, sigma_star_sq)
  }
  w_P  <- source_profiles$w_P
  s_vec <- source_profiles$s_vec
  
  D_local <- max(sigma_star_sq / 2, 1e-8)
  
  diag_A <- 1 + 2 * ell_tail_sq / (dx^2)
  off_A  <- -ell_tail_sq / (dx^2)
  
  A <- Matrix::bandSparse(
    n,
    k = c(-1, 0, 1),
    diagonals = list(rep(off_A, n - 1), rep(diag_A, n), rep(off_A, n - 1)),
    symmetric = FALSE
  )
  A[1, ] <- 0; A[1, 1] <- 1
  A[n, ] <- 0; A[n, n] <- 1
  lu_A <- Matrix::lu(A)
  
  dt <- 2.0
  diag_B <- (1 / dt) + (2 * D_local / (dx^2)) + m_tail
  off_B  <- -D_local / (dx^2)
  
  B <- Matrix::bandSparse(
    n,
    k = c(-1, 0, 1),
    diagonals = list(rep(off_B, n - 1), rep(diag_B, n), rep(off_B, n - 1)),
    symmetric = FALSE
  )
  B[1, ] <- 0; B[1, 1] <- 1
  B[n, ] <- 0; B[n, n] <- 1
  lu_B <- Matrix::lu(B)
  
  p_curr <- ifelse(abs(grid_x) <= b_val, 1.0, 0.0)
  
  for (iter in 1:2000) {
    rhs_q <- p_curr - w_P
    rhs_q[1] <- 0
    rhs_q[n] <- 0
    q_curr <- as.numeric(Matrix::solve(lu_A, rhs_q))
    
    reac <- selection_reaction_term(p_curr, s_vec)
    rhs_p <- (1 / dt) * p_curr + reac + J_base_vec + m_tail * q_curr
    
    rhs_p[1] <- 0
    rhs_p[n] <- 0
    
    p_next <- as.numeric(Matrix::solve(lu_B, rhs_p))
    p_next <- pmax(pmin(p_next, 1), 0)
    
    if (max(abs(p_next - p_curr)) < 1e-6) {
      p_curr <- p_next
      break
    }
    p_curr <- p_next
  }
  p_curr
}

cpp_float_str <- function(val) {
  sprintf("%.3f", val)
}

# ==============================================================================
# 2. MAIN COMPUTATION
# ==============================================================================

if (!NORMAL_CODE %in% fatness_codes) {
  fatness_codes <- c(fatness_codes, NORMAL_CODE)
  fatness_vals  <- c(fatness_vals, NORMAL_CVAL)
} else {
  fatness_vals[which(fatness_codes == NORMAL_CODE)[1]] <- NORMAL_CVAL
}

ord <- order(as.numeric(sub("^c", "", fatness_codes)))
fatness_codes <- fatness_codes[ord]
fatness_vals  <- fatness_vals[ord]

non_normal_codes <- fatness_codes[fatness_codes != NORMAL_CODE]
non_normal_codes <- non_normal_codes[order(parse_c_from_code(non_normal_codes))]
PROFILE_NONNORMAL_CODE <- if (length(non_normal_codes) >= 1) non_normal_codes[1] else character(0)
PROFILE_CODES <- c(NORMAL_CODE, PROFILE_NONNORMAL_CODE)

xs <- seq(-domain_bound, domain_bound, by = dx)
N  <- length(xs)

computed_results <- NULL
profiles_csic <- NULL
profiles_sim  <- NULL
sim_data <- NULL
fatness_files <- unique(fatness_codes)

donor_mode_used <- if (SELECTION_TYPE == "asym_step") STEP_DONOR_MODE else "local_cline"
cat(sprintf(
  "Starting computation: selection=%s | donor=%s | dominance=%s\n",
  SELECTION_TYPE, donor_mode_used, DOMINANCE_MODE
))

if (SELECTION_TYPE == "asym_step") {
  cat(sprintf("Asymmetric Params: s1 (in)=%s, s2 (out)=%s\n", s1, s2))
}

for (i in seq_along(fatness_vals)) {
  c_param <- fatness_vals[i]
  c_str   <- fatness_codes[i]
  
  use_kernel <- ifelse(c_str == NORMAL_CODE, "dexp", KERNEL)
  cat(sprintf("\n[%s] Using kernel for parameter derivation: %s\n", c_str, use_kernel))
  
  alpha_val <- solve_alpha_unit_variance(c_param, use_kernel)
  gamma_b <- find_gamma_cutoff(c_param, alpha_val, use_kernel)
  tail_info <- compute_tail_moments(c_param = c_param, alpha_val = alpha_val, gamma_b = gamma_b, kernel_type = use_kernel)
  
  sigma_global_val   <- tail_info$sigma_global
  sigma_star_sq_val  <- tail_info$sigma_star_sq
  m_l                <- tail_info$m_tail
  sigma_tail_sq_val  <- tail_info$sigma_tail_sq
  
  ell_tail_sq_original <- tail_info$ell_tail_sq
  ell_tail_sq_proxy    <- NA_real_
  proxy_grid_mass      <- NA_real_
  
  kernel_fft_obj <- NULL
  L_pad <- NULL
  
  if (SOLVER_TYPE == "sss_approx") {
    cat(sprintf("  [%s] Building Fitted GPD proxy kernel & FFT object...\n", c_str))
    
    kernel_info <- make_gpd_positive_kernel(c_param, alpha_val, gamma_b, m_l, dx, N, use_kernel)
    proxy_tail_info <- compute_proxy_tail_moments(kernel_info)
    
    ell_tail_sq_proxy <- proxy_tail_info$ell_tail_sq_proxy
    proxy_grid_mass   <- proxy_tail_info$proxy_grid_mass
    
    fft_info <- build_fft_kernel(kernel_info, N)
    kernel_fft_obj <- fft_info$kernel_fft
    L_pad <- fft_info$L_pad
  }
  
  dominant_donor_correction <- NULL
  if (
    SELECTION_TYPE == "asym_step" &&
    STEP_DONOR_MODE == "hard_donor" &&
    DOMINANCE_MODE == "dominant"
  ) {
    dominant_donor_correction <- dominant_hard_donor_correction(
      sigma_star_sq = sigma_star_sq_val,
      s_in = S_INNER,
      s_out = S_OUTER
    )
  }
  
  cat(sprintf("  [%s] alpha=%.6g gamma=%.6g m_tail=%.6g sigma_star_sq=%.6g\n", c_str, alpha_val, gamma_b, m_l, sigma_star_sq_val))
  if (SOLVER_TYPE == "sss_approx") {
    cat(sprintf("  [%s] GPD Params: scale=%.6g shape=%.6g\n", c_str, kernel_info$scale, kernel_info$shape))
    cat(sprintf("  [%s] ell_tail_sq original=%.6g | GPD proxy=%.6g | grid_mass=%.6g\n", c_str, ell_tail_sq_original, ell_tail_sq_proxy, proxy_grid_mass))
  }
  
  for (b_param in b_seq) {
    cat(sprintf("    -> Solving for patch size b = %d ...\n", b_param))
    
    if (SOLVER_TYPE == "sss_approx") {
      if (SELECTION_TYPE == "asym_step" && STEP_DONOR_MODE == "hard_donor") {
        source_profiles <- NULL
        b_donor <- b_param
        if (!is.null(dominant_donor_correction)) {
          b_donor <- max(0, b_param + dominant_donor_correction$delta_b)
        }
        
        J_base_vec <- gpd_patch_influx_closed(
          grid_x = xs,
          b_val = b_donor,
          gamma_b = gamma_b,
          m_tail = m_l,
          scale_param = kernel_info$scale,
          shape_param = kernel_info$shape
        )
      } else {
        source_profiles <- compute_source_profiles(
          xs, S_INNER, S_OUTER, b_param, SELECTION_TYPE, sigma_star_sq_val
        )
        J_base_vec <- fft_conv_real(source_profiles$w_P, kernel_fft_obj, L_pad)
      }
      
      sol_final <- solve_pde_sss_approx(
        sigma_star_sq = sigma_star_sq_val,
        m_tail        = m_l,
        ell_tail_sq   = ell_tail_sq_proxy,
        s_in          = S_INNER,
        s_out         = S_OUTER,
        grid_x        = xs,
        b_val         = b_param,
        sel_type      = SELECTION_TYPE,
        J_base_vec    = J_base_vec,
        source_profiles = source_profiles
      )
      model_label_name <- "SSS approximation (GPD)"
      
    } else {
      stop("Invalid SOLVER_TYPE.")
    }
    
    if (b_param %in% profile_bs) {
      fat_lbl <- fatness_label_from_code(c_str)
      profiles_csic <- bind_rows(
        profiles_csic,
        data.frame(x = xs, response = sol_final, fatness = c_str, fatness_label = fat_lbl, model_label = model_label_name, b = b_param)
      )
    }
    
    idx_0 <- which.min(abs(xs))
    idx_b <- which.min(abs(xs - b_param))
    
    computed_results <- bind_rows(
      computed_results,
      data.frame(
        fatness = c_str, b = b_param,
        r0_SSSApprox    = if (SOLVER_TYPE == "sss_approx") sol_final[idx_0] else NA,
        rb_SSSApprox    = if (SOLVER_TYPE == "sss_approx") sol_final[idx_b] else NA
      )
    )
  }
}

# ==============================================================================
# 3. LOAD SIMULATION DATA
# ==============================================================================
cat("\nReading Simulation Files...\n")

for (f_code in fatness_files) {
  for (b_val in b_seq) {
    sim_kernel_prefix <- ifelse(f_code == NORMAL_CODE, "dexp", kernel_prefix)
    
    if (SELECTION_TYPE == "asym_step") {
      fname <- paste0(file_sims, "thecline_", sim_kernel_prefix, "_", f_code, "_1_b", b_val, "_patch_s1_", cpp_float_str(s1), "_s2_", cpp_float_str(-s2), "_cline.csv")
    } else if (SELECTION_TYPE == "sigmoid") {
      fname <- paste0(file_sims, "thecline_", sim_kernel_prefix, "_", f_code, "_1_b", b_val, "_sigmoid_s1_", cpp_float_str(s1), "_s2_", cpp_float_str(-s2), "_cline.csv")
    }
    
    if (file.exists(fname)) {
      try({
        df <- read.table(fname, sep = ",", header = TRUE)
        if (b_val %in% profile_bs) {
          fat_lbl <- fatness_label_from_code(f_code)
          profiles_sim <- bind_rows(
            profiles_sim,
            data.frame(x = df$x, response = df[[2]], fatness = f_code, fatness_label = fat_lbl, model_label = "Simulation", b = b_val)
          )
        }
        val_0 <- df[which.min(abs(df$x)), 2]
        val_b <- df[which.min(abs(df$x - b_val)), 2]
        
        sim_data <- bind_rows(
          sim_data,
          data.frame(fatness = f_code, b = b_val, r0_Sim = val_0, rb_Sim = val_b)
        )
      }, silent = TRUE)
    }
  }
}

if (is.null(computed_results)) computed_results <- data.frame(fatness = character(), b = numeric())
if (is.null(sim_data))         sim_data         <- data.frame(fatness = character(), b = numeric())
if (is.null(profiles_csic))    profiles_csic    <- data.frame()
if (is.null(profiles_sim))     profiles_sim     <- data.frame()


# ============================================================================== 
# 4. FOUR-PANEL PLOT
# ============================================================================== 

out_dir <- "Theory_figures/"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

sss_label <- "SSS approximation (GPD)"
model_levels <- c("Simulation", sss_label)
non_normal_codes_all <- setdiff(fatness_codes, NORMAL_CODE)
non_normal_codes_all <- non_normal_codes_all[order(parse_c_from_code(non_normal_codes_all))]
non_normal_labels_all <- vapply(non_normal_codes_all, fatness_label_from_code, character(1))
fat_levels <- c("Normal", non_normal_labels_all)

base_cols <- c("#E41A1C", "orange", "#4DAF4A", "#984EA3", "yellow", "#A65628", "#F781BF", "#999999")
nn_cols <- if (length(non_normal_labels_all) <= length(base_cols)) base_cols[seq_along(non_normal_labels_all)] else grDevices::hcl.colors(length(non_normal_labels_all), "Dark 3")
color_map <- c("Normal" = "blue", setNames(nn_cols, non_normal_labels_all))
lt_map <- c("Simulation" = "solid", "SSS approximation (GPD)" = "22")
lw_map <- c("Simulation" = 1.10, "SSS approximation (GPD)" = 2.35)
al_map <- c("Simulation" = 0.65, "SSS approximation (GPD)" = 1.00)

add_ids <- function(dat, cols) {
  if (nrow(dat) == 0) return(transform(dat, curve_id = integer(0)))
  dat %>% group_by(across(all_of(cols))) %>% mutate(curve_id = cur_group_id()) %>% ungroup()
}

prep_labels <- function(dat) {
  dat %>% mutate(
    fatness_label = ifelse(fatness %in% c("Normal", NORMAL_CODE), "Normal", paste0(kernel_label, " (c=", sub("^c", "", fatness), ")")),
    model_label = case_when(Model == "Sim" ~ "Simulation", Model == "SSSApprox" ~ sss_label, TRUE ~ Model),
    fatness_label = factor(fatness_label, levels = fat_levels),
    model_label = factor(model_label, levels = model_levels)
  ) %>% filter(!is.na(fatness_label), !is.na(model_label))
}

disp_labels <- fat_levels
model_labels <- c("Simulation", "SSS approximation (GPD)")

scales_4p <- list(
  scale_color_manual(
    name = "Dispersal kernel",
    values = color_map,
    breaks = fat_levels,
    limits = fat_levels,
    labels = disp_labels,
    drop = FALSE
  ),
  scale_linetype_manual(
    name = "Model",
    values = lt_map,
    breaks = model_levels,
    limits = model_levels,
    labels = model_labels,
    drop = FALSE
  ),
  scale_linewidth_manual(values = lw_map, breaks = model_levels, limits = model_levels, guide = "none"),
  scale_alpha_manual(values = al_map, breaks = model_levels, limits = model_levels, guide = "none"),
  guides(
    linetype = guide_legend(
      order = 1,
      keywidth = grid::unit(1.0, "lines"),
      keyheight = grid::unit(0.6, "lines"),
      override.aes = list(
        color = "black",
        alpha = 1,
        linewidth = c(1, 2)
      )
    ),
    color = guide_legend(
      order = 2,
      override.aes = list(
        alpha = 1,
        linetype = "solid",
        linewidth = 1.2
      )
    ),
    linewidth = "none",
    alpha = "none"
  )
)

full_df <- full_join(computed_results, sim_data, by = c("fatness", "b"))
df_long <- full_df %>%
  pivot_longer(cols = matches("^r(0|b)_"), names_to = c("Location", "Model"), names_pattern = "r(0|b)_(.+)", values_to = "response") %>%
  filter(!is.na(response)) %>% prep_labels() %>% add_ids(c("Location", "fatness_label", "model_label"))

df_center <- df_long %>% filter(Location == "0")
df_boundary <- df_long %>% filter(Location == "b")
profiles_all <- bind_rows(profiles_csic, profiles_sim) %>%
  mutate(fatness_label = factor(fatness_label, levels = fat_levels), model_label = factor(model_label, levels = model_levels)) %>%
  filter(!is.na(fatness_label), !is.na(model_label)) %>% add_ids(c("b", "fatness_label", "model_label"))

base_theme <- theme_minimal(base_size = 11) + theme(panel.grid = element_blank(), axis.line = element_line(color = "black"))
line_aes <- aes(color = fatness_label, linetype = model_label, linewidth = model_label, alpha = model_label, group = curve_id)

make_summary_panel <- function(dat, ttl) {
  ggplot(dat, aes(x = b, y = response)) +
    geom_line(line_aes) + scales_4p +
    scale_x_continuous(breaks = sort(unique(dat$b)), labels = sort(unique(dat$b)) * 2) +
    scale_y_continuous(limits = c(0, 1)) +
    labs(title = ttl, x = "Width of the patch (2b)", y = "Allele frequency") + base_theme
}

make_center_zoom_panel <- function(dat, min_2b = CENTER_ZOOM_MIN_2B) {
  z <- dat %>% filter(2 * b >= min_2b) %>% arrange(curve_id, b)
  if (nrow(z) == 0) z <- dat %>% arrange(curve_id, b)
  yr <- range(z$response, na.rm = TRUE); if (!all(is.finite(yr))) yr <- c(0, 1)
  sp <- diff(yr); if (!is.finite(sp) || sp <= 0) sp <- 0.005
  ymn <- max(0, yr[1] - max(0.05 * sp, 0.001)); ymx <- min(1, yr[2] + max(0.05 * sp, 0.001))
  if ((ymx - ymn) < 0.004) { mid <- mean(c(ymn, ymx)); ymn <- max(0, mid - 0.002); ymx <- min(1, mid + 0.002) }
  xb <- sort(unique(z$b)); if (length(xb) > 4) xb <- pretty(range(xb), n = 4); xb <- xb[xb >= min(z$b) & xb <= max(z$b)]
  ggplot(z, aes(x = b, y = response)) +
    geom_line(line_aes, show.legend = FALSE) +
    scales_4p + coord_cartesian(xlim = range(z$b), ylim = c(ymn, ymx), expand = FALSE) +
    scale_x_continuous(breaks = xb, labels = xb * 2) + labs(x = "2b", y = "Allele frequency") +
    theme_minimal(base_size = 9) + theme(panel.grid = element_blank(), axis.line = element_line(color = "black"), axis.title = element_text(size = 8), axis.text = element_text(size = 7), plot.margin = margin(2, 2, 2, 2), legend.position = "none")
}

make_profile_panel <- function(dat, b_val) {
  d <- dat %>% filter(b == b_val)
  grad_x <- seq(-100, 100, length.out = 1000)
  grad_df <- data.frame(x = grad_x, s = get_selection_vec(grad_x, S_INNER, S_OUTER, b_val, SELECTION_TYPE)) %>% mutate(s_norm = (s + S_OUTER) / (S_INNER + S_OUTER))
  ggplot() +
    geom_hline(yintercept = S_OUTER / (S_INNER + S_OUTER), color = "gray85", linewidth = 0.5) +
    geom_line(data = grad_df, aes(x, s_norm), color = "gray60", linetype = "dashed", linewidth = 0.8) +
    geom_line(data = d, aes(x = x, y = response, color = fatness_label, linetype = model_label, linewidth = model_label, alpha = model_label, group = curve_id), na.rm = TRUE) + scales_4p +
    scale_y_continuous(limits = c(0, 1), sec.axis = sec_axis(~ . * (S_INNER + S_OUTER) - S_OUTER, name = "Selection gradient s(x)", breaks = c(-S_OUTER, 0, S_INNER), labels = function(x) sprintf("%.2f", x))) +
    labs(title = paste0("Spatial cline (2b = ", 2 * b_val, ")"), x = "Distance from patch center (x)", y = "Allele frequency") +
    coord_cartesian(xlim = c(-2 * b_val, 2 * b_val)) + base_theme +
    guides(color = "none", linetype = "none", linewidth = "none", alpha = "none") +
    theme(axis.title.y.right = element_text(color = "gray50", size = 10, angle = 90, vjust = 0.5), axis.text.y.right = element_text(color = "gray50", size = 8))
}

g1 <- make_summary_panel(df_center, "Response at center (x=0)") + theme(legend.position = "none")
g2 <- make_summary_panel(df_boundary, "Response at boundary (x=b)")
g3 <- make_profile_panel(profiles_all %>% filter(fatness %in% PROFILE_CODES), profile_bs[1])
g4 <- make_profile_panel(profiles_all %>% filter(fatness %in% PROFILE_CODES), profile_bs[2])

zoom_inset <- make_center_zoom_panel(df_center) + theme(plot.background = element_rect(fill = alpha("white", 0.96), color = "black", linewidth = 0.4), panel.background = element_rect(fill = "white"), plot.margin = margin(5, 5, 5, 5))

if(zoom_in==TRUE){
  g1 <- g1 + patchwork::inset_element(zoom_inset, left = 0.35, bottom = 0.04, right = 0.98, top = 0.55, align_to = "panel")
}

g2 <- g2 + theme(
  legend.position = c(1.1, 0.95),
  legend.justification = c(1, 1),
  legend.box = "horizontal",
  legend.title = element_text(size = 12, face = "bold"),
  legend.text = element_text(size = 10),
  legend.key.width = grid::unit(1.2, "lines"),
  legend.key.height = grid::unit(1.0, "lines"),
  legend.spacing.y = grid::unit(0.1, "cm"), 
  legend.spacing.x = grid::unit(0.5, "cm"),
  legend.margin = margin(4, 5, 4, 5), 
  legend.background = element_rect(fill = alpha("white", 0.85), color = NA)
)

combined_plot <- g1 + g2 + g3 + g4 + plot_layout(ncol = 2) + plot_annotation(title = paste("Dominance Type:", toupper(DOMINANCE_MODE)), theme = theme(plot.title = element_text(hjust = 0.5, size = 14, face = "bold")))

kernel_tag <- ifelse(KERNEL == "dexp", "dexp", "wei")
sel_tag <- ifelse(SELECTION_TYPE == "asym_step", "step", "sig")
dom_tag <- ifelse(DOMINANCE_MODE == "additive", "add", "dom")
s_tag <- paste0("s1_", s1, "_s2_", s2)
outfile <- file.path(out_dir, paste0("fig1_4panel_", kernel_tag, "_", sel_tag, "_", s_tag, "_", dom_tag,"_asymaware_",STEP_DONOR_MODE, ".pdf"))

print(combined_plot)
ggsave(outfile, combined_plot, width = PLOT_4PANEL_WIDTH, height = PLOT_4PANEL_HEIGHT, device = cairo_pdf)
cat(sprintf("\nSaved 4-panel plot to: %s\n", outfile))

