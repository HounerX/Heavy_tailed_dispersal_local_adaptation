# ==============================================================================
# GPD SOURCE-DESTINATION IMPLEMENTATION: ANALYTICAL PIECEWISE SOLUTION
# - Takes exactly TWO hardcoded simulation CSV files (Target + Normal baseline).
# - Computes exact non-linear Nagylaki solution for the Normal baseline.
# - Computes piecewise analytical solution using O(N) Green's function for target.
# - Computes purely algebraic (integral-free) limit for the exterior tail.
# - Uses staggered manual dashing to prevent overlapping lines from obscuring each other.
# ==============================================================================

library(ggplot2)
library(dplyr)
library(tidyr)
library(rootSolve)
library(patchwork)

theme_set(theme_minimal(base_size = 11))

# ==============================================================================
# 0. CONFIGURATION: TARGET & NORMAL FILES
# ==============================================================================
target_csv_file <- "./additive_step/thecline_dexp_c0.2_1_b3_patch_s1_0.100_s2_-0.100_cline.csv"
normal_csv_file <- "./additive_step/thecline_dexp_c2_1_b3_patch_s1_0.100_s2_-0.100_cline.csv"

#target_csv_file <- "../v4_sims/bulk_validation/thecline_dexp_c0.2_1_b5_patch_s1_0.050_s2_-0.050_cline.csv"
#normal_csv_file <- "../v4_sims/bulk_validation/thecline_dexp_c2_1_b5_patch_s1_0.050_s2_-0.050_cline.csv"

if (!file.exists(target_csv_file)) stop(sprintf("Cannot find target file: %s", target_csv_file))
if (!file.exists(normal_csv_file)) stop(sprintf("Cannot find normal file: %s", normal_csv_file))

filename_only <- tolower(basename(target_csv_file))

KERNEL <- ifelse(grepl("dweibull", filename_only), "dweibull", "dexp")
SELECTION_TYPE <- "asym_step"
DOMINANCE_MODE <- "additive"

b_match <- regmatches(filename_only, regexpr("b[0-9]+", filename_only))
if (length(b_match) > 0) {
  B_VAL <- as.numeric(sub("b", "", b_match))
} else {
  stop("Could not parse patch size (b) from filename.")
}

c_match <- regmatches(filename_only, regexpr("c[0-9]+(\\.[0-9]+)?", filename_only))
if (length(c_match) > 0) {
  C_CODE <- c_match
  C_VAL <- as.numeric(sub("c", "", C_CODE))
} else {
  C_CODE <- "c2"
  C_VAL <- 2
}

kernel_label <- ifelse(KERNEL == "dweibull", "Weibull", "Stretched exponential")
target_fatness_label <- paste0(kernel_label, " (c=", C_VAL, ")")
normal_fatness_label <- "Normal"

cat("====================================================\n")
cat(sprintf("Target File: '%s'\n", target_csv_file))
cat(sprintf("Normal File: '%s'\n", normal_csv_file))
cat(sprintf(" * DOMINANCE_MODE:  %s\n", DOMINANCE_MODE))
cat(sprintf(" * SELECTION_TYPE:  %s\n", SELECTION_TYPE))
cat(sprintf(" * KERNEL:          %s\n", KERNEL))
cat(sprintf(" * B_VAL (Patch):   %s\n", B_VAL))
cat(sprintf(" * C_CODE (Tail):   %s (Val: %s)\n", C_CODE, C_VAL))
cat("====================================================\n\n")

s1 <- 0.1
s2 <- 0.1
S_INNER <- s1
S_OUTER <- s2
RENORMALIZE_GPD_TAIL_MASS <- TRUE

domain_bound <- 200
dx <- 0.1
xs <- seq(-domain_bound, domain_bound, by = dx)
N  <- length(xs)

# ==============================================================================
# 1. MATH HELPERS & DISTRIBUTION PROPERTIES
# ==============================================================================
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

kernel_density <- function(x, c, alpha, kernel_type = KERNEL) {
  double_exponential_1(x, c, alpha, 0, kernel_type)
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
    double_exponential_1,
    lower = -thex,
    upper =  thex,
    c = c,
    alpha = alpha,
    moment = moment,
    kernel_type = kernel_type,
    rel.tol = .Machine$double.eps^0.10,
    subdivisions = 2000L
  )$value
  
  (val - target)^2
}

find_gamma_cutoff <- function(c_param, alpha_val, kernel_type = KERNEL) {
  opt <- optimize(
    f = objective,
    interval = c(1e-6, 500),
    alpha = alpha_val,
    target = 3,
    c = c_param,
    moment = 4,
    kernel_type = kernel_type
  )
  
  opt$minimum
}

compute_tail_moments <- function(c_param, alpha_val, gamma_b, kernel_type = KERNEL) {
  sigma_star_sq_val <- integrate(
    double_exponential_1,
    lower = -gamma_b,
    upper =  gamma_b,
    c = c_param,
    alpha = alpha_val,
    moment = 2,
    kernel_type = kernel_type,
    rel.tol = .Machine$double.eps^0.10,
    subdivisions = 2000L
  )$value
  
  mass_local <- get_mass_analytic(-gamma_b, gamma_b, c_param, alpha_val, kernel_type)
  m_tail <- max(0, 1 - mass_local)
  
  list(
    sigma_star_sq = sigma_star_sq_val,
    m_tail = m_tail
  )
}

compute_gpd_params <- function(c_param, alpha_val, gamma_b, m_tail, kernel_type = KERNEL) {
  if (!is.finite(m_tail) || m_tail <= 1e-12) {
    return(list(sigma_tilde = NA_real_, xi = NA_real_))
  }
  
  f_gamma <- kernel_density(gamma_b, c_param, alpha_val, kernel_type)
  if (!is.finite(f_gamma) || f_gamma <= 0) {
    return(list(sigma_tilde = NA_real_, xi = NA_real_))
  }
  
  mu1_one_sided_num <- integrate(
    f = function(z) z * kernel_density(z + gamma_b, c_param, alpha_val, kernel_type),
    lower = 0,
    upper = Inf,
    rel.tol = .Machine$double.eps^0.10,
    subdivisions = 2000L
  )$value
  
  mu1_exact <- (2 / m_tail) * mu1_one_sided_num
  sigma_tilde <- m_tail / (2 * f_gamma)
  xi_val <- 1 - sigma_tilde / mu1_exact
  
  list(
    sigma_tilde = sigma_tilde,
    xi = xi_val
  )
}

make_gpd_positive_kernel <- function(m_tail, sigma_tilde, xi_val, gamma_b, dx, N) {
  dist_vec <- (0:(N - 1)) * dx
  mask_vec <- dist_vec > gamma_b
  k_pos <- rep(0, N)
  
  if (
    is.finite(m_tail) && m_tail > 0 &&
    is.finite(sigma_tilde) && sigma_tilde > 0 &&
    is.finite(xi_val) &&
    is.finite(gamma_b)
  ) {
    d <- dist_vec[mask_vec]
    
    if (length(d) > 0) {
      z <- d - gamma_b
      
      if (abs(xi_val) <= 1e-8) {
        k_pos[mask_vec] <- (m_tail / (2 * sigma_tilde)) * exp(-z / sigma_tilde) * dx
      } else {
        base <- 1 + xi_val * z / sigma_tilde
        tmp <- rep(0, length(d))
        valid <- base > 0
        tmp[valid] <- (m_tail / (2 * sigma_tilde)) * base[valid]^(-1 / xi_val - 1) * dx
        k_pos[mask_vec] <- tmp
      }
    }
  }
  
  raw_grid_mass <- 2 * sum(k_pos)
  
  if (RENORMALIZE_GPD_TAIL_MASS && raw_grid_mass > 1e-12 && m_tail > 0) {
    k_pos <- k_pos * (m_tail / raw_grid_mass)
  }
  
  list(
    k_pos = k_pos,
    dist_vec = dist_vec,
    grid_mass = 2 * sum(k_pos)
  )
}

make_original_positive_kernel <- function(c_param, alpha_val, gamma_b, dx, N, kernel_type) {
  dist_vec <- (0:(N - 1)) * dx
  mask_vec <- dist_vec > gamma_b
  k_pos <- rep(0, N)
  
  d <- dist_vec[mask_vec]
  if (length(d) > 0) {
    k_pos[mask_vec] <- kernel_density(d, c_param, alpha_val, kernel_type) * dx
  }
  
  raw_grid_mass <- 2 * sum(k_pos)
  mass_local <- get_mass_analytic(-gamma_b, gamma_b, c_param, alpha_val, kernel_type)
  m_tail <- max(0, 1 - mass_local)
  
  if (RENORMALIZE_GPD_TAIL_MASS && raw_grid_mass > 1e-12 && m_tail > 0) {
    k_pos <- k_pos * (m_tail / raw_grid_mass)
  }
  
  list(
    k_pos = k_pos,
    dist_vec = dist_vec,
    grid_mass = 2 * sum(k_pos)
  )
}

build_fft_kernel <- function(kernel_info, N) {
  L_pad <- 2^ceiling(log2(2 * N - 1))
  k_pos <- kernel_info$k_pos
  k_neg <- rev(k_pos[-1])
  zeros_mid <- rep(0, L_pad - (2 * N - 1))
  
  list(
    kernel_fft = fft(c(k_pos, zeros_mid, k_neg)),
    L_pad = L_pad
  )
}

fft_conv_real <- function(source_vec, kernel_fft, L_pad) {
  src_pad <- c(source_vec, rep(0, L_pad - length(source_vec)))
  F_src   <- fft(src_pad)
  conv    <- fft(F_src * kernel_fft, inverse = TRUE) / L_pad
  Re(conv[1:length(source_vec)])
}

compute_source_profiles <- function(grid_x, b_val) {
  w_P <- ifelse(abs(grid_x) <= b_val, 1.0, 0.0)
  list(w_P = w_P)
}

# ==============================================================================
# 2. EXACT NON-LINEAR SOLVER (NAGYLAKI 1975) FOR LOCAL DIFFUSION
# ==============================================================================
compute_nagylaki_exact <- function(xs, b_val, s1, s2, sigma_star_sq) {
  k <- sqrt(2 * s1 * b_val^2 / sigma_star_sq)
  alpha <- sqrt(s2 / s1)
  kappa <- atan(alpha)
  
  if (!is.finite(k) || !is.finite(alpha) || !is.finite(kappa)) {
    stop("Non-finite Nagylaki parameters. Check s1, s2, b_val, and sigma_star_sq.")
  }
  
  if (k <= kappa) {
    return(rep(0, length(xs)))
  }
  
  H <- function(p) {
    p^2 * (1 - (2 / 3) * p)
  }
  
  find_p1 <- function(p0) {
    target <- H(p0) / (1 + alpha^2)
    
    uniroot(
      f = function(p) H(p) - target,
      interval = c(0, p0),
      tol = .Machine$double.eps^0.75
    )$root
  }
  
  T_val <- function(p0) {
    p0 <- min(max(p0, .Machine$double.eps), 1 - .Machine$double.eps)
    p1 <- find_p1(p0)
    eta <- p1 / p0
    v_max <- sqrt(max(0, 1 - eta))
    
    if (v_max <= 0) return(0)
    
    integrand <- function(v) {
      denom <- 2 - v^2 - (2 / 3) * p0 * (3 - 3 * v^2 + v^4)
      2 / sqrt(pmax(denom, .Machine$double.xmin))
    }
    
    integrate(
      integrand,
      lower = 0,
      upper = v_max,
      rel.tol = 1e-12,
      abs.tol = 0,
      subdivisions = 2000L,
      stop.on.error = FALSE
    )$value
  }
  
  f_log_q0 <- function(log_q0) {
    q0 <- exp(log_q0)
    p0 <- 1 - q0
    T_val(p0) - k
  }
  
  q_low <- .Machine$double.eps
  q_high <- 1 - 1e-12
  
  f_low <- f_log_q0(log(q_low))
  f_high <- f_log_q0(log(q_high))
  
  if (f_low < 0) {
    warning("Nagylaki p0 is within machine precision of 1; using p0 = 1 - .Machine$double.eps.")
    p0_root <- 1 - q_low
  } else if (f_high > 0) {
    p0_root <- uniroot(
      f = function(p0) T_val(p0) - k,
      interval = c(1e-14, 1 - q_low),
      tol = .Machine$double.eps^0.75
    )$root
  } else {
    log_q0_root <- uniroot(
      f = f_log_q0,
      interval = c(log(q_low), log(q_high)),
      tol = 1e-12
    )$root
    
    p0_root <- 1 - exp(log_q0_root)
  }
  
  p0_root <- min(max(p0_root, .Machine$double.eps), 1 - .Machine$double.eps)
  q0_root <- max(1 - p0_root, .Machine$double.eps)
  p1_root <- find_p1(p0_root)
  q1_root <- max(1 - p1_root, q0_root)
  
  cat(sprintf(
    "Nagylaki exact: k = %.8g, alpha = %.8g, p0 = %.16g, 1-p0 = %.4e, p1 = %.16g\n",
    k, alpha, p0_root, q0_root, p1_root
  ))
  
  sech2_stable <- function(z) {
    out <- numeric(length(z))
    big <- z > 350
    out[big] <- 4 * exp(-2 * z[big])
    out[!big] <- 1 / cosh(z[!big])^2
    out
  }
  
  calc_exterior <- function(x_abs) {
    xi <- x_abs / b_val
    C <- atanh(sqrt(max(0, 1 - (2 / 3) * p1_root)))
    arg <- (alpha * k / 2) * (xi - 1) + C
    1.5 * sech2_stable(arg)
  }
  
  build_interior_q_spline <- function(n_table = 14000L) {
    r_max <- sqrt(max(0, p0_root - p1_root))
    
    if (r_max <= 0) {
      return(function(xi) rep(q0_root, length(xi)))
    }
    
    r_main <- r_max * (seq(0, 1, length.out = n_table)^2)
    r_micro <- sqrt(q0_root) * seq(0, 60, length.out = 3000L)
    r_micro <- r_micro[r_micro <= r_max]
    r_grid <- sort(unique(c(0, r_micro, r_main, r_max)))
    
    p_grid <- p0_root - r_grid^2
    q_grid <- q0_root + r_grid^2
    
    term <- p0_root + p_grid -
      (2 / 3) * (p0_root^2 + p0_root * p_grid + p_grid^2)
    
    dxi_dr <- 2 / (k * sqrt(pmax(term, .Machine$double.xmin)))
    
    xi_grid <- numeric(length(r_grid))
    if (length(r_grid) > 1) {
      dr <- diff(r_grid)
      xi_grid[-1] <- cumsum(0.5 * dr * (dxi_dr[-1] + dxi_dr[-length(dxi_dr)]))
    }
    
    xi_end <- tail(xi_grid, 1)
    if (!is.finite(xi_end) || xi_end <= 0) {
      stop("Failed to construct Nagylaki interior grid.")
    }
    
    xi_grid <- xi_grid / xi_end
    xi_grid[1] <- 0
    xi_grid[length(xi_grid)] <- 1
    q_grid[1] <- q0_root
    q_grid[length(q_grid)] <- q1_root
    
    keep <- c(TRUE, diff(xi_grid) > 1e-14)
    xi_grid <- xi_grid[keep]
    q_grid <- q_grid[keep]
    
    if (tail(xi_grid, 1) < 1) {
      xi_grid <- c(xi_grid, 1)
      q_grid <- c(q_grid, q1_root)
    }
    
    q_spline <- splinefun(xi_grid, q_grid, method = "monoH.FC")
    
    function(xi) {
      xi <- pmin(pmax(xi, 0), 1)
      q <- q_spline(xi)
      pmin(pmax(q, q0_root), q1_root)
    }
  }
  
  interior_q <- build_interior_q_spline()
  p_out <- numeric(length(xs))
  
  for (i in seq_along(xs)) {
    x_abs <- abs(xs[i])
    if (x_abs > b_val) {
      p_out[i] <- calc_exterior(x_abs)
    } else {
      xi <- x_abs / b_val
      q_val <- interior_q(xi)
      p_out[i] <- 1 - q_val
    }
  }
  
  pmax(pmin(p_out, 1), 0)
}

# ==============================================================================
# 3. O(N) GREEN'S FUNCTION SOLVER FOR LONG-TAILED DIFFUSION (M_L > 0)
# ==============================================================================
compute_analytical_cline_fast <- function(xs, b_val, s_in, s_out, sigma_star_sq, m_tail, M_L_vec) {
  dx <- xs[2] - xs[1]
  D_star <- sigma_star_sq / 2
  
  rho_in <- sqrt((s_in + m_tail) / D_star)
  rho_out <- sqrt((s_out + m_tail) / D_star)
  
  pos_idx <- which(xs >= 0)
  x_pos <- xs[pos_idx]
  M_L_pos <- M_L_vec[pos_idx]
  
  idx_in <- which(x_pos <= b_val)
  idx_out <- which(x_pos > b_val)
  
  x_in <- x_pos[idx_in]
  x_out <- x_pos[idx_out]
  M_L_in <- M_L_pos[idx_in]
  M_L_out <- M_L_pos[idx_out]
  
  # --- INTERIOR (0 to b) ---
  f_in <- m_tail - M_L_in
  
  int_left_in <- cumsum(cosh(rho_in * x_in) * f_in) * dx
  
  int_right_in <- rev(cumsum(rev(sinh(rho_in * (b_val - x_in)) * f_in))) * dx
  int_right_in <- int_right_in - sinh(rho_in * (b_val - x_in)) * f_in * dx
  
  I_in <- (
    sinh(rho_in * (b_val - x_in)) * int_left_in +
      cosh(rho_in * x_in) * int_right_in
  ) / (D_star * rho_in * cosh(rho_in * b_val))
  
  I_in_prime_b <- sum(
    -cosh(rho_in * x_in) / (D_star * cosh(rho_in * b_val)) * f_in
  ) * dx
  
  # --- EXTERIOR (b to infinity) ---
  C2 <- sum(exp(-rho_out * (x_out - b_val)) * M_L_out) * dx
  E2 <- exp(-rho_out * (x_out - b_val)) * C2
  
  int_left_out <- cumsum(exp(rho_out * x_out) * M_L_out) * dx
  
  int_right_out <- rev(cumsum(rev(exp(-rho_out * x_out) * M_L_out))) * dx
  int_right_out <- int_right_out - exp(-rho_out * x_out) * M_L_out * dx
  
  E1 <- exp(-rho_out * x_out) * int_left_out +
    exp(rho_out * x_out) * int_right_out
  
  I_out <- (E1 - E2) / (2 * D_star * rho_out)
  
  I_out_prime_b <- sum(
    exp(-rho_out * (x_out - b_val)) / D_star * M_L_out
  ) * dx
  
  # --- BOUNDARY MATCHING ---
  p_b_num <- rho_in * tanh(rho_in * b_val) + I_in_prime_b + I_out_prime_b
  p_b_den <- rho_in * tanh(rho_in * b_val) + rho_out
  p_b <- p_b_num / p_b_den
  
  # --- ASSEMBLE POSITIVE HALF ---
  p_sol_pos <- numeric(length(x_pos))
  
  p_sol_pos[idx_in] <- 1 -
    (1 - p_b) * cosh(rho_in * x_in) / cosh(rho_in * b_val) -
    I_in
  
  p_sol_pos[idx_out] <- p_b * exp(-rho_out * (x_out - b_val)) + I_out
  
  # Mirror onto negative half.
  p_sol <- numeric(length(xs))
  
  for (i in seq_along(xs)) {
    z_abs <- abs(xs[i])
    idx <- round(z_abs / dx) + 1
    idx <- min(max(idx, 1), length(p_sol_pos))
    p_sol[i] <- p_sol_pos[idx]
  }
  
  pmax(pmin(p_sol, 1), 0)
}

# ==============================================================================
# 3b. INTEGRAL-FREE ASYMPTOTIC SOLVER FOR THE EXTERIOR TAIL
# ==============================================================================
compute_analytical_cline_integral_free <- function(xs, b_val, s_in, s_out, sigma_star_sq, m_tail, M_L_vec) {
  dx <- xs[2] - xs[1]
  D_star <- sigma_star_sq / 2
  Lambda_out <- s_out + m_tail
  
  rho_in <- sqrt((s_in + m_tail) / D_star)
  rho_out <- sqrt(Lambda_out / D_star)
  
  pos_idx <- which(xs >= 0)
  x_pos <- xs[pos_idx]
  M_L_pos <- M_L_vec[pos_idx]
  
  idx_in <- which(x_pos <= b_val)
  idx_out <- which(x_pos > b_val)
  
  x_in <- x_pos[idx_in]
  x_out <- x_pos[idx_out]
  M_L_in <- M_L_pos[idx_in]
  M_L_out <- M_L_pos[idx_out]
  
  # --- INTERIOR (0 to b) ---
  # Retain the exact Green's function for the interior because the asymptote applies only as z -> infinity
  f_in <- m_tail - M_L_in
  
  int_left_in <- cumsum(cosh(rho_in * x_in) * f_in) * dx
  int_right_in <- rev(cumsum(rev(sinh(rho_in * (b_val - x_in)) * f_in))) * dx
  int_right_in <- int_right_in - sinh(rho_in * (b_val - x_in)) * f_in * dx
  
  I_in <- (
    sinh(rho_in * (b_val - x_in)) * int_left_in +
      cosh(rho_in * x_in) * int_right_in
  ) / (D_star * rho_in * cosh(rho_in * b_val))
  
  I_in_prime_b <- sum(-cosh(rho_in * x_in) / (D_star * cosh(rho_in * b_val)) * f_in) * dx
  
  # --- EXTERIOR BOUNDARY DERIVATIVE ---
  # We strictly require the exact integral derivative to maintain stable boundary conditions
  I_out_prime_b <- sum(exp(-rho_out * (x_out - b_val)) / D_star * M_L_out) * dx
  
  # --- BOUNDARY MATCHING ---
  p_b_num <- rho_in * tanh(rho_in * b_val) + I_in_prime_b + I_out_prime_b
  p_b_den <- rho_in * tanh(rho_in * b_val) + rho_out
  p_b <- p_b_num / p_b_den
  
  # --- ASSEMBLE POSITIVE HALF ---
  p_sol_pos <- numeric(length(x_pos))
  
  # Interior: exact convolution
  p_sol_pos[idx_in] <- 1 - (1 - p_b) * cosh(rho_in * x_in) / cosh(rho_in * b_val) - I_in
  
  # Exterior: INTEGRAL-FREE ALGEBRAIC ASYMPTOTE
  p_sol_pos[idx_out] <- p_b * exp(-rho_out * (x_out - b_val)) + (M_L_out / Lambda_out)
  
  # Mirror onto negative half
  p_sol <- numeric(length(xs))
  for (i in seq_along(xs)) {
    z_abs <- abs(xs[i])
    idx <- round(z_abs / dx) + 1
    idx <- min(max(idx, 1), length(p_sol_pos))
    p_sol[i] <- p_sol_pos[idx]
  }
  
  pmax(pmin(p_sol, 1), 0)
}

# ==============================================================================
# 4. SOLVER ROUTER
# ==============================================================================
generate_analytical_solution <- function(c_value, label_str, use_original_fy, custom_model_label = NULL, integral_free = FALSE) {
  use_kernel <- ifelse(c_value == 2, "dexp", KERNEL)
  
  alpha_val <- solve_alpha_unit_variance(c_value, use_kernel)
  gamma_b <- find_gamma_cutoff(c_value, alpha_val, use_kernel)
  tail_info <- compute_tail_moments(c_value, alpha_val, gamma_b, use_kernel)
  
  if (c_value == 2 && use_original_fy) {
    model_lbl <- if (is.null(custom_model_label)) "Analytic: Exact Nonlinear" else custom_model_label
    
    sol_final <- compute_nagylaki_exact(
      xs = xs,
      b_val = B_VAL,
      s1 = S_INNER,
      s2 = S_OUTER,
      sigma_star_sq = 1.0
    )
    
    return(data.frame(
      x = xs,
      response = sol_final,
      model_label = model_lbl,
      fatness_label = label_str
    ))
  }
  
  if (use_original_fy) {
    kernel_info <- make_original_positive_kernel(c_value, alpha_val, gamma_b, dx, N, use_kernel)
    model_lbl <- if (is.null(custom_model_label)) "Analytic: Exact M_L" else custom_model_label
  } else {
    gpd_info <- compute_gpd_params(c_value, alpha_val, gamma_b, tail_info$m_tail, use_kernel)
    kernel_info <- make_gpd_positive_kernel(
      tail_info$m_tail,
      gpd_info$sigma_tilde,
      gpd_info$xi,
      gamma_b,
      dx,
      N
    )
    model_lbl <- if (is.null(custom_model_label)) "Analytic: Approx M_L" else custom_model_label
  }
  
  fft_info <- build_fft_kernel(kernel_info, N)
  source_profiles <- compute_source_profiles(xs, B_VAL)
  M_L_vec <- fft_conv_real(source_profiles$w_P, fft_info$kernel_fft, fft_info$L_pad)
  
  # Route to correct solver based on the flag
  if (integral_free) {
    sol_final <- compute_analytical_cline_integral_free(
      xs = xs,
      b_val = B_VAL,
      s_in = S_INNER,
      s_out = S_OUTER,
      sigma_star_sq = tail_info$sigma_star_sq,
      m_tail = tail_info$m_tail,
      M_L_vec = M_L_vec
    )
  } else {
    sol_final <- compute_analytical_cline_fast(
      xs = xs,
      b_val = B_VAL,
      s_in = S_INNER,
      s_out = S_OUTER,
      sigma_star_sq = tail_info$sigma_star_sq,
      m_tail = tail_info$m_tail,
      M_L_vec = M_L_vec
    )
  }
  
  data.frame(
    x = xs,
    response = sol_final,
    model_label = model_lbl,
    fatness_label = label_str
  )
}

# ==============================================================================
# 5. RUN PIPELINE & LOAD SIMULATIONS
# ==============================================================================
cat("Computing Analytical Solutions...\n")

df_csic_normal <- generate_analytical_solution(
  2,
  normal_fatness_label,
  use_original_fy = TRUE,
  custom_model_label = "Normal Analytic"
)

df_csic_target_approx <- generate_analytical_solution(
  C_VAL,
  target_fatness_label,
  use_original_fy = FALSE,
  custom_model_label = "Analytic: Approx M_L"
)

# New call to run the integral-free approximation
df_csic_target_approx_no_integral <- generate_analytical_solution(
  C_VAL,
  target_fatness_label,
  use_original_fy = FALSE,
  integral_free = TRUE,
  custom_model_label = "Analytic: Approx M_L (No Integral)"
)

df_csic_target_exact <- generate_analytical_solution(
  C_VAL,
  target_fatness_label,
  use_original_fy = TRUE,
  custom_model_label = "Analytic: Exact M_L"
)

cat("Loading Simulation Data...\n")

raw_sim_target <- read.table(target_csv_file, sep = ",", header = TRUE)
df_sim_target <- data.frame(
  x = raw_sim_target$x,
  response = raw_sim_target[[2]],
  model_label = "Simulation",
  fatness_label = target_fatness_label
)

raw_sim_normal <- read.table(normal_csv_file, sep = ",", header = TRUE)
df_sim_normal <- data.frame(
  x = raw_sim_normal$x,
  response = raw_sim_normal[[2]],
  model_label = "Simulation",
  fatness_label = normal_fatness_label
)

df_plot <- bind_rows(
  df_csic_normal,
  df_csic_target_approx,
  df_csic_target_approx_no_integral,
  df_csic_target_exact,
  df_sim_target,
  df_sim_normal
) %>%
  mutate(
    fatness_label = factor(
      fatness_label,
      levels = c(normal_fatness_label, target_fatness_label)
    )
  )

# ==============================================================================
# 6. PREPARE STYLING & LOG DATA
# ==============================================================================
TAIL_PLOT_MIN_RESPONSE <- 1e-12
TAIL_PLOT_MAX_X_EXTERIOR <- 80

combo_levels <- unique(paste(df_plot$fatness_label, df_plot$model_label, sep = " - "))

df_plot <- df_plot %>%
  mutate(
    combo_label = factor(
      paste(fatness_label, model_label, sep = " - "),
      levels = combo_levels
    ),
    model_class = ifelse(model_label == "Simulation", "Simulation", "Analytic")
  )

# ------------------------------------------------------------------------------
# LINE STYLE CONTROLS
# ------------------------------------------------------------------------------
SIM_LWD <- 1.10
APP_LWD <- 2.35

SIM_ALPHA <- 0.65
APP_ALPHA <- 1.00

df_plot_sim <- df_plot %>% filter(model_class == "Simulation")
df_plot_app <- df_plot %>% filter(model_class == "Analytic")

make_manual_dashes <- function(dat, xvar = "x", base_on = 1.0, base_off = 0.8) {
  if (nrow(dat) == 0) {
    dat$dash_group <- factor(character(0))
    return(dat)
  }
  
  dat %>%
    arrange(combo_label, .data[[xvar]]) %>%
    group_by(combo_label) %>%
    mutate(
      # Adjust dashing so Exact M_L, Approx M_L, and No Integral stand apart
      .on_len  = case_when(
        grepl("Exact M_L", combo_label) ~ base_on * 0.4,
        grepl("No Integral", combo_label) ~ base_on * 1.5,
        TRUE ~ base_on
      ),
      .off_len = case_when(
        grepl("Exact M_L", combo_label) ~ base_off * 1.5,
        grepl("No Integral", combo_label) ~ base_off * 0.8,
        TRUE ~ base_off
      ),
      .dash_origin = min(.data[[xvar]], na.rm = TRUE),
      .dash_period = .on_len + .off_len,
      .dash_seg = floor((.data[[xvar]] - .dash_origin) / .dash_period),
      .dash_pos = (.data[[xvar]] - .dash_origin) - .dash_seg * .dash_period,
      dash_group = interaction(combo_label, .dash_seg, drop = TRUE)
    ) %>%
    filter(.dash_pos <= .on_len) %>%
    ungroup()
}

my_colors <- setNames(
  ifelse(grepl(normal_fatness_label, combo_levels, fixed = TRUE), "blue", "#E41A1C"),
  combo_levels
)
my_colors[grepl("Exact M_L", names(my_colors))] <- "#FF8C00" 
my_colors[grepl("No Integral", names(my_colors))] <- "#984EA3" # Set purple for algebraic limit

my_linetypes <- setNames(
  ifelse(grepl("Simulation", combo_levels), "solid", "22"),
  combo_levels
)

my_linewidths <- setNames(
  ifelse(grepl("Simulation", combo_levels), SIM_LWD, APP_LWD),
  combo_levels
)
my_linewidths[grepl("Exact M_L", names(my_linewidths))] <- APP_LWD * 0.9
my_linewidths[grepl("No Integral", names(my_linewidths))] <- APP_LWD * 0.7 

scale_color_shared <- scale_color_manual(values = my_colors, drop = FALSE)
scale_linetype_shared <- scale_linetype_manual(values = my_linetypes, drop = FALSE)
scale_linewidth_shared <- scale_linewidth_manual(values = my_linewidths, drop = FALSE)

legend_title <- "Dispersal & Model"

shared_guides <- guides(
  color = guide_legend(title = legend_title, keywidth = grid::unit(1.0, "lines"), keyheight = grid::unit(0.6, "lines")),
  linetype = guide_legend(title = legend_title, keywidth = grid::unit(1.0, "lines"), keyheight = grid::unit(0.6, "lines")),
  linewidth = guide_legend(title = legend_title, keywidth = grid::unit(1.0, "lines"), keyheight = grid::unit(0.6, "lines"))
)

df_log <- df_plot %>%
  mutate(
    region_label = case_when(
      x > 0 & x < B_VAL ~ "Interior half (0 < x < b)",
      x >= B_VAL        ~ "Exterior tail (x >= b)",
      TRUE              ~ NA_character_
    ),
    response_plot = case_when(
      x > 0 & x < B_VAL ~ pmax(1 - response, .Machine$double.eps),
      x >= B_VAL        ~ pmax(response, .Machine$double.eps),
      TRUE              ~ NA_real_
    )
  ) %>%
  filter(!is.na(region_label), response_plot > TAIL_PLOT_MIN_RESPONSE)

if (!is.null(TAIL_PLOT_MAX_X_EXTERIOR)) {
  df_log <- df_log %>%
    filter(!(grepl("Exterior", region_label) & x > TAIL_PLOT_MAX_X_EXTERIOR))
}

df_int <- df_log %>% filter(grepl("Interior", region_label))
df_ext <- df_log %>% filter(grepl("Exterior", region_label))

df_int_sim <- df_int %>% filter(model_class == "Simulation")
df_int_app <- df_int %>% filter(model_class == "Analytic")

df_ext_sim <- df_ext %>% filter(model_class == "Simulation")
df_ext_app <- df_ext %>% filter(model_class == "Analytic")

df_plot_app_dash <- make_manual_dashes(df_plot_app, xvar = "x", base_on = 3, base_off = 1)
df_int_app_dash  <- make_manual_dashes(df_int_app,  xvar = "x", base_on = 1, base_off = 1)
df_ext_app_dash  <- make_manual_dashes(df_ext_app,  xvar = "x", base_on = 4, base_off = 4)

# ==============================================================================
# 7. GENERATE 3-PANEL PATCHWORK PLOT
# ==============================================================================
cat("Generating 3-Panel Composite Plot...\n")

grad_x <- seq(-B_VAL * 3, B_VAL * 3, length.out = 1000)
grad_s <- ifelse(abs(grad_x) <= B_VAL, S_INNER, -S_OUTER)

grad_df <- data.frame(x = grad_x, s = grad_s) %>%
  mutate(s_norm = (s + S_OUTER) / (S_INNER + S_OUTER))

pA <- ggplot() +
  geom_hline(
    yintercept = (0 + S_OUTER) / (S_INNER + S_OUTER),
    color = "gray85",
    linewidth = 0.65
  ) +
  geom_line(
    data = grad_df,
    aes(x = x, y = s_norm),
    inherit.aes = FALSE,
    color = "gray60",
    linetype = "dashed",
    linewidth = 1.00
  ) +
  geom_line(
    data = df_plot_sim,
    aes(x = x, y = response, color = combo_label, linetype = combo_label, linewidth = combo_label),
    alpha = SIM_ALPHA, lineend = "butt", na.rm = TRUE
  ) +
  geom_line(
    data = df_plot_app_dash,
    aes(x = x, y = response, color = combo_label, linetype = combo_label, linewidth = combo_label, group = dash_group),
    alpha = APP_ALPHA, lineend = "butt", na.rm = TRUE
  ) +
  scale_color_shared + scale_linetype_shared + scale_linewidth_shared +
  scale_y_continuous(
    limits = c(0, 1),
    sec.axis = sec_axis(
      ~ . * (S_INNER + S_OUTER) - S_OUTER,
      name = "Selection gradient s(x)",
      breaks = c(-S_OUTER, 0, S_INNER)
    )
  ) +
  labs(
    title = sprintf("Spatial cline (2b = %s)", B_VAL * 2),
    x = "Distance from patch center (x)",
    y = "Allele frequency p(x)"
  ) +
  coord_cartesian(xlim = c(B_VAL * -2, B_VAL * 2)) +
  shared_guides +
  theme(
    panel.grid = element_blank(),
    axis.line = element_line(color = "black", linewidth = 0.75),
    axis.title.y.right = element_text(color = "gray50", size = 10, angle = 90, vjust = 0.5),
    axis.text.y.right  = element_text(color = "gray50", size = 8),
    legend.position = c(0.5, 0.3), legend.justification = c(0.5, 0.5),
    legend.background = element_rect(fill = alpha("white", 0.85), color = NA),
    legend.margin = margin(t = 1, r = 3, b = 1, l = 3), 
    legend.spacing.y = unit(0.1, "lines"),              
    legend.title = element_text(size = 8, face = "bold"), 
    legend.text = element_text(size = 7),                 
    legend.key.height = unit(0.6, "lines") 
  )

pB <- ggplot() +
  geom_line(
    data = df_int_sim,
    aes(x = x, y = response_plot, color = combo_label, linetype = combo_label, linewidth = combo_label),
    alpha = SIM_ALPHA, lineend = "butt", na.rm = TRUE
  ) +
  geom_line(
    data = df_int_app_dash,
    aes(x = x, y = response_plot, color = combo_label, linetype = combo_label, linewidth = combo_label, group = dash_group),
    alpha = APP_ALPHA, lineend = "butt", na.rm = TRUE
  ) +
  scale_y_log10() + scale_color_shared + scale_linetype_shared + scale_linewidth_shared +
  labs(title = "Interior half (0 < x < b)", x = "Spatial position x", y = "1 - p(x), log scale") +
  guides(color = "none", linetype = "none", linewidth = "none") +
  theme(
    panel.grid = element_blank(), axis.line = element_line(color = "black", linewidth = 0.75),
    plot.title = element_text(face = "bold", size = 10)
  )

pC <- ggplot() +
  geom_line(
    data = df_ext_sim,
    aes(x = x, y = response_plot, color = combo_label, linetype = combo_label, linewidth = combo_label),
    alpha = SIM_ALPHA, lineend = "butt", na.rm = TRUE
  ) +
  geom_line(
    data = df_ext_app_dash,
    aes(x = x, y = response_plot, color = combo_label, linetype = combo_label, linewidth = combo_label, group = dash_group),
    alpha = APP_ALPHA, lineend = "butt", na.rm = TRUE
  ) +
  scale_y_log10() + scale_color_shared + scale_linetype_shared + scale_linewidth_shared +
  labs(title = "Exterior tail (x >= b)", x = "Spatial position x", y = "p(x), log scale") +
  guides(color = "none", linetype = "none", linewidth = "none") +
  theme(
    panel.grid = element_blank(), axis.line = element_line(color = "black", linewidth = 0.75),
    plot.title = element_text(face = "bold", size = 10)
  )

combined_plot <- pA / (pB | pC) +
  plot_layout(heights = c(1.5, 1)) +
  plot_annotation(theme = theme(plot.title = element_text(hjust = 0.5, face = "bold", size = 14)))

print(combined_plot)

out_prefix <- paste0(
  "Theory_figures/plot_3panel_",
  tools::file_path_sans_ext(basename(target_csv_file)),
  "_analytic"
)

ggsave(
  paste0(out_prefix, ".pdf"),
  combined_plot,
  width = 10,
  height = 7,
  device = cairo_pdf
)

# ==============================================================================
# 8. STANDALONE EXTERIOR TAIL COMPARISON PLOT
# ==============================================================================
cat("Generating Standalone Exterior Tail Plot...\n")

p_tail <- ggplot() +
  geom_line(
    data = df_ext_sim,
    aes(x = x, y = response_plot, color = combo_label, linetype = combo_label, linewidth = combo_label),
    alpha = SIM_ALPHA, lineend = "butt", na.rm = TRUE
  ) +
  geom_line(
    data = df_ext_app_dash,
    aes(x = x, y = response_plot, color = combo_label, linetype = combo_label, linewidth = combo_label, group = dash_group),
    alpha = APP_ALPHA, lineend = "butt", na.rm = TRUE
  ) +
  scale_y_log10() + scale_color_shared + scale_linetype_shared + scale_linewidth_shared +
  labs(
    title = "Exterior Tail Analytical vs Simulation (x >= b)",
    x = "Distance from patch center (x)",
    y = "Allele frequency p(x), log scale"
  ) +
  shared_guides +
  theme(
    panel.grid = element_blank(), axis.line = element_line(color = "black", linewidth = 0.75),
    legend.position = "right",
    legend.title = element_text(face = "bold")
  )

print(p_tail)

ggsave(
  paste0(
    "Theory_figures/plot_exterior_tail_",
    tools::file_path_sans_ext(basename(target_csv_file)),
    "_analytic.pdf"
  ),
  p_tail,
  width = 9,
  height = 6,
  device = cairo_pdf
)

cat("Success.\n")