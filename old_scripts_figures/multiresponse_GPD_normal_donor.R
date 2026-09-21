# ==============================================================================
# GPD PROXY SOURCE-DESTINATION IMPLEMENTATION - MULTIRESPONSE
# - Replaces empirical kernel tail with a fitted GPD approximation
# - Derives GPD scale and shape via local derivative matching at gamma_b
# - Implements natural non-inverted cline: p(x) peaks at x=0 (adapted to patch)
# - Solves the SSS approximation for the true spatial layout
# - Integrated physical dashing and sigmoid/dominant evaluation logic
# - General selection uses the local diffusion (normal-cline) equilibrium as the donor profile
# - Includes automatic Normal theory line (c=2) in the multiresponse plots
# ==============================================================================

library(ggplot2)
library(dplyr)
library(tidyr)
library(rootSolve)
library(patchwork)
library(Matrix)

# ==============================================================================
# 0. CONFIGURATION
# ==============================================================================
file_sims <- "./additive_step/"

SOLVER_TYPE <- "sss_approx"
if (!identical(SOLVER_TYPE, "sss_approx")) {
  stop("This script is configured for the SSS approximation solver only.")
}

# Options: "asym_step", "sigmoid"
SELECTION_TYPE <- "asym_step"
SIGMOID_K <- 0.38  #0.38 for s1 and s2=0.1 #0.76 for s1 and s2=0.05; the k depends

b_seq <- c(0:20)
profile_bs <- c(6,20)

s1 <- 0.05
s2 <- 0.05

DOMINANCE_MODE <- "additive"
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

fatness_vals  <- c(0.2,0.3)
fatness_codes <- c("c0.2", "c0.3")

S_INNER <- s1
S_OUTER <- s2

# ==============================================================================
# 1. MATH HELPERS & SSS SOLVER
# ==============================================================================

NORMAL_CODE <- "c2"
NORMAL_CVAL <- 2

parse_c_from_code <- function(code) as.numeric(sub("^c", "", code))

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
  
  # 1. Match local decay rate to find GPD Scale
  if (kernel_type == "dweibull") {
    lambda <- abs((c_param - 1) / gamma_b - (c_param / alpha_val) * (gamma_b / alpha_val)^(c_param - 1))
  } else {
    lambda <- (c_param / alpha_val) * (gamma_b / alpha_val)^(c_param - 1)
  }
  
  scale_param <- 1.0 / lambda
  
  # 2. Estimate GPD Shape
  shape_param <- 1.0 - c_param
  
  for (i in 1:N) {
    z_left <- max(0, dist_vec[i] - dx/2)
    z_right <- dist_vec[i] + dx/2
    
    if (z_right > gamma_b) {
      eff_left <- max(gamma_b, z_left)
      eff_right <- z_right
      
      y_left <- eff_left - gamma_b
      y_right <- eff_right - gamma_b
      
      # GPD CDF Integration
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

# ------------------------------------------------------------------------------
# EXACTLY COPIED CORE LOCAL SOLVERS
# ------------------------------------------------------------------------------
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
  
  # Local diffusion (normal-cline) donor w_*(x): solve the equilibrium
  # obtained by retaining only the short-distance diffusion term and selection.
  # Equivalently, set the long-distance influx and tail mass to zero.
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
  
  if (sel_type == "asym_step") {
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

domain_bound <- 150
dx <- 0.01
xs <- seq(-domain_bound, domain_bound, by = dx)
N  <- length(xs)

computed_results <- NULL
profiles_csic <- NULL
profiles_sim  <- NULL
sim_data <- NULL
fatness_files <- unique(fatness_codes)

cat(sprintf("Starting Optimization... Mode: %s | Solver: %s | Dominance: %s\n", SELECTION_TYPE, SOLVER_TYPE, DOMINANCE_MODE))
cat("Orientation: p(x) is the dominant patch allele; simulation values are read directly, not inverted.\n")
cat("Donor profile: local diffusion (normal-cline) equilibrium w_*(x), solved with m_tail=0.\n")
cat(sprintf("Dominant reaction form: %s\n", DOMINANT_REACTION_FORM))
cat("SSS solve path: sigmoid uses residual system q - ell_tail_sq*q'' = p - w_*; asym_step keeps the direct source-destination shortcut.\n")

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
  
  cat(sprintf("  [%s] alpha=%.6g gamma=%.6g m_tail=%.6g sigma_star_sq=%.6g\n", c_str, alpha_val, gamma_b, m_l, sigma_star_sq_val))
  if (SOLVER_TYPE == "sss_approx") {
    cat(sprintf("  [%s] GPD Params: scale=%.6g shape=%.6g\n", c_str, kernel_info$scale, kernel_info$shape))
    cat(sprintf("  [%s] ell_tail_sq original=%.6g | GPD proxy=%.6g | grid_mass=%.6g\n", c_str, ell_tail_sq_original, ell_tail_sq_proxy, proxy_grid_mass))
  }
  
  for (b_param in b_seq) {
    cat(sprintf("    -> Solving for patch size b = %d ...\n", b_param))
    
    if (SOLVER_TYPE == "sss_approx") {
      source_profiles <- compute_source_profiles(xs, S_INNER, S_OUTER, b_param, SELECTION_TYPE, sigma_star_sq_val)
      J_base_vec <- fft_conv_real(source_profiles$w_P, kernel_fft_obj, L_pad)
      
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
# 4. PREPARE STYLING & DASHING HELPERS
# ==============================================================================
out_dir <- "Theory_figures/"
if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

non_normal_codes_all <- fatness_codes[fatness_codes != NORMAL_CODE]
non_normal_codes_all <- non_normal_codes_all[order(parse_c_from_code(non_normal_codes_all))]
non_normal_labels_all <- vapply(non_normal_codes_all, fatness_label_from_code, character(1))
fat_levels <- c("Normal", non_normal_labels_all)

sss_label <- "SSS approximation (GPD)"
model_levels <- c("Simulation", sss_label)

SIM_LWD <- 1.10
APP_LWD <- 2.35

SIM_ALPHA <- 0.65
APP_ALPHA <- 1.00

base_cols <- c("#E41A1C", "orange", "#4DAF4A", "#984EA3", "yellow", "#A65628", "#F781BF", "#999999")
if (length(non_normal_labels_all) <= length(base_cols)) {
  nn_cols <- base_cols[seq_along(non_normal_labels_all)]
} else {
  nn_cols <- grDevices::hcl.colors(length(non_normal_labels_all), "Dark 3")
}
color_map <- c("Normal" = "blue", setNames(nn_cols, non_normal_labels_all))

combo_levels <- c(
  paste("Normal", "Simulation", sep = " - "),
  paste("Normal", sss_label, sep = " - "),
  unlist(
    lapply(
      non_normal_labels_all,
      function(lbl) c(
        paste(lbl, "Simulation", sep = " - "),
        paste(lbl, sss_label, sep = " - ")
      )
    ),
    use.names = FALSE
  )
)
combo_levels <- combo_levels[!is.na(combo_levels)]

combo_colors <- setNames(
  vapply(
    combo_levels,
    function(lbl) {
      fat_lbl <- sub(" - .*$", "", lbl)
      unname(color_map[fat_lbl])
    },
    character(1)
  ),
  combo_levels
)

combo_linetypes <- setNames(
  ifelse(grepl(" - Simulation$", combo_levels), "solid", "22"),
  combo_levels
)

combo_linewidths <- setNames(
  ifelse(grepl(" - Simulation$", combo_levels), SIM_LWD, APP_LWD),
  combo_levels
)

combo_alphas <- setNames(
  ifelse(grepl(" - Simulation$", combo_levels), SIM_ALPHA, APP_ALPHA),
  combo_levels
)

legend_title <- "Dispersal & Model"

make_manual_dashes <- function(dat, xvar = "x", on = 1.0, off = 0.8, group_vars = c("fatness_label", "model_label", "b")) {
  if (nrow(dat) == 0) {
    dat$dash_group <- factor(character(0))
    return(dat)
  }
  dat %>%
    arrange(across(all_of(group_vars)), .data[[xvar]]) %>%
    group_by(across(all_of(group_vars))) %>%
    mutate(
      .dash_origin = min(.data[[xvar]], na.rm = TRUE),
      .dash_period = on + off,
      .dash_seg = floor((.data[[xvar]] - .dash_origin) / .dash_period),
      .dash_pos = (.data[[xvar]] - .dash_origin) - .dash_seg * .dash_period,
      dash_group = interaction(!!!syms(group_vars), .dash_seg, drop = TRUE)
    ) %>%
    filter(.dash_pos <= on) %>%
    ungroup()
}

shared_guides <- guides(
  color = guide_legend(
    title = legend_title,
    keywidth = grid::unit(1.0, "lines"),
    keyheight = grid::unit(0.6, "lines"),
    order = 1,
    override.aes = list(alpha = 1)
  ),
  linetype = guide_legend(
    title = legend_title,
    keywidth = grid::unit(1.0, "lines"),
    keyheight = grid::unit(0.6, "lines"),
    order = 1,
    override.aes = list(alpha = 1)
  ),
  linewidth = guide_legend(
    title = legend_title,
    keywidth = grid::unit(1.0, "lines"),
    keyheight = grid::unit(0.6, "lines"),
    order = 1,
    override.aes = list(alpha = 1)
  ),
  alpha = "none"
)

scale_color_shared <- scale_color_manual(name = legend_title, values = combo_colors, breaks = combo_levels, limits = combo_levels, drop = FALSE)
scale_linetype_shared <- scale_linetype_manual(name = legend_title, values = combo_linetypes, breaks = combo_levels, limits = combo_levels, drop = FALSE)
scale_linewidth_shared <- scale_linewidth_manual(name = legend_title, values = combo_linewidths, breaks = combo_levels, limits = combo_levels, drop = FALSE)
scale_alpha_shared <- scale_alpha_manual(name = legend_title, values = combo_alphas, breaks = combo_levels, limits = combo_levels, drop = FALSE, guide = "none")

full_df <- full_join(computed_results, sim_data, by = c("fatness", "b"))

df_long <- full_df %>%
  pivot_longer(
    cols = contains("_"),
    names_to = c("Location", "Model"),
    names_pattern = "r(0|b)_(.+)",
    values_to = "response"
  ) %>%
  filter(!is.na(response)) %>%
  mutate(
    fatness_label = ifelse(
      fatness %in% c("Normal", NORMAL_CODE),
      "Normal",
      paste0(kernel_label, " (c=", sub("^c", "", fatness), ")")
    ),
    model_label = case_when(
      Model == "Sim"         ~ "Simulation",
      Model == "SSSApprox"   ~ "SSS approximation (GPD)",
      TRUE ~ Model
    ),
    fatness_label = factor(fatness_label, levels = fat_levels),
    model_label   = factor(model_label, levels = model_levels),
    combo_label   = factor(paste(as.character(fatness_label), as.character(model_label), sep = " - "), levels = combo_levels)
  ) %>%
  filter(!is.na(model_label))

df_center   <- df_long %>% filter(Location == "0")
df_boundary <- df_long %>% filter(Location == "b")

profiles_all <- bind_rows(profiles_csic, profiles_sim) %>%
  mutate(
    fatness_label = factor(fatness_label, levels = fat_levels),
    model_label   = factor(model_label, levels = model_levels),
    combo_label   = factor(paste(as.character(fatness_label), as.character(model_label), sep = " - "), levels = combo_levels)
  )

# ==============================================================================
# 5. GENERATE PLOTS
# ==============================================================================

make_summary_panel <- function(dat, title_txt) {
  ggplot(dat, aes(x = b, y = response, color = combo_label, linetype = combo_label, linewidth = combo_label, alpha = combo_label)) +
    geom_line() +
    scale_color_shared + scale_linetype_shared + scale_linewidth_shared + scale_alpha_shared +
    scale_x_continuous(breaks = sort(unique(dat$b)), labels = sort(unique(dat$b)) * 2) +
    scale_y_continuous(limits = c(0, 1)) +
    labs(title = title_txt, x = "Width of the patch (2b)", y = "Allele frequency") +
    shared_guides + theme_minimal(base_size = 11) + theme(panel.grid = element_blank(), axis.line = element_line(color = "black"))
}

make_profile_panel <- function(dat, b_val) {
  dat_sim <- dat %>% filter(b == b_val, model_label == "Simulation")
  dat_app <- dat %>% filter(b == b_val, model_label != "Simulation")
  dat_app_dash <- make_manual_dashes(dat_app, xvar = "x", on = 3, off = 1, group_vars = c("fatness_label", "model_label", "b"))
  
  grad_x <- seq(-100, 100, length.out = 1000)
  grad_s <- get_selection_vec(grad_x, S_INNER, S_OUTER, b_val, SELECTION_TYPE)
  grad_df <- data.frame(x = grad_x, s = grad_s) %>% mutate(s_norm = (s + S_OUTER) / (S_INNER + S_OUTER))
  
  ggplot() +
    geom_hline(yintercept = (0 + S_OUTER) / (S_INNER + S_OUTER), color = "gray85", linetype = "solid", linewidth = 0.5) +
    geom_line(data = grad_df, aes(x = x, y = s_norm), inherit.aes = FALSE, color = "gray60", linetype = "dashed", linewidth = 0.8) +
    geom_line(data = dat_sim, aes(x = x, y = response, color = combo_label, linetype = combo_label, linewidth = combo_label, alpha = combo_label), na.rm = TRUE) +
    geom_line(data = dat_app_dash, aes(x = x, y = response, color = combo_label, linetype = combo_label, linewidth = combo_label, alpha = combo_label, group = dash_group), na.rm = TRUE) +
    scale_y_continuous(limits = c(0, 1), sec.axis = sec_axis(trans = ~ . * (S_INNER + S_OUTER) - S_OUTER, name = "Selection gradient s(x)", breaks = c(-S_OUTER, 0, S_INNER), labels = function(x) sprintf("%.2f", x))) +
    scale_color_shared + scale_linetype_shared + scale_linewidth_shared + scale_alpha_shared +
    labs(title = paste0("Spatial cline (2b = ", 2 * b_val, ")"), x = "Distance from patch center (x)", y = "Allele frequency") +
    guides(color = "none", linetype = "none", linewidth = "none", alpha = "none") +
    theme_minimal(base_size = 11) + theme(panel.grid = element_blank(), axis.line = element_line(color = "black"), axis.title.y.right = element_text(color = "gray50", size = 10, angle = 90, vjust = 0.5), axis.text.y.right = element_text(color = "gray50", size = 8)) +
    coord_cartesian(xlim = c(b_val * -2, b_val * 2))
}

g1 <- make_summary_panel(df_center, "Response at center (x=0)")
g2 <- make_summary_panel(df_boundary, "Response at boundary (x=b)")

profiles_4panel <- profiles_all %>% filter(fatness %in% PROFILE_CODES)
g3 <- make_profile_panel(profiles_4panel, profile_bs[1])
g4 <- make_profile_panel(profiles_4panel, profile_bs[2])

g1 <- g1 + theme(legend.position = c(0.98, 0.02), legend.justification = c(1, 0), legend.title = element_text(size = 6, face = "bold"), legend.text = element_text(size = 5), legend.spacing.y = unit(0.05, "cm"), legend.margin = margin(2, 2, 2, 2), legend.background = element_rect(fill = alpha("white", 0.8), color = NA))
g2 <- g2 + theme(legend.position = "none")

combined_plot <- (g1 + g2) / (g3 + g4) + plot_annotation(title = paste("Dominance Type:", toupper(DOMINANCE_MODE)), theme = theme(plot.title = element_text(hjust = 0.5, size = 14, face = "bold")))

solver_tag <- "sssApproximation_GPDProxy"
outfile <- if (SELECTION_TYPE == "asym_step") {
  paste0(out_dir, "multiresponse_", kernel_label, "_4panel_", solver_tag, "_patch_s1_", s1, "_s2_-", s2, "_", DOMINANCE_MODE, ".pdf")
} else {
  paste0(out_dir, "multiresponse_", kernel_label, "_4panel_", solver_tag, "_", SELECTION_TYPE, "_s1_", s1, "_s2_-", s2, "_", DOMINANCE_MODE, ".pdf")
}

print(combined_plot)
ggsave(filename = outfile, plot = combined_plot, width = 10, height = 6, device = cairo_pdf)

# ------------------------------------------------------------------------------
# 2-PANEL STANDALONE
# ------------------------------------------------------------------------------
target_c_codes <- if (length(non_normal_codes) >= 1) non_normal_codes[1] else NULL
if (is.null(target_c_codes) || length(target_c_codes) == 0) {
  df_2panel <- profiles_all
} else {
  codes_to_keep <- unique(c(NORMAL_CODE, target_c_codes))
  df_2panel <- profiles_all %>% filter(fatness %in% codes_to_keep)
}

present_combo_levels_2panel <- unique(as.character(df_2panel$combo_label))
combo_levels_2panel <- combo_levels[combo_levels %in% present_combo_levels_2panel]

scale_color_2panel <- scale_color_manual(name = legend_title, values = combo_colors[combo_levels_2panel], breaks = combo_levels_2panel, limits = combo_levels_2panel, drop = FALSE)
scale_linetype_2panel <- scale_linetype_manual(name = legend_title, values = combo_linetypes[combo_levels_2panel], breaks = combo_levels_2panel, limits = combo_levels_2panel, drop = FALSE)
scale_linewidth_2panel <- scale_linewidth_manual(name = legend_title, values = combo_linewidths[combo_levels_2panel], breaks = combo_levels_2panel, limits = combo_levels_2panel, drop = FALSE)
scale_alpha_2panel <- scale_alpha_manual(name = legend_title, values = combo_alphas[combo_levels_2panel], breaks = combo_levels_2panel, limits = combo_levels_2panel, drop = FALSE, guide = "none")

make_standalone_cline <- function(dat, b_val) {
  dat_sim <- dat %>% filter(b == b_val, model_label == "Simulation")
  dat_app <- dat %>% filter(b == b_val, model_label != "Simulation")
  dat_app_dash <- make_manual_dashes(dat_app, xvar = "x", on = 3, off = 1, group_vars = c("fatness_label", "model_label", "b"))
  
  grad_x <- seq(-100, 100, length.out = 1000)
  grad_s <- get_selection_vec(grad_x, S_INNER, S_OUTER, b_val, SELECTION_TYPE)
  grad_df <- data.frame(x = grad_x, s = grad_s) %>% mutate(s_norm = (s + S_OUTER) / (S_INNER + S_OUTER))
  
  ggplot() +
    geom_line(data = grad_df, aes(x = x, y = s_norm), inherit.aes = FALSE, color = "gray60", linetype = "dashed", linewidth = 0.8) +
    scale_y_continuous(limits = c(0, 1), sec.axis = sec_axis(trans = ~ . * (S_INNER + S_OUTER) - S_OUTER, name = "Selection gradient s(x)", breaks = c(-S_OUTER, 0, S_INNER), labels = function(x) sprintf("%.2f", x))) +
    geom_line(data = dat_sim, aes(x = x, y = response, color = combo_label, linetype = combo_label, linewidth = combo_label, alpha = combo_label), na.rm = TRUE) +
    geom_line(data = dat_app_dash, aes(x = x, y = response, color = combo_label, linetype = combo_label, linewidth = combo_label, alpha = combo_label, group = dash_group), na.rm = TRUE) +
    scale_color_2panel + scale_linetype_2panel + scale_linewidth_2panel + scale_alpha_2panel +
    labs(title = "", x = "Distance from center (x)", y = "Allele frequency", color = legend_title, linetype = legend_title, linewidth = legend_title) +
    shared_guides + theme_minimal(base_size = 11) + theme(panel.grid = element_blank(), axis.line = element_line(color = "black"), axis.title.y.right = element_text(color = "gray50", size = 10, angle = 90, vjust = 0.5), axis.text.y.right = element_text(color = "gray50", size = 8)) +
    coord_cartesian(xlim = c(b_val * -2, b_val * 2))
}

p_left  <- make_standalone_cline(df_2panel, profile_bs[1])
p_right <- make_standalone_cline(df_2panel, profile_bs[2])

p_left <- p_left + theme(legend.position = c(0.98, 0.02), legend.justification = c(1, 0), legend.title = element_text(size = 6, face = "bold"), legend.text = element_text(size = 5), legend.spacing.y = unit(0.05, "cm"), legend.margin = margin(2, 2, 2, 2), legend.background = element_rect(fill = alpha("white", 0.8), color = NA))
p_right <- p_right + theme(legend.position = "none")

plot_2panel <- p_left + p_right
outfile_2p <- if (SELECTION_TYPE == "asym_step") {
  paste0(out_dir, "multiresponse_", kernel_label, "_2panel_", solver_tag, "_s1_", s1, "_s2_-", s2, "_", DOMINANCE_MODE, ".pdf")
} else {
  paste0(out_dir, "multiresponse_", kernel_label, "_2panel_", solver_tag, "_", SELECTION_TYPE, "_s1_", s1, "_s2_-", s2, "_", DOMINANCE_MODE, ".pdf")
}
ggsave(filename = outfile_2p, plot = plot_2panel, width = 10, height = 4, device = cairo_pdf)

cat(sprintf("\nSaved 4-panel plot to: %s\n", outfile))
cat(sprintf("Saved 2-panel plot to: %s\n", outfile_2p))

# ------------------------------------------------------------------------------
# 6. LOG-SCALE DECAY PLOTS
# ------------------------------------------------------------------------------
RUN_LOG_TAIL_PLOTS <- TRUE
TAIL_PLOT_BS <- profile_bs[2]
TAIL_PLOT_USE_2PANEL_KERNEL_SUBSET <- TRUE
TAIL_PLOT_MAX_X_EXTERIOR <- 80
TAIL_PLOT_MIN_RESPONSE <- 1e-12
TAIL_PLOT_TRIM_NORMAL_SIMULATION <- TRUE
TAIL_PLOT_NORMAL_SIM_MIN_RESPONSE <- 1e-5
TAIL_PLOT_SAVE_PDF <- TRUE

trim_profile_decay_for_log_plot <- function(df) {
  if (nrow(df) == 0) return(df)
  pieces <- split(df, interaction(df$fatness, df$model_label, df$b, df$region_label, drop = TRUE))
  cleaned <- lapply(pieces, function(dd) {
    dd <- dd[order(dd$x_plot), , drop = FALSE]
    is_normal_sim <- all(dd$fatness == NORMAL_CODE) && all(as.character(dd$model_label) == "Simulation")
    if (is_normal_sim && TAIL_PLOT_TRIM_NORMAL_SIMULATION) {
      bad <- which(!is.finite(dd$response_plot) | dd$response_plot <= TAIL_PLOT_NORMAL_SIM_MIN_RESPONSE)
      if (length(bad) > 0) {
        first_bad <- bad[1]
        if (first_bad == 1) dd <- dd[0, , drop = FALSE] else dd <- dd[seq_len(first_bad - 1), , drop = FALSE]
      }
    }
    dd[is.finite(dd$response_plot) & dd$response_plot > TAIL_PLOT_MIN_RESPONSE, , drop = FALSE]
  })
  bind_rows(cleaned)
}

if (RUN_LOG_TAIL_PLOTS) {
  tail_source_df <- if (TAIL_PLOT_USE_2PANEL_KERNEL_SUBSET) df_2panel else profiles_all
  tail_raw_df <- tail_source_df %>%
    filter(b %in% TAIL_PLOT_BS) %>%
    mutate(
      region_label = case_when(x > 0 & x < b ~ "Interior half (0 < x < b): plot 1 - p(x)", x >= b ~ "Exterior tail (x >= b): plot p(x)", TRUE ~ NA_character_),
      x_plot = x,
      response_plot = case_when(x > 0 & x < b ~ 1 - response, x >= b ~ response, TRUE ~ NA_real_)
    ) %>%
    filter(!is.na(region_label), is.finite(x_plot), is.finite(response_plot), response_plot > 0)
  
  if (!is.null(TAIL_PLOT_MAX_X_EXTERIOR) && is.finite(TAIL_PLOT_MAX_X_EXTERIOR)) {
    tail_raw_df <- tail_raw_df %>% filter(!(region_label == "Exterior tail (x >= b): plot p(x)" & x_plot > TAIL_PLOT_MAX_X_EXTERIOR))
  }
  
  tail_df <- trim_profile_decay_for_log_plot(tail_raw_df) %>%
    mutate(
      b_label = factor(paste0("b = ", b), levels = paste0("b = ", TAIL_PLOT_BS)),
      region_label = factor(region_label, levels = c("Interior half (0 < x < b): plot 1 - p(x)", "Exterior tail (x >= b): plot p(x)")),
      fatness_label = factor(as.character(fatness_label), levels = fat_levels),
      model_label = factor(as.character(model_label), levels = model_levels),
      combo_label = factor(paste(as.character(fatness_label), as.character(model_label), sep = " - "), levels = combo_levels)
    ) %>%
    filter(!is.na(fatness_label), !is.na(model_label), !is.na(combo_label), !is.na(b_label), !is.na(region_label))
  
  if (nrow(tail_df) > 0) {
    present_tail_combos <- combo_levels[combo_levels %in% unique(as.character(tail_df$combo_label))]
    
    tail_df_sim <- tail_df %>% filter(model_label == "Simulation")
    tail_df_app <- tail_df %>% filter(model_label != "Simulation")
    
    tail_df_int_app <- tail_df_app %>% filter(grepl("Interior", region_label))
    tail_df_ext_app <- tail_df_app %>% filter(grepl("Exterior", region_label))
    
    tail_df_int_app_dash <- make_manual_dashes(tail_df_int_app, xvar = "x_plot", on = 1, off = 1, group_vars = c("fatness_label", "model_label", "b", "region_label"))
    tail_df_ext_app_dash <- make_manual_dashes(tail_df_ext_app, xvar = "x_plot", on = 4, off = 4, group_vars = c("fatness_label", "model_label", "b", "region_label"))
    
    tail_df_app_dash <- bind_rows(tail_df_int_app_dash, tail_df_ext_app_dash)
    
    tail_log_plot <- ggplot() +
      geom_line(data = tail_df_sim, aes(x = x_plot, y = response_plot, color = combo_label, linetype = combo_label, linewidth = combo_label, alpha = combo_label), lineend = "round", na.rm = TRUE) +
      geom_line(data = tail_df_app_dash, aes(x = x_plot, y = response_plot, color = combo_label, linetype = combo_label, linewidth = combo_label, alpha = combo_label, group = dash_group), lineend = "round", na.rm = TRUE) +
      scale_y_log10() +
      scale_color_manual(name = legend_title, values = combo_colors[present_tail_combos], breaks = present_tail_combos, limits = present_tail_combos, drop = FALSE) +
      scale_linetype_manual(name = legend_title, values = combo_linetypes[present_tail_combos], breaks = present_tail_combos, limits = present_tail_combos, drop = FALSE) +
      scale_linewidth_manual(name = legend_title, values = combo_linewidths[present_tail_combos], breaks = present_tail_combos, limits = present_tail_combos, drop = FALSE) +
      scale_alpha_manual(name = legend_title, values = combo_alphas[present_tail_combos], breaks = present_tail_combos, limits = present_tail_combos, drop = FALSE, guide = "none") +
      facet_grid(b_label ~ region_label, scales = "free_x") +
      labs(x = "Spatial position x", y = "Transformed allele frequency, log scale", color = legend_title, linetype = legend_title, linewidth = legend_title) +
      shared_guides +
      theme_minimal(base_size = 11) + theme(panel.grid = element_blank(), axis.line = element_line(color = "black"), strip.text = element_text(face = "bold"), legend.position = "right", legend.title = element_text(face = "bold"))
    
    tail_kernel_tag <- ifelse(KERNEL == "dexp", "stretched_exponential", "weibull")
    tail_b_tag <- paste0("b", paste(TAIL_PLOT_BS, collapse = "_b"))
    tail_pdf <- if (SELECTION_TYPE == "asym_step") {
      paste0(out_dir, "multiresponse_", tail_kernel_tag, "_interior_exterior_log_decay_", solver_tag, "_", tail_b_tag, "_s1_", s1, "_s2_-", s2, "_", DOMINANCE_MODE, ".pdf")
    } else {
      paste0(out_dir, "multiresponse_", tail_kernel_tag, "_interior_exterior_log_decay_", solver_tag, "_", SELECTION_TYPE, "_", tail_b_tag, "_s1_", s1, "_s2_-", s2, "_", DOMINANCE_MODE, ".pdf")
    }
    
    if (TAIL_PLOT_SAVE_PDF) {
      ggsave(filename = tail_pdf, plot = tail_log_plot, width = 10, height = max(4.2, 2.8 * length(TAIL_PLOT_BS)), device = cairo_pdf)
      cat(sprintf("Saved log-scale interior/exterior decay plot to: %s\n", tail_pdf))
    }
  }
}