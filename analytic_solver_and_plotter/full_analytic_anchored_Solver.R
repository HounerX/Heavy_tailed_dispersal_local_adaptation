# ==============================================================================
# GPD SOURCE-DESTINATION IMPLEMENTATION: STANDALONE EXTERIOR TAIL
# - Uses explicit closed-form GPD asymptote for the Full Analytic Approx M_L.
# - Plots the analytic tail vs simulation for cline produced for a heavy-tailed distribution
# - Plots BOTH exact non-linear Nagylaki and linear exponential for Normal baseline.
# - Anchors p_b directly to the provided simulations for all solutions.
# ==============================================================================

library(ggplot2)
library(dplyr)
library(tidyr)
library(rootSolve)

theme_set(theme_minimal(base_size = 11))

# ==============================================================================
# 0. CONFIGURATION: TARGET & NORMAL FILES
# ==============================================================================
target_csv_file <- "./sims/additive_step/thecline_dexp_c0.2_1_b15_patch_s1_0.100_s2_-0.100_cline.csv"
normal_csv_file <- "./sims/additive_step/thecline_dexp_c2_1_b15_patch_s1_0.100_s2_-0.100_cline.csv"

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
cat(sprintf(" * B_VAL (Patch):   %s\n", B_VAL))
cat(sprintf(" * C_CODE (Tail):   %s (Val: %s)\n", C_CODE, C_VAL))
cat("====================================================\n\n")

S_INNER <- 0.1
S_OUTER <- 0.1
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

find_gamma_cutoff <- function(c_param, alpha_val, kernel_type = KERNEL) {
  opt <- optimize(
    f = function(thex) {
      val <- integrate(
        double_exponential_1,
        lower = -thex,
        upper = thex,
        c = c_param,
        alpha = alpha_val,
        moment = 4,
        kernel_type = kernel_type,
        rel.tol = .Machine$double.eps^0.10,
        subdivisions = 2000L
      )$value
      (val - 3)^2
    },
    interval = c(1e-6, 500)
  )
  opt$minimum
}

compute_tail_moments <- function(c_param, alpha_val, gamma_b, kernel_type = KERNEL) {
  sigma_star_sq_val <- integrate(
    double_exponential_1,
    lower = -gamma_b,
    upper = gamma_b,
    c = c_param,
    alpha = alpha_val,
    moment = 2,
    kernel_type = kernel_type,
    rel.tol = .Machine$double.eps^0.10,
    subdivisions = 2000L
  )$value
  
  mass_local <- get_mass_analytic(-gamma_b, gamma_b, c_param, alpha_val, kernel_type)
  
  list(
    sigma_star_sq = sigma_star_sq_val,
    m_tail = max(0, 1 - mass_local)
  )
}

compute_gpd_params <- function(c_param, alpha_val, gamma_b, m_tail, kernel_type = KERNEL) {
  if (m_tail <= 1e-12) return(list(sigma_tilde = NA_real_, xi = NA_real_))
  
  f_gamma <- kernel_density(gamma_b, c_param, alpha_val, kernel_type)
  if (f_gamma <= 0) return(list(sigma_tilde = NA_real_, xi = NA_real_))
  
  mu1_one_sided_num <- integrate(
    f = function(z) z * kernel_density(z + gamma_b, c_param, alpha_val, kernel_type),
    lower = 0,
    upper = Inf,
    rel.tol = .Machine$double.eps^0.10,
    subdivisions = 2000L
  )$value
  
  mu1_exact <- (2 / m_tail) * mu1_one_sided_num
  sigma_tilde <- m_tail / (2 * f_gamma)
  
  list(
    sigma_tilde = sigma_tilde,
    xi = 1 - sigma_tilde / mu1_exact
  )
}

# ==============================================================================
# 2. FFT & KERNEL BUILDERS FOR INTEGRAL SOLVERS
# ==============================================================================
make_gpd_positive_kernel <- function(m_tail, sigma_tilde, xi_val, gamma_b, dx, N) {
  dist_vec <- (0:(N - 1)) * dx
  mask_vec <- dist_vec > gamma_b
  k_pos <- rep(0, N)
  
  if (is.finite(m_tail) && m_tail > 0 && is.finite(sigma_tilde)) {
    d <- dist_vec[mask_vec]
    
    if (length(d) > 0) {
      z <- d - gamma_b
      
      if (abs(xi_val) <= 1e-8) {
        k_pos[mask_vec] <- (m_tail / (2 * sigma_tilde)) * exp(-z / sigma_tilde) * dx
      } else {
        base <- 1 + xi_val * z / sigma_tilde
        valid <- base > 0
        tmp <- rep(0, length(d))
        tmp[valid] <- (m_tail / (2 * sigma_tilde)) * base[valid]^(-1 / xi_val - 1) * dx
        k_pos[mask_vec] <- tmp
      }
    }
  }
  
  raw_grid_mass <- 2 * sum(k_pos)
  
  if (RENORMALIZE_GPD_TAIL_MASS && raw_grid_mass > 1e-12 && m_tail > 0) {
    k_pos <- k_pos * (m_tail / raw_grid_mass)
  }
  
  list(k_pos = k_pos, dist_vec = dist_vec)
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
  
  list(k_pos = k_pos, dist_vec = dist_vec)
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
  F_src <- fft(src_pad)
  conv <- fft(F_src * kernel_fft, inverse = TRUE) / L_pad
  Re(conv[1:length(source_vec)])
}

compute_source_profiles <- function(grid_x, b_val) {
  list(
    w_P = ifelse(abs(grid_x) <= b_val, 1.0, 0.0)
  )
}

# ==============================================================================
# 3. ANALYTICAL SOLVERS: EXTERIOR ONLY, ANCHORED TO SIMULATION P_B
# ==============================================================================

compute_analytical_cline_fast <- function(xs, b_val, s_out, sigma_star_sq, m_tail, M_L_vec, p_b_sim) {
  dx <- xs[2] - xs[1]
  D_star <- sigma_star_sq / 2
  rho_out <- sqrt((s_out + m_tail) / D_star)
  
  pos_idx <- which(xs >= 0)
  x_pos <- xs[pos_idx]
  idx_out <- which(x_pos > b_val)
  x_out <- x_pos[idx_out]
  
  M_L_pos <- M_L_vec[pos_idx]
  M_L_out <- M_L_pos[idx_out]
  
  C2 <- sum(exp(-rho_out * (x_out - b_val)) * M_L_out) * dx
  E2 <- exp(-rho_out * (x_out - b_val)) * C2
  
  int_left_out <- cumsum(exp(rho_out * x_out) * M_L_out) * dx
  int_right_out <- rev(cumsum(rev(exp(-rho_out * x_out) * M_L_out))) * dx
  int_right_out <- int_right_out - exp(-rho_out * x_out) * M_L_out * dx
  
  E1 <- exp(-rho_out * x_out) * int_left_out + exp(rho_out * x_out) * int_right_out
  I_out <- (E1 - E2) / (2 * D_star * rho_out)
  
  p_sol_pos <- rep(NA_real_, length(x_pos))
  p_sol_pos[which(x_pos <= b_val)] <- p_b_sim
  p_sol_pos[idx_out] <- p_b_sim * exp(-rho_out * (x_out - b_val)) + I_out
  
  p_sol <- numeric(length(xs))
  
  for (i in seq_along(xs)) {
    idx <- round(abs(xs[i]) / dx) + 1
    p_sol[i] <- p_sol_pos[min(max(idx, 1), length(p_sol_pos))]
  }
  
  pmax(pmin(p_sol, 1), 0)
}

compute_gpd_asymptote <- function(xs, b_val, s_out, sigma_star_sq, m_tail, p_b_sim, xi_val, sigma_tilde, gamma_b) {
  dx <- xs[2] - xs[1]
  D_star <- sigma_star_sq / 2
  Lambda_out <- s_out + m_tail
  rho_out <- sqrt(Lambda_out / D_star)
  
  pos_idx <- which(xs >= 0)
  x_pos <- xs[pos_idx]
  idx_out <- which(x_pos > b_val)
  x_out <- x_pos[idx_out]
  
  z_gamma_minus <- x_out - b_val - gamma_b
  z_gamma_plus  <- x_out + b_val - gamma_b
  
  base_minus <- pmax(1 + xi_val * z_gamma_minus / sigma_tilde, 0)
  base_plus  <- pmax(1 + xi_val * z_gamma_plus / sigma_tilde, 0)
  
  if (abs(xi_val) <= 1e-8) {
    ML_algebraic <- (m_tail / 2) * (
      exp(-z_gamma_minus / sigma_tilde) -
        exp(-z_gamma_plus / sigma_tilde)
    )
  } else {
    ML_algebraic <- (m_tail / 2) * (
      base_minus^(-1 / xi_val) -
        base_plus^(-1 / xi_val)
    )
  }
  
  p_out <- p_b_sim * exp(-rho_out * (x_out - b_val)) + (ML_algebraic / Lambda_out)
  
  p_sol_pos <- rep(NA_real_, length(x_pos))
  p_sol_pos[which(x_pos <= b_val)] <- p_b_sim
  p_sol_pos[idx_out] <- p_out
  
  p_sol <- numeric(length(xs))
  
  for (i in seq_along(xs)) {
    idx <- round(abs(xs[i]) / dx) + 1
    p_sol[i] <- p_sol_pos[min(max(idx, 1), length(p_sol_pos))]
  }
  
  pmax(pmin(p_sol, 1), 0)
}

compute_exact_cdf_asymptote <- function(xs, b_val, s_out, sigma_star_sq, m_tail, p_b_sim, c_param, alpha_val, gamma_b, kernel_type) {
  dx <- xs[2] - xs[1]
  D_star <- sigma_star_sq / 2
  Lambda_out <- s_out + m_tail
  rho_out <- sqrt(Lambda_out / D_star)
  
  pos_idx <- which(xs >= 0)
  x_pos <- xs[pos_idx]
  idx_out <- which(x_pos > b_val)
  x_out <- x_pos[idx_out]
  
  ML_algebraic <- numeric(length(x_out))
  
  for (i in seq_along(x_out)) {
    L_lim <- max(x_out[i] - b_val, gamma_b)
    R_lim <- x_out[i] + b_val
    
    if (L_lim < R_lim) {
      ML_algebraic[i] <- get_mass_analytic(L_lim, R_lim, c_param, alpha_val, kernel_type)
    } else {
      ML_algebraic[i] <- 0
    }
  }
  
  p_out <- p_b_sim * exp(-rho_out * (x_out - b_val)) + (ML_algebraic / Lambda_out)
  
  p_sol_pos <- rep(NA_real_, length(x_pos))
  p_sol_pos[which(x_pos <= b_val)] <- p_b_sim
  p_sol_pos[idx_out] <- p_out
  
  p_sol <- numeric(length(xs))
  
  for (i in seq_along(xs)) {
    idx <- round(abs(xs[i]) / dx) + 1
    p_sol[i] <- p_sol_pos[min(max(idx, 1), length(p_sol_pos))]
  }
  
  pmax(pmin(p_sol, 1), 0)
}

compute_normal_exact_nagylaki <- function(xs, b_val, s_in, s_out, p_b_sim) {
  sigma_star_sq <- 1.0
  k <- sqrt(2 * s_in * b_val^2 / sigma_star_sq)
  alpha <- sqrt(s_out / s_in)
  
  C_const <- atanh(sqrt(max(0, 1 - (2 / 3) * p_b_sim)))
  
  sech2 <- function(z) {
    out <- numeric(length(z))
    big <- z > 350
    out[big] <- 4 * exp(-2 * z[big])
    out[!big] <- 1 / cosh(z[!big])^2
    out
  }
  
  p_sol <- numeric(length(xs))
  
  for (i in seq_along(xs)) {
    x_abs <- abs(xs[i])
    
    if (x_abs > b_val) {
      arg <- (alpha * k / 2) * ((x_abs / b_val) - 1) + C_const
      p_sol[i] <- 1.5 * sech2(arg)
    } else {
      p_sol[i] <- p_b_sim
    }
  }
  
  pmax(pmin(p_sol, 1), 0)
}

compute_normal_linear_asymptote <- function(xs, b_val, s_out, p_b_sim) {
  rho_out <- sqrt(s_out / (1.0 / 2))
  
  p_sol <- numeric(length(xs))
  
  for (i in seq_along(xs)) {
    x_abs <- abs(xs[i])
    p_sol[i] <- ifelse(
      x_abs > b_val,
      p_b_sim * exp(-rho_out * (x_abs - b_val)),
      p_b_sim
    )
  }
  
  pmax(pmin(p_sol, 1), 0)
}

# ==============================================================================
# 4. SOLVER ROUTER
# ==============================================================================
generate_analytical_solution <- function(c_value, label_str, mode, p_b_sim, custom_model_label) {
  use_kernel <- ifelse(c_value == 2, "dexp", KERNEL)
  alpha_val <- solve_alpha_unit_variance(c_value, use_kernel)
  gamma_b <- find_gamma_cutoff(c_value, alpha_val, use_kernel)
  tail_info <- compute_tail_moments(c_value, alpha_val, gamma_b, use_kernel)
  
  if (mode == "gpd_asymptote") {
    gpd_info <- compute_gpd_params(c_value, alpha_val, gamma_b, tail_info$m_tail, use_kernel)
    
    sol_final <- compute_gpd_asymptote(
      xs,
      B_VAL,
      S_OUTER,
      tail_info$sigma_star_sq,
      tail_info$m_tail,
      p_b_sim,
      gpd_info$xi,
      gpd_info$sigma_tilde,
      gamma_b
    )
  } else if (mode == "exact_cdf_asymptote") {
    sol_final <- compute_exact_cdf_asymptote(
      xs,
      B_VAL,
      S_OUTER,
      tail_info$sigma_star_sq,
      tail_info$m_tail,
      p_b_sim,
      c_value,
      alpha_val,
      gamma_b,
      use_kernel
    )
  } else {
    gpd_info <- compute_gpd_params(c_value, alpha_val, gamma_b, tail_info$m_tail, use_kernel)
    
    if (mode == "exact_integral") {
      kernel_info <- make_original_positive_kernel(c_value, alpha_val, gamma_b, dx, N, use_kernel)
    } else if (mode == "approx_integral") {
      kernel_info <- make_gpd_positive_kernel(
        tail_info$m_tail,
        gpd_info$sigma_tilde,
        gpd_info$xi,
        gamma_b,
        dx,
        N
      )
    }
    
    fft_info <- build_fft_kernel(kernel_info, N)
    source_profiles <- compute_source_profiles(xs, B_VAL)
    
    M_L_vec <- fft_conv_real(
      source_profiles$w_P,
      fft_info$kernel_fft,
      fft_info$L_pad
    )
    
    sol_final <- compute_analytical_cline_fast(
      xs,
      B_VAL,
      S_OUTER,
      tail_info$sigma_star_sq,
      tail_info$m_tail,
      M_L_vec,
      p_b_sim
    )
  }
  
  data.frame(
    x = xs,
    response = sol_final,
    model_label = custom_model_label,
    fatness_label = label_str
  )
}

# ==============================================================================
# 5. LOAD SIMULATIONS & RUN PIPELINE
# ==============================================================================
cat("Loading Simulation Data & Extracting Initial Bounds...\n")

raw_sim_target <- read.table(target_csv_file, sep = ",", header = TRUE)
pb_sim_target <- raw_sim_target[[2]][which.min(abs(raw_sim_target$x - B_VAL))]

raw_sim_normal <- read.table(normal_csv_file, sep = ",", header = TRUE)
pb_sim_normal <- raw_sim_normal[[2]][which.min(abs(raw_sim_normal$x - B_VAL))]

df_sim_target <- data.frame(
  x = raw_sim_target$x,
  response = raw_sim_target[[2]],
  model_label = "Simulation",
  fatness_label = target_fatness_label
)

df_sim_normal <- data.frame(
  x = raw_sim_normal$x,
  response = raw_sim_normal[[2]],
  model_label = "Simulation",
  fatness_label = normal_fatness_label
)

cat("Computing Analytical Solutions Anchored to Sim pb...\n")

df_csic_normal_exact <- data.frame(
  x = xs,
  response = compute_normal_exact_nagylaki(xs, B_VAL, S_INNER, S_OUTER, pb_sim_normal),
  model_label = "Exact Non-Linear (Nagylaki)",
  fatness_label = normal_fatness_label
)

df_csic_normal_approx <- data.frame(
  x = xs,
  response = compute_normal_linear_asymptote(xs, B_VAL, S_OUTER, pb_sim_normal),
  model_label = "Asymptote Analytic",
  fatness_label = normal_fatness_label
)

df_csic_target_exact_int <- generate_analytical_solution(
  C_VAL,
  target_fatness_label,
  mode = "exact_integral",
  p_b_sim = pb_sim_target,
  custom_model_label = "Exact M_L Integral"
)

df_csic_target_approx_int <- generate_analytical_solution(
  C_VAL,
  target_fatness_label,
  mode = "approx_integral",
  p_b_sim = pb_sim_target,
  custom_model_label = "Approx M_L Integral"
)

df_csic_target_approx_no_int <- generate_analytical_solution(
  C_VAL,
  target_fatness_label,
  mode = "gpd_asymptote",
  p_b_sim = pb_sim_target,
  custom_model_label = "Full Analytic Approx M_L"
)

df_csic_target_exact_cdf_no_int <- generate_analytical_solution(
  C_VAL,
  target_fatness_label,
  mode = "exact_cdf_asymptote",
  p_b_sim = pb_sim_target,
  custom_model_label = "Full analytic Exact M_L"
)

df_plot <- bind_rows(
  df_csic_normal_exact,
  df_csic_normal_approx,
  df_csic_target_exact_int,
  df_csic_target_approx_int,
  df_csic_target_approx_no_int,
  df_csic_target_exact_cdf_no_int,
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

make_manual_dashes <- function(dat, xvar = "x", base_on = 1.0, base_off = 0.8) {
  if (nrow(dat) == 0) {
    return(mutate(dat, dash_group = factor(character(0))))
  }
  
  dat %>%
    arrange(combo_label, .data[[xvar]]) %>%
    group_by(combo_label) %>%
    mutate(
      .on_len = case_when(
        grepl("Exact M_L Integral", combo_label) ~ base_on * 0.5,
        grepl("Approx M_L Integral", combo_label) ~ base_on * 1.5,
        grepl("Full Analytic Approx M_L", combo_label) ~ base_on * 2.0,
        grepl("Full analytic Exact M_L", combo_label) ~ base_on * 3.0,
        grepl("Exact Non-Linear", combo_label) ~ base_on * 1.0,
        grepl("Linear Asymptote", combo_label) ~ base_on * 2.0,
        TRUE ~ base_on
      ),
      .off_len = case_when(
        grepl("Exact M_L Integral", combo_label) ~ base_off * 1.5,
        grepl("Approx M_L Integral", combo_label) ~ base_off * 0.5,
        grepl("Full Analytic Approx M_L", combo_label) ~ base_off * 1.0,
        grepl("Full analytic Exact M_L", combo_label) ~ base_off * 0.8,
        grepl("Exact Non-Linear", combo_label) ~ base_off * 2.0,
        grepl("Linear Asymptote", combo_label) ~ base_off * 1.0,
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

my_colors[grepl("Exact M_L Integral", names(my_colors))] <- "#FF8C00"
my_colors[grepl("Approx M_L Integral", names(my_colors))] <- "#4DAF4A"
my_colors[grepl("Full Analytic Approx M_L", names(my_colors))] <- "#984EA3"
my_colors[grepl("Full analytic Exact M_L", names(my_colors))] <- "#A65628"
my_colors[grepl("Exact Non-Linear", names(my_colors))] <- "darkblue"
my_colors[grepl("Linear Asymptote", names(my_colors))] <- "deepskyblue"

my_linetypes <- setNames(
  ifelse(grepl("Simulation", combo_levels), "solid", "22"),
  combo_levels
)

my_linewidths <- setNames(
  ifelse(grepl("Simulation", combo_levels), 1.10, 2.35),
  combo_levels
)

my_linewidths[grepl("Exact M_L Integral", names(my_linewidths))] <- 2.35 * 0.9
my_linewidths[grepl("Approx M_L Integral", names(my_linewidths))] <- 2.35 * 0.7
my_linewidths[grepl("Full Analytic Approx M_L", names(my_linewidths))] <- 2.35 * 0.6
my_linewidths[grepl("Full analytic Exact M_L", names(my_linewidths))] <- 2.35 * 0.65
my_linewidths[grepl("Exact Non-Linear", names(my_linewidths))] <- 2.35 * 0.9
my_linewidths[grepl("Linear Asymptote", names(my_linewidths))] <- 2.35 * 0.6

scale_color_shared <- scale_color_manual(values = my_colors, drop = FALSE)
scale_linetype_shared <- scale_linetype_manual(values = my_linetypes, drop = FALSE)
scale_linewidth_shared <- scale_linewidth_manual(values = my_linewidths, drop = FALSE)

shared_guides <- guides(
  color = guide_legend(
    title = "Dispersal & Model",
    keywidth = grid::unit(1.8, "lines"),
    keyheight = grid::unit(0.85, "lines"),
    override.aes = list(alpha = 1)
  ),
  linetype = guide_legend(
    title = "Dispersal & Model",
    keywidth = grid::unit(1.8, "lines"),
    keyheight = grid::unit(0.85, "lines"),
    override.aes = list(alpha = 1)
  ),
  linewidth = guide_legend(
    title = "Dispersal & Model",
    keywidth = grid::unit(1.8, "lines"),
    keyheight = grid::unit(0.85, "lines"),
    override.aes = list(alpha = 1)
  )
)

df_ext <- df_plot %>%
  filter(x >= B_VAL, response > TAIL_PLOT_MIN_RESPONSE) %>%
  mutate(response_plot = pmax(response, .Machine$double.eps))

if (!is.null(TAIL_PLOT_MAX_X_EXTERIOR)) {
  df_ext <- df_ext %>%
    filter(x <= TAIL_PLOT_MAX_X_EXTERIOR)
}

df_ext_sim <- df_ext %>%
  filter(model_class == "Simulation")

df_ext_app <- df_ext %>%
  filter(model_class == "Analytic")

df_ext_app_dash <- make_manual_dashes(
  df_ext_app,
  xvar = "x",
  base_on = 4,
  base_off = 4
)

# ==============================================================================
# 7. GENERATE STANDALONE EXTERIOR TAIL PLOT
# ==============================================================================
cat("Generating Standalone Exterior Tail Plot...\n")

p_tail <- ggplot() +
  geom_line(
    data = df_ext_sim,
    aes(
      x = x,
      y = response_plot,
      color = combo_label,
      linetype = combo_label,
      linewidth = combo_label
    ),
    alpha = 0.65,
    lineend = "butt",
    na.rm = TRUE
  ) +
  geom_line(
    data = df_ext_app_dash,
    aes(
      x = x,
      y = response_plot,
      color = combo_label,
      linetype = combo_label,
      linewidth = combo_label,
      group = dash_group
    ),
    alpha = 1.00,
    lineend = "butt",
    na.rm = TRUE
  ) +
  scale_y_log10() +
  scale_color_shared +
  scale_linetype_shared +
  scale_linewidth_shared +
  labs(
    title = "Exterior Tail Analytical vs Simulation (x >= b)",
    x = "Distance from patch center (x)",
    y = "Allele frequency p(x), log scale"
  ) +
  shared_guides +
  theme(
    panel.grid = element_blank(),
    axis.line = element_line(color = "black", linewidth = 0.75),
    
    legend.position = c(0.02, 0.02),
    legend.justification = c(0, 0),
    legend.background = element_rect(
      fill = scales::alpha("white", 0.82),
      color = "grey60",
      linewidth = 0.35
    ),
    legend.box.background = element_blank(),
    
    legend.title = element_text(face = "bold", size = 13),
    legend.text = element_text(size = 11),
    legend.key.size = grid::unit(0.9, "lines"),
    legend.spacing.y = grid::unit(0.15, "lines")
  )

print(p_tail)

dir.create("Theory_figures", showWarnings = FALSE)

ggsave(
  paste0(
    "Theory_figures/plot_comparison_exterior_tail_",
    tools::file_path_sans_ext(basename(target_csv_file)),
    "_analytic.pdf"
  ),
  p_tail,
  width = 9,
  height = 6,
  device = cairo_pdf
)

cat("Success.\n")