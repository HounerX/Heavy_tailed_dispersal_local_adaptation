# CLOSED-FORM GPD SOURCE-DESTINATION IMPLEMENTATION - TARGET & NORMAL COMPARISON
# - Takes exactly ONE hardcoded target simulation CSV file.
# - Automatically reconstructs the normal baseline filename based on target parameters.
# - Parses config (b, c, kernel, selection, dominance) directly from the target filename.
# - Evaluates gamma, truncated moments, GPD matching parameters, and GPD moments in closed form.
# - Step selection uses the explicit closed-form M_L source; general selection uses J_* from w_*.
# - Computes SSS approximation for all supported kernels (dweibull, dexp, mixnorm).
# - Outputs a 3-panel composite plot preserving exact log-decay data handling.
# ==============================================================================

library(ggplot2)
library(dplyr)
library(tidyr) 
library(patchwork)
library(Matrix)

theme_set(theme_minimal(base_size = 11))

# ==============================================================================
# 0. CONFIGURATION: TARGET & NORMAL FILES
# ==============================================================================
# Replace these strings with your exact file paths
target_csv_file <- "../sims/additive_step/thecline_dexp_c0.20_1_b15_patch_s1_0.050_s2_-0.050_cline.csv"

# --- TOGGLE FOR ORIGINAL KERNEL TAIL --- (FALSE uses the GPD approximation rather than the original tail)
USE_ORIGINAL_FY <- FALSE 

filename_only <- tolower(basename(target_csv_file))

cpp_float_str <- function(val) sprintf("%.3f", val)

# --- PARSE PARAMETERS FROM TARGET FILENAME ---
if (grepl("dmixnorm", filename_only)) {
  KERNEL <- "mixnorm"
} else if (grepl("dweibull", filename_only)) {
  KERNEL <- "dweibull"
} else {
  KERNEL <- "dexp"
}

if (grepl("sigmoid", filename_only)) {
  SELECTION_TYPE <- "sigmoid"
} else if (grepl("linear", filename_only)) {
  SELECTION_TYPE <- "linear"
} else {
  SELECTION_TYPE <- "asym_step"
}

DOMINANCE_MODE <- "additive"
if (!DOMINANCE_MODE %in% c("additive", "dominant")) {
  stop("DOMINANCE_MODE must be either 'additive' or 'dominant'.")
}

# Match the deterministic dominant update used by the C++ simulator
DOMINANT_REACTION_FORM <- "cpp_euler"

SIGMOID_K <- 0.38  #0.38 for s1 and s2=0.1 #0.76 for s1 and s2=0.05; 
#the k depends on the slope chosen and here it is default for slope=0.019 
#similar to the emperical slope of the moth selection landscape we use in the paper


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

# Parse s1 and s2 from the target filename
s1_match <- regmatches(filename_only, regexpr("s1_[0-9\\.]+", filename_only))
if (length(s1_match) > 0) s1 <- as.numeric(sub("s1_", "", s1_match)) else s1 <- 0.1

s2_match <- regmatches(filename_only, regexpr("s2_-[0-9\\.]+", filename_only))
if (length(s2_match) > 0) s2 <- abs(as.numeric(sub("s2_-", "", s2_match))) else s2 <- 0.1

S_INNER <- s1
S_OUTER <- s2

# --- DYNAMICALLY CONSTRUCT NORMAL FILE ---
file_sims <- paste0(dirname(target_csv_file), "/")
type_str <- if (SELECTION_TYPE == "asym_step") "patch" else SELECTION_TYPE

normal_csv_file <- paste0(
  file_sims,
  "thecline_dexp_c2_1_b", B_VAL,
  "_", type_str,
  "_s1_", cpp_float_str(s1),
  "_s2_", cpp_float_str(-s2),
  "_cline.csv"
)

if (!file.exists(target_csv_file)) stop(sprintf("Cannot find target file: %s", target_csv_file))
if (!file.exists(normal_csv_file)) stop(sprintf("Cannot find normal file: %s", normal_csv_file))

kernel_label <- switch(
  KERNEL,
  "dweibull" = "Weibull",
  "mixnorm"  = "Mixture of normals",
  "Stretched exponential"
)
target_fatness_label <- paste0(kernel_label, " (c=", C_VAL, ")")
normal_fatness_label <- "Normal"

cat("====================================================\n")
cat(sprintf("Target File: '%s'\n", target_csv_file))
cat(sprintf("Normal File: '%s'\n", normal_csv_file))
cat(sprintf(" - DOMINANCE_MODE:  %s\n", DOMINANCE_MODE))
cat(sprintf(" - DOMINANT_FORM:   %s\n", DOMINANT_REACTION_FORM))
cat(sprintf(" - SELECTION_TYPE:  %s\n", SELECTION_TYPE))
cat(sprintf(" - KERNEL:          %s\n", KERNEL))
cat(sprintf(" - B_VAL (Patch):   %s\n", B_VAL))
cat(sprintf(" - C_CODE (Tail):   %s (Val: %s)\n", C_CODE, C_VAL))
cat(sprintf(" - MODE:            %s\n", ifelse(USE_ORIGINAL_FY, "SSS approximation (original tail)", "SSS approximation (closed-form GPD)")))
cat("====================================================\n\n")


domain_bound <- 250
dx <- 0.25
xs <- seq(-domain_bound, domain_bound, by = dx)
N  <- length(xs)

# ==============================================================================
# 1. CLOSED-FORM MATH HELPERS & SSS SOLVER
# ==============================================================================

TAIL_MASS_TOL <- 1e-12
XI_ZERO_TOL   <- 1e-8

mixnorm_params <- function(c) {
  bounded_c <- max(3.0, c)
  p <- 1.0
  sigma2 <- 1.0
  if (bounded_c > 3.001) {
    p <- 1.0 - 2.0 / bounded_c
    sigma2 <- (bounded_c - 2.0) +
      sqrt(1.5 * (bounded_c - 2.0) * (bounded_c - 3.0))
  }
  list(p = p, sigma2 = sigma2)
}

log_upper_gamma <- function(shape, x) {
  lgamma(shape) + pgamma(x, shape = shape, lower.tail = FALSE, log.p = TRUE)
}

solve_alpha_unit_variance <- function(c, kernel_type = KERNEL) {
  if (kernel_type == "dweibull") {
    return(1 / sqrt(gamma(1 + 2 / c)))
  }
  if (kernel_type == "mixnorm") {
    par <- mixnorm_params(c)
    unscaled_variance <- par$p + (1 - par$p) * par$sigma2
    return(1 / sqrt(unscaled_variance))
  }
  sqrt(gamma(1 / c) / gamma(3 / c))
}

kernel_density <- function(x, c, alpha, kernel_type = KERNEL) {
  if (kernel_type == "dweibull") {
    ax <- abs(x)
    dens <- numeric(length(ax))
    positive <- ax > 0
    dens[positive] <- (c / (2 * alpha)) *
      (ax[positive] / alpha)^(c - 1) *
      exp(-(ax[positive] / alpha)^c)
    if (any(!positive)) {
      dens[!positive] <- if (c < 1) Inf else if (c == 1) 1 / (2 * alpha) else 0
    }
    return(dens)
  }
  
  if (kernel_type == "mixnorm") {
    par <- mixnorm_params(c)
    sd1 <- alpha
    sd2 <- alpha * sqrt(par$sigma2)
    return(
      par$p * dnorm(x, mean = 0, sd = sd1) +
        (1 - par$p) * dnorm(x, mean = 0, sd = sd2)
    )
  }
  
  (c / (2 * alpha * gamma(1 / c))) * exp(-(abs(x) / alpha)^c)
}

kernel_cdf <- function(x, c, alpha, kernel_type = KERNEL) {
  if (kernel_type == "dweibull") {
    ax <- abs(x)
    tail_term <- exp(-(ax / alpha)^c)
    return(ifelse(x >= 0, 1 - 0.5 * tail_term, 0.5 * tail_term))
  }
  
  if (kernel_type == "mixnorm") {
    par <- mixnorm_params(c)
    sd1 <- alpha
    sd2 <- alpha * sqrt(par$sigma2)
    return(
      par$p * pnorm(x, mean = 0, sd = sd1) +
        (1 - par$p) * pnorm(x, mean = 0, sd = sd2)
    )
  }
  
  0.5 + 0.5 * sign(x) *
    pgamma((abs(x) / alpha)^c, shape = 1 / c, lower.tail = TRUE)
}

normal_even_moment <- function(sd, moment) {
  sd^moment * 2^(moment / 2) * gamma((moment + 1) / 2) / sqrt(pi)
}

total_even_moment_closed <- function(c, alpha, moment, kernel_type = KERNEL) {
  if (kernel_type == "dweibull") {
    return(alpha^moment * gamma(1 + moment / c))
  }
  
  if (kernel_type == "mixnorm") {
    par <- mixnorm_params(c)
    sd1 <- alpha
    sd2 <- alpha * sqrt(par$sigma2)
    return(
      par$p * normal_even_moment(sd1, moment) +
        (1 - par$p) * normal_even_moment(sd2, moment)
    )
  }
  
  alpha^moment * gamma((moment + 1) / c) / gamma(1 / c)
}

truncated_even_moment_closed <- function(gamma_cut, c, alpha, moment,
                                         kernel_type = KERNEL) {
  if (!is.finite(gamma_cut)) {
    return(total_even_moment_closed(c, alpha, moment, kernel_type))
  }
  if (gamma_cut <= 0) return(0)
  
  if (kernel_type == "mixnorm") {
    par <- mixnorm_params(c)
    sd1 <- alpha
    sd2 <- alpha * sqrt(par$sigma2)
    shape <- (moment + 1) / 2
    
    truncated_normal <- function(sd) {
      normal_even_moment(sd, moment) *
        pgamma(gamma_cut^2 / (2 * sd^2), shape = shape, lower.tail = TRUE)
    }
    
    return(
      par$p * truncated_normal(sd1) +
        (1 - par$p) * truncated_normal(sd2)
    )
  }
  
  t_gamma <- (gamma_cut / alpha)^c
  shape <- if (kernel_type == "dweibull") {
    1 + moment / c
  } else {
    (moment + 1) / c
  }
  
  total_even_moment_closed(c, alpha, moment, kernel_type) *
    pgamma(t_gamma, shape = shape, lower.tail = TRUE)
}

find_gamma_cutoff <- function(c_param, alpha_val, kernel_type = KERNEL) {
  # Manuscript criterion: gamma minimizes [mu_4(gamma)-3 sigma^4]^2.
  # Unit variance is imposed, so the target is 3. The truncated fourth moment
  # is monotone, hence the finite solution is the unique root mu_4(gamma)=3.
  target_fourth <- 3
  full_fourth <- total_even_moment_closed(
    c_param, alpha_val, moment = 4, kernel_type = kernel_type
  )
  
  if (full_fourth <= target_fourth * (1 + 1e-12)) {
    return(Inf)
  }
  
  upper <- max(1, alpha_val)
  while (
    truncated_even_moment_closed(
      upper, c_param, alpha_val, moment = 4, kernel_type = kernel_type
    ) < target_fourth
  ) {
    upper <- 2 * upper
    if (!is.finite(upper) || upper > 1e8) {
      stop("Could not bracket the closed-form gamma cutoff.")
    }
  }
  
  uniroot(
    function(g) {
      truncated_even_moment_closed(
        g, c_param, alpha_val, moment = 4, kernel_type = kernel_type
      ) - target_fourth
    },
    interval = c(0, upper),
    tol = 1e-12
  )$root
}

compute_tail_moments_closed <- function(c_param, alpha_val, gamma_b,
                                        kernel_type = KERNEL) {
  if (!is.finite(gamma_b)) {
    return(list(
      sigma_global = 1,
      sigma_star_sq = 1,
      m_tail = 0,
      sigma_tail_sq = 0,
      ell_tail_sq = 0,
      threshold_density = 0,
      mean_excess = 0
    ))
  }
  
  if (kernel_type == "mixnorm") {
    par <- mixnorm_params(c_param)
    weights <- c(par$p, 1 - par$p)
    sds <- c(alpha_val, alpha_val * sqrt(par$sigma2))
    a <- gamma_b / sds
    one_sided_tail <- pnorm(a, lower.tail = FALSE)
    weighted_tail <- sum(weights * one_sided_tail)
    
    m_tail <- 2 * weighted_tail
    f_gamma <- sum(weights * dnorm(gamma_b, mean = 0, sd = sds))
    
    one_sided_excess_num <- sum(
      weights * (sds * dnorm(a) - gamma_b * one_sided_tail)
    )
    mean_excess <- one_sided_excess_num / weighted_tail
    
  } else {
    t_gamma <- (gamma_b / alpha_val)^c_param
    
    if (kernel_type == "dweibull") {
      m_tail <- exp(-t_gamma)
      log_f_gamma <- log(c_param) - log(2) - log(alpha_val) +
        (c_param - 1) * log(gamma_b / alpha_val) - t_gamma
      
      # E[X-gamma | X>gamma] for X=|Y|.
      log_mu1 <- log(alpha_val / c_param) + t_gamma +
        log_upper_gamma(1 / c_param, t_gamma)
      mean_excess <- exp(log_mu1)
      
    } else {
      a0 <- 1 / c_param
      log_m_tail <- pgamma(
        t_gamma, shape = a0, lower.tail = FALSE, log.p = TRUE
      )
      m_tail <- exp(log_m_tail)
      log_f_gamma <- log(c_param) - log(2) - log(alpha_val) -
        lgamma(a0) - t_gamma
      
      log_mean_x_over_gamma <- log(alpha_val / gamma_b) +
        log_upper_gamma(2 / c_param, t_gamma) -
        log_upper_gamma(1 / c_param, t_gamma)
      mean_excess <- gamma_b * expm1(log_mean_x_over_gamma)
    }
    
    f_gamma <- exp(log_f_gamma)
  }
  
  sigma_star_sq_val <- truncated_even_moment_closed(
    gamma_b, c_param, alpha_val, moment = 2, kernel_type = kernel_type
  )
  sigma_tail_sq_val <- max(0, 1 - sigma_star_sq_val)
  ell_tail_sq_original <- if (m_tail > TAIL_MASS_TOL) {
    sigma_tail_sq_val / (2 * m_tail)
  } else {
    0
  }
  
  list(
    sigma_global = 1,
    sigma_star_sq = sigma_star_sq_val,
    m_tail = m_tail,
    sigma_tail_sq = sigma_tail_sq_val,
    ell_tail_sq = ell_tail_sq_original,
    threshold_density = f_gamma,
    mean_excess = mean_excess
  )
}

derive_gpd_proxy_closed <- function(gamma_b, tail_info) {
  m_tail <- tail_info$m_tail
  
  if (!is.finite(gamma_b) || !is.finite(m_tail) || m_tail <= TAIL_MASS_TOL) {
    return(list(
      active = FALSE,
      scale = NA_real_,
      shape = NA_real_,
      mean_excess = 0,
      sigma_tail_proxy_sq = 0,
      ell_tail_sq = 0
    ))
  }
  
  f_gamma <- tail_info$threshold_density
  mu1 <- tail_info$mean_excess
  if (!is.finite(f_gamma) || f_gamma <= 0) {
    stop("The generating density at gamma must be positive and finite.")
  }
  if (!is.finite(mu1) || mu1 <= 0) {
    stop("The generating mean excess above gamma must be positive and finite.")
  }
  
  # Manuscript matching equations:
  # sigma_tilde = m_tail / [2 f(gamma)]
  # xi          = 1 - sigma_tilde / mu1
  scale_param <- m_tail / (2 * f_gamma)
  shape_param <- 1 - scale_param / mu1
  
  if (!is.finite(scale_param) || scale_param <= 0) {
    stop("Closed-form GPD scale is invalid.")
  }
  if (!is.finite(shape_param) || shape_param >= 0.5) {
    stop(sprintf(
      "Closed-form GPD shape xi=%.8g is not below 1/2; the proxy second moment is not finite.",
      shape_param
    ))
  }
  
  # Z~GPD(scale,xi): E[Z^2]=2 scale^2/[(1-xi)(1-2xi)].
  second_excess_moment <- 2 * scale_param^2 /
    ((1 - shape_param) * (1 - 2 * shape_param))
  conditional_y2 <- gamma_b^2 + 2 * gamma_b * mu1 + second_excess_moment
  
  list(
    active = TRUE,
    scale = scale_param,
    shape = shape_param,
    mean_excess = mu1,
    sigma_tail_proxy_sq = m_tail * conditional_y2,
    ell_tail_sq = conditional_y2 / 2
  )
}

gpd_survival_excess <- function(z, scale_param, shape_param) {
  z <- pmax(z, 0)
  if (abs(shape_param) < XI_ZERO_TOL) {
    return(exp(-z / scale_param))
  }
  
  base <- 1 + shape_param * z / scale_param
  ans <- numeric(length(z))
  valid <- base > 0
  ans[valid] <- exp(-log1p(shape_param * z[valid] / scale_param) / shape_param)
  ans
}

gpd_patch_influx_closed <- function(grid_x, b_val, gamma_b, m_tail,
                                    scale_param, shape_param) {
  # Exact Eq. sd_ML_GPD_closed for the hard patch donor w_P=1{|z|<=b}.
  if (b_val <= 0 || !is.finite(gamma_b) || m_tail <= TAIL_MASS_TOL) {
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

original_patch_influx_closed <- function(grid_x, b_val, gamma_b,
                                         c_param, alpha_val, kernel_type) {
  # Exact CDF evaluation of the original-kernel patch source M_L(x).
  if (b_val <= 0 || !is.finite(gamma_b)) {
    return(rep(0, length(grid_x)))
  }
  
  Lx <- pmin(b_val, grid_x - gamma_b)
  Rx <- pmax(-b_val, grid_x + gamma_b)
  
  left_term <- numeric(length(grid_x))
  use_left <- Lx >= -b_val
  if (any(use_left)) {
    left_term[use_left] <-
      kernel_cdf(grid_x[use_left] + b_val, c_param, alpha_val, kernel_type) -
      kernel_cdf(grid_x[use_left] - Lx[use_left], c_param, alpha_val, kernel_type)
  }
  
  right_term <- numeric(length(grid_x))
  use_right <- Rx <= b_val
  if (any(use_right)) {
    right_term[use_right] <-
      kernel_cdf(grid_x[use_right] - Rx[use_right], c_param, alpha_val, kernel_type) -
      kernel_cdf(grid_x[use_right] - b_val, c_param, alpha_val, kernel_type)
  }
  
  pmax(left_term + right_term, 0)
}

make_gpd_positive_kernel <- function(gamma_b, m_tail, scale_param, shape_param,
                                     dx, N) {
  # Exact GPD probability in each positive-displacement grid cell. No finite-grid
  # renormalization is applied. This kernel is used only for the general J_* term.
  dist_vec <- (0:(N - 1)) * dx
  k_pos <- numeric(N)
  
  if (is.finite(gamma_b) && m_tail > TAIL_MASS_TOL) {
    bin_left <- pmax(0, dist_vec - dx / 2)
    bin_right <- dist_vec + dx / 2
    use_bin <- bin_right > gamma_b
    
    excess_left <- pmax(0, pmax(gamma_b, bin_left[use_bin]) - gamma_b)
    excess_right <- pmax(0, bin_right[use_bin] - gamma_b)
    
    k_pos[use_bin] <- (m_tail / 2) * (
      gpd_survival_excess(excess_left, scale_param, shape_param) -
        gpd_survival_excess(excess_right, scale_param, shape_param)
    )
  }
  
  list(k_pos = k_pos, dist_vec = dist_vec, grid_mass = 2 * sum(k_pos))
}

make_original_positive_kernel <- function(c_param, alpha_val, gamma_b, dx, N,
                                          kernel_type) {
  # Exact original-kernel probability in each positive-displacement grid cell.
  # No finite-grid renormalization is applied.
  dist_vec <- (0:(N - 1)) * dx
  k_pos <- numeric(N)
  
  if (is.finite(gamma_b)) {
    bin_left <- pmax(0, dist_vec - dx / 2)
    bin_right <- dist_vec + dx / 2
    use_bin <- bin_right > gamma_b
    effective_left <- pmax(gamma_b, bin_left[use_bin])
    
    k_pos[use_bin] <-
      kernel_cdf(bin_right[use_bin], c_param, alpha_val, kernel_type) -
      kernel_cdf(effective_left, c_param, alpha_val, kernel_type)
  }
  
  list(k_pos = k_pos, dist_vec = dist_vec, grid_mass = 2 * sum(k_pos))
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
  F_src <- fft(src_pad)
  conv <- fft(F_src * kernel_fft, inverse = TRUE) / L_pad
  Re(conv[1:length(source_vec)])
}

get_selection_vec <- function(grid_x, s_in, s_out, b_val, type) {
  s_out_mag <- abs(s_out)
  if (type == "linear") {
    if (b_val <= 0) return(rep(-s_out_mag, length(grid_x)))
    raw_s <- s_in * (1 - abs(grid_x) / b_val)
    return(pmax(raw_s, -s_out_mag))
  }
  
  if (type == "sigmoid") {
    if (b_val <= 0) return(rep(-s_out_mag, length(grid_x)))
    in_mag <- max(s_in, 1e-12)
    out_mag <- max(s_out_mag, 1e-12)
    shift <- log(out_mag / in_mag)
    z <- SIGMOID_K * (abs(grid_x) - b_val) - shift
    fraction <- ifelse(
      z >= 0,
      1 / (1 + exp(-z)),
      exp(z) / (1 + exp(z))
    )
    return(s_in + (-s_out_mag - s_in) * fraction)
  }
  
  ifelse(abs(grid_x) <= b_val, s_in, -s_out_mag)
}

selection_reaction_term <- function(p, s_val) {
  if (DOMINANCE_MODE == "dominant") {
    if (DOMINANT_REACTION_FORM == "cpp_euler") {
      return(s_val * p * (1 - p)^2)
    }
    return((s_val * p * (1 - p)^2) / (1 + s_val * (2 * p - p^2)))
  }
  s_val * p * (1 - p)
}

solve_pde_iterative_core <- function(sigma_star_sq, s_in, s_out, Influx_vec,
                                     ml_val, grid_x, b_val, selection_type,
                                     start_full = NULL) {
  n <- length(grid_x)
  curr_dx <- grid_x[2] - grid_x[1]
  s_vec <- get_selection_vec(grid_x, s_in, s_out, b_val, selection_type)
  D_local <- max(sigma_star_sq / 2, 1e-8)
  
  dt <- 2.0
  diag_val <- (1 / dt) + (2 * D_local / curr_dx^2) + ml_val
  off_val <- -D_local / curr_dx^2
  
  M <- Matrix::bandSparse(
    n,
    k = c(-1, 0, 1),
    diagonals = list(
      rep(off_val, n - 1),
      rep(diag_val, n),
      rep(off_val, n - 1)
    ),
    symmetric = FALSE
  )
  M[1, ] <- 0; M[1, 1] <- 1
  M[n, ] <- 0; M[n, n] <- 1
  lu_M <- Matrix::lu(M)
  
  if (!is.null(start_full) && length(start_full) == n) {
    p_curr <- start_full
  } else {
    p_curr <- ifelse(abs(grid_x) <= b_val, 1, 0)
  }
  
  for (iter in 1:2000) {
    reac <- selection_reaction_term(p_curr, s_vec)
    rhs <- (1 / dt) * p_curr + reac + Influx_vec
    rhs[1] <- 0
    rhs[n] <- 0
    
    p_next <- as.numeric(Matrix::solve(lu_M, rhs))
    p_next <- pmax(pmin(p_next, 1), 0)
    
    if (max(abs(p_next - p_curr)) < 1e-7) {
      p_curr <- p_next
      break
    }
    p_curr <- p_next
  }
  
  p_curr
}

compute_source_profiles <- function(grid_x, s_in, s_out, b_val, sel_type,
                                    sigma_star_sq) {
  s_vec <- get_selection_vec(grid_x, s_in, s_out, b_val, sel_type)
  
  # w_*(x): equilibrium under local diffusion and selection only.
  w_P <- solve_pde_iterative_core(
    sigma_star_sq = sigma_star_sq,
    s_in = s_in,
    s_out = s_out,
    Influx_vec = rep(0, length(grid_x)),
    ml_val = 0,
    grid_x = grid_x,
    b_val = b_val,
    selection_type = sel_type
  )
  
  list(w_P = w_P, w_C = 1 - w_P, s_vec = s_vec)
}

solve_pde_sss_approx <- function(sigma_star_sq, m_tail, ell_tail_sq,
                                 s_in, s_out, grid_x, b_val, sel_type,
                                 J_base_vec, source_profiles = NULL) {
  if (sel_type == "asym_step") {
    return(solve_pde_iterative_core(
      sigma_star_sq = sigma_star_sq,
      s_in = s_in,
      s_out = s_out,
      Influx_vec = J_base_vec,
      ml_val = m_tail,
      grid_x = grid_x,
      b_val = b_val,
      selection_type = sel_type,
      start_full = ifelse(abs(grid_x) <= b_val, 1, 0)
    ))
  }
  
  n <- length(grid_x)
  dx_local <- grid_x[2] - grid_x[1]
  if (is.null(source_profiles)) {
    source_profiles <- compute_source_profiles(
      grid_x, s_in, s_out, b_val, sel_type, sigma_star_sq
    )
  }
  w_P <- source_profiles$w_P
  s_vec <- source_profiles$s_vec
  D_local <- max(sigma_star_sq / 2, 1e-8)
  
  diag_A <- 1 + 2 * ell_tail_sq / dx_local^2
  off_A <- -ell_tail_sq / dx_local^2
  A <- Matrix::bandSparse(
    n,
    k = c(-1, 0, 1),
    diagonals = list(
      rep(off_A, n - 1),
      rep(diag_A, n),
      rep(off_A, n - 1)
    ),
    symmetric = FALSE
  )
  A[1, ] <- 0; A[1, 1] <- 1
  A[n, ] <- 0; A[n, n] <- 1
  lu_A <- Matrix::lu(A)
  
  dt <- 2.0
  diag_B <- (1 / dt) + (2 * D_local / dx_local^2) + m_tail
  off_B <- -D_local / dx_local^2
  B <- Matrix::bandSparse(
    n,
    k = c(-1, 0, 1),
    diagonals = list(
      rep(off_B, n - 1),
      rep(diag_B, n),
      rep(off_B, n - 1)
    ),
    symmetric = FALSE
  )
  B[1, ] <- 0; B[1, 1] <- 1
  B[n, ] <- 0; B[n, n] <- 1
  lu_B <- Matrix::lu(B)
  
  p_curr <- ifelse(abs(grid_x) <= b_val, 1, 0)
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

# ==============================================================================
# 2. RUN COMPUTE PIPELINE
# ==============================================================================
generate_sss_solution <- function(c_value, label_str, use_original_fy = FALSE) {
  use_kernel <- if (c_value == 2) "dexp" else KERNEL
  
  alpha_val <- solve_alpha_unit_variance(c_value, use_kernel)
  gamma_b <- find_gamma_cutoff(c_value, alpha_val, use_kernel)
  tail_info <- compute_tail_moments_closed(
    c_value, alpha_val, gamma_b, use_kernel
  )
  gpd_info <- derive_gpd_proxy_closed(gamma_b, tail_info)
  
  cat(sprintf("\n--- TAIL FIT DIAGNOSTICS: %s ---\n", label_str))
  cat(sprintf("  kernel                              : %s\n", use_kernel))
  cat(sprintf("  c (kurtosis/shape)                  : %s\n", c_value))
  if (use_kernel == "mixnorm") {
    mp <- mixnorm_params(c_value)
    sd1 <- alpha_val
    sd2 <- alpha_val * sqrt(mp$sigma2)
    cat(sprintf("  mixture weight p                    : %.6f\n", mp$p))
    cat(sprintf("  mixture weight 1-p                  : %.6f\n", 1 - mp$p))
    cat(sprintf("  sd1^2                               : %.6f\n", sd1^2))
    cat(sprintf("  sd2^2                               : %.6f\n", sd2^2))
  }
  cat(sprintf("  alpha (unit-variance scale)         : %.8g\n", alpha_val))
  cat(sprintf("  gamma cutoff                        : %s\n",
              if (is.finite(gamma_b)) sprintf("%.8g", gamma_b) else "Inf (diffusion limit)"))
  cat(sprintf("  sigma_star_sq                       : %.8g\n", tail_info$sigma_star_sq))
  cat(sprintf("  m_tail                              : %.8e\n", tail_info$m_tail))
  cat(sprintf("  original-tail ell_tail_sq           : %.8g\n", tail_info$ell_tail_sq))
  
  if (gpd_info$active) {
    cat(sprintf("  mean excess mu1                     : %.8g\n", gpd_info$mean_excess))
    cat(sprintf("  GPD sigma_tilde                     : %.8g\n", gpd_info$scale))
    cat(sprintf("  GPD xi                              : %.8g\n", gpd_info$shape))
    cat(sprintf("  closed-form GPD ell_tail_sq         : %.8g\n", gpd_info$ell_tail_sq))
  } else {
    cat("  GPD tail                            : inactive\n")
  }
  
  source_profiles <- NULL
  if (SELECTION_TYPE != "asym_step") {
    source_profiles <- compute_source_profiles(
      xs, S_INNER, S_OUTER, B_VAL, SELECTION_TYPE, tail_info$sigma_star_sq
    )
  }
  
  if (use_original_fy) {
    ell_tail_sq_used <- tail_info$ell_tail_sq
    model_lbl <- "SSS approximation\n(Exact M_L)"
    
    if (SELECTION_TYPE == "asym_step") {
      J_base_vec <- original_patch_influx_closed(
        xs, B_VAL, gamma_b, c_value, alpha_val, use_kernel
      )
      represented_mass <- tail_info$m_tail
    } else {
      kernel_info <- make_original_positive_kernel(
        c_value, alpha_val, gamma_b, dx, N, use_kernel
      )
      fft_info <- build_fft_kernel(kernel_info, N)
      J_base_vec <- fft_conv_real(
        source_profiles$w_P, fft_info$kernel_fft, fft_info$L_pad
      )
      represented_mass <- kernel_info$grid_mass
    }
    
  } else {
    ell_tail_sq_used <- gpd_info$ell_tail_sq
    model_lbl <- "SSS approximation (GPD)"
    
    if (!gpd_info$active) {
      J_base_vec <- rep(0, N)
      represented_mass <- 0
    } else if (SELECTION_TYPE == "asym_step") {
      J_base_vec <- gpd_patch_influx_closed(
        xs, B_VAL, gamma_b, tail_info$m_tail,
        gpd_info$scale, gpd_info$shape
      )
      represented_mass <- tail_info$m_tail
    } else {
      kernel_info <- make_gpd_positive_kernel(
        gamma_b, tail_info$m_tail, gpd_info$scale, gpd_info$shape, dx, N
      )
      fft_info <- build_fft_kernel(kernel_info, N)
      J_base_vec <- fft_conv_real(
        source_profiles$w_P, fft_info$kernel_fft, fft_info$L_pad
      )
      represented_mass <- kernel_info$grid_mass
    }
  }
  
  cat(sprintf("  tail mass represented in source     : %.8e\n", represented_mass))
  cat(sprintf("  ell_tail_sq used in q equation      : %.8g\n", ell_tail_sq_used))
  
  sol_final <- solve_pde_sss_approx(
    sigma_star_sq = tail_info$sigma_star_sq,
    m_tail = tail_info$m_tail,
    ell_tail_sq = ell_tail_sq_used,
    s_in = S_INNER,
    s_out = S_OUTER,
    grid_x = xs,
    b_val = B_VAL,
    sel_type = SELECTION_TYPE,
    J_base_vec = J_base_vec,
    source_profiles = source_profiles
  )
  
  data.frame(
    x = xs,
    response = sol_final,
    model_label = model_lbl,
    fatness_label = label_str
  )
}

cat("Computing SSS Approximation for Target Kernel...\n")
df_csic_target <- generate_sss_solution(
  C_VAL, target_fatness_label, USE_ORIGINAL_FY
)

cat("Computing SSS Approximation for Normal Kernel (c=2)...\n")
df_csic_normal <- generate_sss_solution(
  2, normal_fatness_label, USE_ORIGINAL_FY
)

# ==============================================================================
# 3. READ SIMULATION FILES
# ==============================================================================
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

df_plot <- bind_rows(df_csic_target, df_csic_normal, df_sim_target, df_sim_normal) %>%
  mutate(
    fatness_label = factor(fatness_label, levels = c(normal_fatness_label, target_fatness_label))
  )

# ==============================================================================
# 4. PREPARE STYLING & LOG DATA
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
    model_class = ifelse(model_label == "Simulation", "Simulation", "Approximation")
  )

SIM_LWD <- 1.10
APP_LWD <- 2.35

SIM_ALPHA <- 0.65
APP_ALPHA <- 1.00

df_plot_sim <- df_plot %>% filter(model_class == "Simulation")
df_plot_app <- df_plot %>% filter(model_class == "Approximation")

make_manual_dashes <- function(dat, xvar = "x", on = 0.4, off = 0.4) {
  if (nrow(dat) == 0) {
    dat$dash_group <- factor(character(0))
    return(dat)
  }
  
  dat %>%
    arrange(combo_label, .data[[xvar]]) %>%
    group_by(combo_label) %>%
    mutate(
      .dash_origin = min(.data[[xvar]], na.rm = TRUE),
      .dash_period = on + off,
      .dash_seg = floor((.data[[xvar]] - .dash_origin) / .dash_period),
      .dash_pos = (.data[[xvar]] - .dash_origin) - .dash_seg * .dash_period,
      dash_group = interaction(combo_label, .dash_seg, drop = TRUE)
    ) %>%
    filter(.dash_pos <= on) %>%
    ungroup()
}

my_colors <- setNames(
  ifelse(grepl(normal_fatness_label, combo_levels, fixed = TRUE), "blue", "#E41A1C"), 
  combo_levels
)

my_linetypes <- setNames(
  ifelse(grepl("Simulation", combo_levels), "solid", "22"),
  combo_levels
)

my_linewidths <- setNames(
  ifelse(grepl("Simulation", combo_levels), SIM_LWD, APP_LWD),
  combo_levels
)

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
      x > 0 & x < B_VAL ~ response,
      x >= B_VAL        ~ response,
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
df_int_app <- df_int %>% filter(model_class == "Approximation")

df_ext_sim <- df_ext %>% filter(model_class == "Simulation")
df_ext_app <- df_ext %>% filter(model_class == "Approximation")

df_plot_app_dash <- make_manual_dashes(df_plot_app, xvar = "x", on = 0.5, off = 0.5) 
df_int_app_dash <- make_manual_dashes(
  df_int_app,
  xvar = "x",
  on   = max(3 * dx, 0.2),
  off  = max(2 * dx, 0.2)
)
df_ext_app_dash  <- make_manual_dashes(df_ext_app,  xvar = "x", on =2, off = 2)

# ==============================================================================
# 5. GENERATE 3-PANEL PATCHWORK PLOT
# ==============================================================================
cat("Generating Publication-Quality 3-Panel Composite Plot...\n")

grad_x <- seq(-B_VAL * 3, B_VAL * 3, length.out = 1000)
grad_s <- get_selection_vec(grad_x, S_INNER, S_OUTER, B_VAL, SELECTION_TYPE)

grad_df <- data.frame(x = grad_x, s = grad_s) %>%
  mutate(s_norm = (s + S_OUTER) / (S_INNER + S_OUTER))

pA <- ggplot() +
  # --- 1. SHADED INDICATOR REGIONS FOR SUBPLOTS ---
  # Interior region (matches pB)
  geom_rect(aes(xmin = 0, xmax = B_VAL, ymin = 0, ymax = 1),
            fill = "#0072B2", alpha = 0.08, inherit.aes = FALSE) +
  # Exterior region (matches pC)
  geom_rect(aes(xmin = B_VAL, xmax = B_VAL * 2, ymin = 0, ymax = 1),
            fill = "#D55E00", alpha = 0.08, inherit.aes = FALSE) +
  
  # --- 2. INDICATOR LABELS (Moved to y = 0.85 to avoid legend) ---
  annotate("text", x = (B_VAL-2) / 2, y = 0.75, label = "Region: Plot B\n(Interior)",
           size = 3.5, fontface = "bold", color = "#0072B2", alpha = 0.8) +
  annotate("text", x = B_VAL * 1.5, y = 0.75, label = "Region: Plot C\n(Exterior)",
           size = 3.5, fontface = "bold", color = "#D55E00", alpha = 0.8) +
  
  # --- 3. CUSTOM ARROW ANNOTATIONS ---
  # Heavy-Tailed (Red) on the Left side
  annotate("text", x = -B_VAL - 5, y = 0.85, label = "Heavy-tailed\ndispersal",
           color = "#E41A1C", fontface = "bold", size = 3.5, hjust = 0.5) +
  annotate("segment", x = -B_VAL -3, y = 0.85, xend = -B_VAL +1, yend = 0.85,
           arrow = arrow(length = unit(0.2, "cm"), type = "closed"), color = "#E41A1C", linewidth = 0.7) +
  
  # Gaussian (Blue) on the Right side
  annotate("text", x = -B_VAL + 8, y = 0.65, label = "Gaussian\ndispersal",
           color = "blue", fontface = "bold", size = 3.5, hjust = 0.5) +
  annotate("segment", x = -B_VAL + 4, y = 0.65, xend = -B_VAL +2, yend = 0.65,
           arrow = arrow(length = unit(0.2, "cm"), type = "closed"), color = "blue", linewidth = 0.7) +
  
  # --- 4. CORE PLOT DATA ---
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
    sec.axis = sec_axis(~ . * (S_INNER + S_OUTER) - S_OUTER, 
                        name = expression(paste("Selection coefficient ", italic(s(x)))), 
                        breaks = c(-S_OUTER, 0, S_INNER))
  ) +
  # --- EXPLICIT X-AXIS BREAKS FOR PATCH ALIGNMENT ---
  scale_x_continuous(
    breaks = c(-B_VAL * 2, -B_VAL, 0, B_VAL, B_VAL * 2)
  ) +
  labs(
    title = sprintf("Spatial cline (2b = %s)", B_VAL * 2),
    x = expression(paste("Distance from patch center (", italic(x), ")")), 
    y = expression(paste("Allele frequency ", italic(p(x))))
  ) +
  coord_cartesian(xlim = c(B_VAL * -2, B_VAL * 2)) +
  shared_guides +
  theme(
    panel.grid = element_blank(),
    axis.line = element_line(color = "black", linewidth = 0.75),
    axis.title.y.right = element_text(color = "gray50", size = 10, angle = 90, vjust = 0.5),
    axis.text.y.right  = element_text(color = "gray50", size = 8),
    legend.position = c(0.5, 0.3), legend.justification = c(0.5, 0.5),
    legend.background = element_rect(fill = alpha("white", 0.85), color = "gray80", linewidth = 0.5),
    legend.margin = margin(t = 2, r = 4, b = 2, l = 4), 
    legend.spacing.y = unit(0.1, "lines"),              
    legend.title = element_text(size = 10, face = "bold"), 
    legend.text = element_text(size = 10),                 
    legend.key.height = unit(0.9, "lines") 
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
  scale_color_shared + scale_linetype_shared + scale_linewidth_shared +
  labs(
    title = "Interior half (0 < x < b)", 
    x = expression(paste("Spatial position ", italic(x))), 
    y = expression(paste(italic(p(x)), ", log scale"))
  ) +
  guides(color = "none", linetype = "none", linewidth = "none") +
  theme(
    panel.background = element_rect(fill = alpha("#0072B2", 0.08), color = NA),
    panel.grid = element_blank(), 
    axis.line = element_line(color = "black", linewidth = 0.75),
    plot.title = element_text(face = "bold", size = 10, color = "#0072B2")
  )+scale_y_log10()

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
  scale_x_continuous(breaks = function(x) {
    brks <- scales::breaks_pretty()(x)
    brks <- brks[brks > (B_VAL + 10)] 
    unique(c(B_VAL, brks))
  }) +
  scale_y_log10() + scale_color_shared + scale_linetype_shared + scale_linewidth_shared +
  labs(
    title = expression(paste("Exterior tail (", italic(x) >= italic(b), ")")), 
    x = expression(paste("Spatial position ", italic(x))), 
    y = expression(paste(italic(p(x)), ", log scale"))
  ) +
  guides(color = "none", linetype = "none", linewidth = "none") +
  theme(
    panel.background = element_rect(fill = alpha("#D55E00", 0.08), color = NA),
    panel.grid = element_blank(), 
    axis.line = element_line(color = "black", linewidth = 0.75),
    plot.title = element_text(face = "bold", size = 10, color = "#D55E00")
  )


combined_plot <- pA / (pB | pC) +
  plot_layout(heights = c(1.5, 1)) +
  plot_annotation(theme = theme(plot.title = element_text(hjust = 0.5, face = "bold", size = 14)))

print(combined_plot)

out_prefix <- paste0(
  "../Figures//plot_3panel_",
  tools::file_path_sans_ext(basename(target_csv_file)),
  "_ogkernel_",
  USE_ORIGINAL_FY
)

ggsave(
  paste0(out_prefix, ".pdf"),
  combined_plot,
  width = 10,
  height = 7,
  device = cairo_pdf
)

cat("Successfully saved  plot to:", paste0(out_prefix, ".pdf"), "\n")