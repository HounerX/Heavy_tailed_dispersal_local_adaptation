  # GPD SOURCE-DESTINATION IMPLEMENTATION - TARGET & NORMAL COMPARISON
  # - Takes exactly ONE hardcoded target simulation CSV file.
  # - Automatically reconstructs the normal baseline filename based on target parameters.
  # - Parses config (b, c, kernel, selection, dominance) directly from the target filename.
  # - Computes SSS approximation for ALL kernels (dweibull, dexp, mixnorm).
  # - Outputs a 3-panel composite plot preserving exact log-decay data handling.
  # ==============================================================================
  
  library(ggplot2)
  library(dplyr)
  library(tidyr) 
  library(rootSolve)
  library(patchwork)
  library(Matrix)
  library(scales) # Required for custom axis transformations
  
  theme_set(theme_minimal(base_size = 11))
  
  # ==============================================================================
  # 0. CONFIGURATION: TARGET & NORMAL FILES
  # ==============================================================================
  # Replace these strings with your exact file paths
  target_csv_file <- "./additive_step/thecline_dexp_c0.2_1_b15_patch_s1_0.100_s2_-0.100_cline.csv"
  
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
  
  SIGMOID_K <- 0.38  #0.38 for s1 and s2=0.1 #0.76 for s1 and s2=0.05; the k depends
  
  # --- TOGGLE FOR ORIGINAL KERNEL TAIL ---
  USE_ORIGINAL_FY <- TRUE 
  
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
  cat(sprintf(" - MODE:            %s\n", ifelse(USE_ORIGINAL_FY, "SSS approximation (Exact M_L)", "SSS approximation")))
  cat("====================================================\n\n")
  
  RENORMALIZE_GPD_TAIL_MASS <- TRUE
  
  domain_bound <- 300
  dx <- 0.01
  xs <- seq(-domain_bound, domain_bound, by = dx)
  N  <- length(xs)
  
  # ==============================================================================
  # 1. MATH HELPERS & SSS SOLVER
  # ==============================================================================
  
  mixnorm_params <- function(c) {
    bounded_c <- max(3.0, c)
    p <- 1.0
    sigma2 <- 1.0
    if (bounded_c > 3.001) {
      p <- 1.0 - 2.0 / bounded_c
      sigma2 <- (bounded_c - 2.0) + sqrt(1.5 * (bounded_c - 2.0) * (bounded_c - 3.0))
    }
    list(p = p, sigma2 = sigma2)
  }
  
  double_exponential_1 <- function(x, c, alpha, moment, kernel_type = KERNEL) {
    moment_x <- x^moment
    if (kernel_type == "dweibull") {
      x_abs <- abs(x) + 1e-12
      inner <- x_abs / alpha
      dens  <- (c / alpha) * (inner^(c - 1)) * exp(-(inner^c)) / 2
      return(moment_x * dens)
    } else if (kernel_type == "mixnorm") {
      par <- mixnorm_params(c)
      p   <- par$p
      sigma2 <- par$sigma2
      sd1 <- alpha
      sd2 <- alpha * sqrt(sigma2)
      inv_sqrt_2pi <- 0.3989422804014327
      f1 <- (inv_sqrt_2pi / sd1) * exp(-0.5 * x * x / (sd1 * sd1))
      f2 <- (inv_sqrt_2pi / sd2) * exp(-0.5 * x * x / (sd2 * sd2))
      dens <- p * f1 + (1.0 - p) * f2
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
    } else if (kernel_type == "mixnorm") {
      par <- mixnorm_params(c)
      unscaled_variance <- par$p * 1.0 + (1.0 - par$p) * par$sigma2
      return(1.0 / sqrt(unscaled_variance))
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
    } else if (kernel_type == "mixnorm") {
      par <- mixnorm_params(c)
      p   <- par$p
      sd1 <- alpha
      sd2 <- alpha * sqrt(par$sigma2)
      cdf_mix <- function(x) p * pnorm(x, mean = 0, sd = sd1) +
        (1.0 - p) * pnorm(x, mean = 0, sd = sd2)
      return(cdf_mix(R) - cdf_mix(L))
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
  
  m4_truncated <- function(g, c_param, alpha_val, kernel_type = KERNEL) {
    if (g <= 0) return(0)
    integrate(
      double_exponential_1, lower = -g, upper = g,
      c = c_param, alpha = alpha_val, moment = 4, kernel_type = kernel_type,
      rel.tol = .Machine$double.eps^0.10, subdivisions = 2000L
    )$value
  }
  
  find_gamma_cutoff <- function(c_param, alpha_val, kernel_type = KERNEL,
                                g_max = 120, n_grid = 2400) {
    f_root <- function(g) m4_truncated(g, c_param, alpha_val, kernel_type) - 3.0
    
    grid <- seq(1e-3, g_max, length.out = n_grid)
    prev_g <- grid[1]
    prev_f <- f_root(prev_g)
    
    for (i in 2:length(grid)) {
      cur_g <- grid[i]
      cur_f <- f_root(cur_g)
      if (is.finite(prev_f) && is.finite(cur_f) && prev_f < 0 && cur_f >= 0) {
        return(uniroot(f_root, lower = prev_g, upper = cur_g, tol = 1e-8)$root)
      }
      prev_g <- cur_g
      prev_f <- cur_f
    }
    
    q_target <- 0.99 
    f_quant <- function(g) get_mass_analytic(-g, g, c_param, alpha_val, kernel_type) - q_target
    lo <- 1e-4; hi <- g_max
    if (f_quant(lo) * f_quant(hi) < 0) {
      return(uniroot(f_quant, lower = lo, upper = hi, tol = 1e-9)$root)
    }
    optimize(
      f = objective, interval = c(1e-6, g_max), alpha = alpha_val,
      target = 3, c = c_param, moment = 4, kernel_type = kernel_type
    )$minimum
  }
  
  get_selection_vec <- function(grid_x, s_in, s_out, b_val, type) {
    s_out_mag <- abs(s_out)
    if (type == "linear") {
      if (b_val <= 0) return(rep(-s_out_mag, length(grid_x)))
      raw_s <- s_in * (1 - abs(grid_x) / b_val)
      return(pmax(raw_s, -s_out_mag))
    } else if (type == "sigmoid") {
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
      double_exponential_1, lower = -gamma_b, upper = gamma_b,
      c = c_param, alpha = alpha_val, moment = 2, kernel_type = kernel_type,
      rel.tol = .Machine$double.eps^0.10, subdivisions = 2000L
    )$value
    
    mass_local <- get_mass_analytic(-gamma_b, gamma_b, c_param, alpha_val, kernel_type)
    m_tail <- max(0, 1 - mass_local)
    sigma_tail_sq_val <- max(0, sigma_global_val - sigma_star_sq_val)
    ell_tail_sq <- if (m_tail > 1e-12) sigma_tail_sq_val / (2 * m_tail) else 0
    
    list(sigma_star_sq = sigma_star_sq_val, m_tail = m_tail, ell_tail_sq = ell_tail_sq)
  }
  
  compute_gpd_params <- function(c_param, alpha_val, gamma_b, m_tail, kernel_type = KERNEL) {
    if (!is.finite(m_tail) || m_tail <= 1e-12) return(list(sigma_tilde = NA_real_, xi = NA_real_))
    
    f_gamma <- kernel_density(gamma_b, c_param, alpha_val, kernel_type)
    if (!is.finite(f_gamma) || f_gamma <= 0) return(list(sigma_tilde = NA_real_, xi = NA_real_))
    
    mu1_one_sided_num <- integrate(
      f = function(z) z * kernel_density(z + gamma_b, c_param, alpha_val, kernel_type),
      lower = 0, upper = Inf, rel.tol = .Machine$double.eps^0.10, subdivisions = 2000L
    )$value
    
    mu1_exact <- (2 / m_tail) * mu1_one_sided_num
    sigma_tilde <- m_tail / (2 * f_gamma)
    xi_val <- 1 - sigma_tilde / mu1_exact
    
    list(sigma_tilde = sigma_tilde, xi = xi_val)
  }
  
  make_gpd_positive_kernel <- function(m_tail, sigma_tilde, xi_val, gamma_b, dx, N) {
    dist_vec <- (0:(N - 1)) * dx
    mask_vec <- dist_vec > gamma_b
    k_pos <- rep(0, N)
    
    if (is.finite(m_tail) && m_tail > 0 && is.finite(sigma_tilde) && sigma_tilde > 0 && is.finite(xi_val) && is.finite(gamma_b)) {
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
    
    list(k_pos = k_pos, dist_vec = dist_vec, grid_mass = 2 * sum(k_pos))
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
    
    list(k_pos = k_pos, dist_vec = dist_vec, grid_mass = 2 * sum(k_pos))
  }
  
  compute_proxy_tail_moments <- function(kernel_info) {
    proxy_grid_mass <- kernel_info$grid_mass
    if (!is.finite(proxy_grid_mass) || proxy_grid_mass <= 1e-12) {
      return(list(ell_tail_sq_proxy = 0))
    }
    sigma_tail_proxy_sq <- 2 * sum((kernel_info$dist_vec^2) * kernel_info$k_pos)
    ell_tail_sq_proxy <- sigma_tail_proxy_sq / (2 * proxy_grid_mass)
    list(ell_tail_sq_proxy = ell_tail_sq_proxy)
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
  
  solve_pde_iterative_core <- function(sigma_star_sq, s_in, s_out, Influx_vec, ml_val,
                                       grid_x, b_val, selection_type, start_full = NULL) {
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
                                   J_base_vec) {
    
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
    
    source_profiles <- compute_source_profiles(grid_x, s_in, s_out, b_val, sel_type, sigma_star_sq)
    w_P <- source_profiles$w_P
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
  
  # ==============================================================================
  # 2. RUN COMPUTE PIPELINE
  # ==============================================================================
  generate_sss_solution <- function(c_value, label_str, use_original_fy = FALSE) {
    use_kernel <- ifelse(c_value == 2, "dexp", KERNEL)
    
    alpha_val <- solve_alpha_unit_variance(c_value, use_kernel)
    gamma_b <- find_gamma_cutoff(c_value, alpha_val, use_kernel)
    tail_info <- compute_tail_moments(c_value, alpha_val, gamma_b, use_kernel)
    
    gpd_info <- compute_gpd_params(c_value, alpha_val, gamma_b, tail_info$m_tail, use_kernel)
    
    cat(sprintf("\n--- TAIL FIT DIAGNOSTICS: %s ---\n", label_str))
    cat(sprintf("  kernel            : %s\n", use_kernel))
    cat(sprintf("  c (kurtosis/shape): %s\n", c_value))
    if (use_kernel == "mixnorm") {
      mp <- mixnorm_params(c_value)
      sd1 <- alpha_val
      sd2 <- alpha_val * sqrt(mp$sigma2)
      cat(sprintf("  mixture weight p     (component 1, N(0,sd1^2)) : %.6f\n", mp$p))
      cat(sprintf("  mixture weight 1-p   (component 2, N(0,sd2^2)) : %.6f\n", 1 - mp$p))
      cat(sprintf("  sd1^2 (= alpha^2)                              : %.6f\n", sd1^2))
      cat(sprintf("  sd2^2 (= alpha^2 * sigma2)                     : %.6f\n", sd2^2))
      cat(sprintf("  sigma2 (variance multiplier from kurtosis)     : %.6f\n", mp$sigma2))
    }
    cat(sprintf("  alpha (unit-variance scale)            : %.6f\n", alpha_val))
    cat(sprintf("  gamma cutoff (first M4(g)=3 crossing)  : %.6f\n", gamma_b))
    cat(sprintf("  sigma_star_sq (core variance)          : %.6f\n", tail_info$sigma_star_sq))
    cat(sprintf("  m_tail (two-sided tail mass)           : %.8e\n", tail_info$m_tail))
    cat(sprintf("  GPD sigma_tilde                        : %.6f\n", gpd_info$sigma_tilde))
    cat(sprintf("  GPD xi                                 : %.6f\n", gpd_info$xi))
    valid_gpd <- is.finite(tail_info$m_tail) && tail_info$m_tail > 1e-12 &&
      is.finite(gpd_info$sigma_tilde) && gpd_info$sigma_tilde > 0 &&
      is.finite(gpd_info$xi)
    cat(sprintf("  -> GPD parameters valid?               : %s\n", valid_gpd))
    if (!valid_gpd) {
      warning(sprintf("GPD fit degenerate for '%s' (m_tail=%.3e). Tail will collapse to pure diffusion.",
                      label_str, tail_info$m_tail))
    }
    
    if (use_original_fy) {
      kernel_info <- make_original_positive_kernel(c_value, alpha_val, gamma_b, dx, N, use_kernel)
      model_lbl <- "SSS approximation \n (Exact M_L)"
    } else {
      kernel_info <- make_gpd_positive_kernel(tail_info$m_tail, gpd_info$sigma_tilde, gpd_info$xi, gamma_b, dx, N)
      model_lbl <- "SSS approximation"
    }
    
    proxy_tail_info <- compute_proxy_tail_moments(kernel_info)
    fft_info <- build_fft_kernel(kernel_info, N)
    
    source_profiles <- compute_source_profiles(xs, S_INNER, S_OUTER, B_VAL, SELECTION_TYPE, tail_info$sigma_star_sq)
    J_base_vec <- fft_conv_real(source_profiles$w_P, fft_info$kernel_fft, fft_info$L_pad)
    
    sol_final <- solve_pde_sss_approx(
      sigma_star_sq = tail_info$sigma_star_sq,
      m_tail        = tail_info$m_tail,
      ell_tail_sq   = proxy_tail_info$ell_tail_sq_proxy,
      s_in          = S_INNER,
      s_out         = S_OUTER,
      grid_x        = xs,
      b_val         = B_VAL,
      sel_type      = SELECTION_TYPE,
      J_base_vec    = J_base_vec
    )
    
    data.frame(
      x = xs,
      response = sol_final,
      model_label = model_lbl,
      fatness_label = label_str
    )
  }
  
  cat("Computing SSS Approximation for Target Kernel...\n")
  df_csic_target <- generate_sss_solution(C_VAL, target_fatness_label, USE_ORIGINAL_FY)
  
  cat("Computing SSS Approximation for Normal Kernel (c=2)...\n")
  df_csic_normal <- generate_sss_solution(2, normal_fatness_label, USE_ORIGINAL_FY)
  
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

  # For the interior panel, p(x) is close to 1, so log10(p(x)) is nearly flat.
  # Plot the deficit from fixation, 1 - p(x), on a log scale instead.
  INTERIOR_LOG_MIN_DEFICIT <- 1e-8
  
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
  
  df_int <- df_log %>%
    filter(grepl("Interior", region_label)) %>%
    mutate(response_plot = pmax(1 - response, INTERIOR_LOG_MIN_DEFICIT))

  df_ext <- df_log %>% filter(grepl("Exterior", region_label))
  
  df_int_sim <- df_int %>% filter(model_class == "Simulation")
  df_int_app <- df_int %>% filter(model_class == "Approximation")
  
  df_ext_sim <- df_ext %>% filter(model_class == "Simulation")
  df_ext_app <- df_ext %>% filter(model_class == "Approximation")
  
  df_plot_app_dash <- make_manual_dashes(df_plot_app, xvar = "x", on = 0.5, off = 0.5) 
  df_int_app_dash  <- make_manual_dashes(df_int_app,  xvar = "x", on = 0.2, off = 0.2)#spacing of th emanual dashes because of the log plot distoritons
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
                          name = expression(paste("Selection gradient ", italic(s(x)))), 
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
    scale_y_log10(
      breaks = scales::trans_breaks("log10", function(x) 10^x),
      labels = scales::trans_format("log10", scales::math_format(10^.x))
    ) +
    annotation_logticks(sides = "l", outside = FALSE) +
    scale_color_shared + scale_linetype_shared + scale_linewidth_shared +
    labs(
      title = "Interior half (0 < x < b)", 
      x = expression(paste("Spatial position ", italic(x))), 
      y = expression(paste("Deficit from fixation, ", 1 - italic(p(x)), ", log scale"))
    ) +
    guides(color = "none", linetype = "none", linewidth = "none") +
    theme(
      panel.background = element_rect(fill = alpha("#0072B2", 0.08), color = NA),
      panel.grid = element_blank(), 
      axis.line = element_line(color = "black", linewidth = 0.75),
      plot.title = element_text(face = "bold", size = 10, color = "#0072B2")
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
    "Theory_figures/plot_3panel_",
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
  
  cat("Successfully saved publication-quality composite plot to:", paste0(out_prefix, ".pdf"), "\n")