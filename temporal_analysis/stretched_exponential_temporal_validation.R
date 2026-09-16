# ==============================================================================
# FAST TEMPORAL VALIDATION: FULL IDE vs. EXACT-TAIL AND GPD-TAIL SSS
# ==============================================================================
#
# This script compares, for 100 generations:
#
#   (1) The full, nonlocal integro-difference equation (no spatial-scale split)
#
#       p(x,t+1) = integral [p(y,t) + g(p(y,t);s(y))] f(x-y) dy
#
#   (2) The temporal separation-of-spatial-scales (SSS) equation using the
#       exact original stretched-exponential tail
#
#       p(x,t+1) = p(x,t)
#                    + sigma_star_sq/2 * d2p/dx2
#                    + integral_{|y|>gamma} p(x+y,t) f(y) dy
#                    - m_tail * p(x,t)
#                    + g(p(x,t);s(x)).
#
#   (3) The same temporal SSS equation after replacing only f(y) for |y|>gamma
#       by the threshold-density/mean-excess-matched GPD tail.
#
# The dispersal kernel is the symmetric stretched exponential used in the
# attached code,
#
#   f(y) = c/[2 alpha Gamma(1/c)] * exp[-(|y|/alpha)^c],
#
# with c = 0.2 and alpha selected so that Var(Y) = 1. Additive step selection
# is +0.1 inside |x| <= b and -0.1 outside. Both models start from p(x,0)=0.5.
#
# No Pade/q approximation is used. The full IDE uses the entire original
# stretched-exponential kernel. The two SSS trajectories use, respectively,
# the exact original tail and its matched GPD approximation.
# ==============================================================================

# ==============================================================================
# 0. PARAMETERS TO EDIT
# ==============================================================================

DOMAIN_HALF_WIDTH <- 250
DX <- 0.05             # Same spatial resolution as the original IDE simulation
N_GENERATIONS <- 100

PATCH_HALF_WIDTH <- 50# s(x)=+0.1 for |x|<=15; -0.1 otherwise
S_INSIDE <- 0.1
S_OUTSIDE <- -0.1

STRETCHED_C <- 0.2
INITIAL_P <- 0.1

# Change only these three values to choose panels A, B, and C, respectively.
PLOT_X_LOCATIONS <- c(5, 20, 45)

SNAPSHOT_GENERATIONS <- c(0, 1, 5, 10,15, 25,30,35,40,45,50, 100)

OUTPUT_TRAJECTORY_CSV <- "tracked_frequency_trajectory.csv"
OUTPUT_SNAPSHOTS_CSV <- "spatial_frequency_snapshots.csv"
OUTPUT_PDF <- "full_IDE_vs_SSS_temporal_trajectory.pdf"

# TRUE displays the figure in an interactive RStudio/Jupyter plotting device.
# The PDF is saved regardless of this setting.
SHOW_PLOT_IN_CONSOLE <- TRUE


# ==============================================================================
# 1. GRID AND SELECTION
# ==============================================================================

if (abs(2 * DOMAIN_HALF_WIDTH / DX - round(2 * DOMAIN_HALF_WIDTH / DX)) > 1e-10) {
  stop("Choose DX so that 2*DOMAIN_HALF_WIDTH/DX is an integer.")
}

x <- seq(-DOMAIN_HALF_WIDTH, DOMAIN_HALF_WIDTH, by = DX)
N <- length(x)

if (N %% 2 == 0) {
  stop("The spatial grid must have an odd number of points so that x=0 is present.")
}

s_x <- ifelse(abs(x) <= PATCH_HALF_WIDTH, S_INSIDE, S_OUTSIDE)

if (
  length(PLOT_X_LOCATIONS) != 3 ||
  !is.numeric(PLOT_X_LOCATIONS) ||
  any(!is.finite(PLOT_X_LOCATIONS))
) {
  stop("PLOT_X_LOCATIONS must contain exactly three finite numeric values.")
}

if (any(PLOT_X_LOCATIONS < min(x) | PLOT_X_LOCATIONS > max(x))) {
  stop("Every value in PLOT_X_LOCATIONS must lie inside the spatial domain.")
}

make_location_sampler <- function(location) {
  tolerance <- 1e-10
  
  # At either step boundary, estimate the continuous boundary value from the
  # nearest unambiguous grid cells on its two sides. This avoids assigning the
  # plotted boundary value to an arbitrary inside/outside selection cell.
  is_step_boundary <-
    abs(abs(location) - PATCH_HALF_WIDTH) <= tolerance
  
  nearest_index <- which.min(abs(x - location))
  is_exact_grid_point <- abs(x[nearest_index] - location) <= tolerance
  
  if (is_exact_grid_point && !is_step_boundary) {
    return(list(indices = nearest_index, weights = 1))
  }
  
  lower_candidates <- which(x < location)
  upper_candidates <- which(x > location)
  if (length(lower_candidates) == 0 || length(upper_candidates) == 0) {
    stop(sprintf("Cannot interpolate the requested plot location x=%g.", location))
  }
  
  lower_index <- max(lower_candidates)
  upper_index <- min(upper_candidates)
  
  if (is_step_boundary) {
    weights <- c(0.5, 0.5)
  } else {
    upper_weight <-
      (location - x[lower_index]) / (x[upper_index] - x[lower_index])
    weights <- c(1 - upper_weight, upper_weight)
  }
  
  list(indices = c(lower_index, upper_index), weights = weights)
}

sample_at_location <- function(p, sampler) {
  sum(p[sampler$indices] * sampler$weights)
}

plot_samplers <- lapply(PLOT_X_LOCATIONS, make_location_sampler)
track_x_actual <- PLOT_X_LOCATIONS[1]
panel_b_x_actual <- PLOT_X_LOCATIONS[2]
panel_c_x_actual <- PLOT_X_LOCATIONS[3]

SNAPSHOT_GENERATIONS <- sort(unique(SNAPSHOT_GENERATIONS))
SNAPSHOT_GENERATIONS <- SNAPSHOT_GENERATIONS[
  SNAPSHOT_GENERATIONS >= 0 & SNAPSHOT_GENERATIONS <= N_GENERATIONS
]


# ==============================================================================
# 2. STRETCHED-EXPONENTIAL DISTRIBUTION AND SSS PARAMETERS
# ==============================================================================

stretched_cdf <- function(z, c_shape, alpha_scale) {
  z <- as.numeric(z)
  ans <- rep(0.5, length(z))
  nonzero <- z != 0
  ans[nonzero] <- 0.5 + 0.5 * sign(z[nonzero]) *
    pgamma(
      (abs(z[nonzero]) / alpha_scale)^c_shape,
      shape = 1 / c_shape,
      lower.tail = TRUE
    )
  ans
}

truncated_even_moment <- function(cutoff, moment, c_shape, alpha_scale) {
  total_moment <- alpha_scale^moment *
    gamma((moment + 1) / c_shape) / gamma(1 / c_shape)
  
  total_moment * pgamma(
    (cutoff / alpha_scale)^c_shape,
    shape = (moment + 1) / c_shape,
    lower.tail = TRUE
  )
}

find_gamma_cutoff <- function(c_shape, alpha_scale) {
  # Same criterion used in the attached code:
  # choose gamma so that the truncated fourth moment equals 3*Var(Y)^2.
  target_fourth_moment <- 3
  
  objective <- function(gamma_value) {
    truncated_even_moment(
      gamma_value,
      moment = 4,
      c_shape = c_shape,
      alpha_scale = alpha_scale
    ) - target_fourth_moment
  }
  
  upper <- 1
  while (objective(upper) < 0) {
    upper <- 2 * upper
    if (upper > DOMAIN_HALF_WIDTH) {
      stop("Could not bracket the SSS cutoff gamma inside the spatial domain.")
    }
  }
  
  uniroot(objective, interval = c(0, upper), tol = 1e-12)$root
}

log_upper_gamma <- function(shape, x_value) {
  lgamma(shape) + pgamma(
    x_value,
    shape = shape,
    lower.tail = FALSE,
    log.p = TRUE
  )
}

gpd_survival_excess <- function(excess, scale, shape) {
  excess <- pmax(as.numeric(excess), 0)
  
  if (abs(shape) < 1e-10) {
    return(exp(-excess / scale))
  }
  
  base <- 1 + shape * excess / scale
  survival <- numeric(length(excess))
  valid <- base > 0
  survival[valid] <- exp(-log1p(shape * excess[valid] / scale) / shape)
  survival
}

c_shape <- STRETCHED_C

# For the symmetric stretched exponential, Var(Y) is
# alpha^2 Gamma(3/c)/Gamma(1/c). Set it equal to 1.
alpha_scale <- sqrt(gamma(1 / c_shape) / gamma(3 / c_shape))
gamma_cutoff <- find_gamma_cutoff(c_shape, alpha_scale)


# ==============================================================================
# 3. EXACT GRID-CELL PROBABILITIES FOR THE FULL KERNEL AND ITS TAIL
# ==============================================================================

# Possible displacement classes cover [-250,250]. Probability in every class
# is computed by integrating the continuous CDF across the grid cell; the PDF
# is never evaluated only at the cell center.
jump_distance <- x
bin_left <- jump_distance - DX / 2
bin_right <- jump_distance + DX / 2

kernel_mass_raw <-
  stretched_cdf(bin_right, c_shape, alpha_scale) -
  stretched_cdf(bin_left, c_shape, alpha_scale)

# The omitted probability beyond the represented displacement interval is tiny,
# but this normalization makes the finite-domain full-IDE operator exactly
# probability conserving.
represented_kernel_mass <- sum(kernel_mass_raw)
kernel_weights <- kernel_mass_raw / represented_kernel_mass

# Integrate only the portion of each cell outside [-gamma,gamma]. This retains
# the exact original stretched-exponential tail in the SSS equation.
local_left <- pmax(bin_left, -gamma_cutoff)
local_right <- pmin(bin_right, gamma_cutoff)
local_mass_raw <- numeric(N)
has_local_overlap <- local_right > local_left
local_mass_raw[has_local_overlap] <-
  stretched_cdf(local_right[has_local_overlap], c_shape, alpha_scale) -
  stretched_cdf(local_left[has_local_overlap], c_shape, alpha_scale)

local_weights <- local_mass_raw / represented_kernel_mass
tail_weights <- pmax(kernel_weights - local_weights, 0)

# Remove negligible floating-point asymmetry.
kernel_weights <- 0.5 * (kernel_weights + rev(kernel_weights))
kernel_weights <- kernel_weights / sum(kernel_weights)
tail_weights <- 0.5 * (tail_weights + rev(tail_weights))

# Continuous truncated second moment, adjusted only for the negligible finite
# displacement truncation used by the numerical full IDE.
sigma_star_sq <- truncated_even_moment(
  gamma_cutoff,
  moment = 2,
  c_shape = c_shape,
  alpha_scale = alpha_scale
) / represented_kernel_mass

# Use the mass represented by the exact tail grid. This makes
# tail_convolution(p)-m_tail*p exactly zero when p is spatially constant.
m_tail <- sum(tail_weights)


# ==============================================================================
# 3B. THRESHOLD-DENSITY/MEAN-EXCESS-MATCHED GPD TAIL
# ==============================================================================

# These are the same closed-form matching equations used in the attached code:
#
#   sigma_tilde = m_tail / [2 f(gamma)]
#   xi          = 1 - sigma_tilde / E[|Y|-gamma ||Y|>gamma].

t_gamma <- (gamma_cutoff / alpha_scale)^c_shape

m_tail_continuous <- pgamma(
  t_gamma,
  shape = 1 / c_shape,
  lower.tail = FALSE
)

f_at_gamma <-
  c_shape / (2 * alpha_scale * gamma(1 / c_shape)) * exp(-t_gamma)

log_mean_abs_y_over_gamma <-
  log(alpha_scale / gamma_cutoff) +
  log_upper_gamma(2 / c_shape, t_gamma) -
  log_upper_gamma(1 / c_shape, t_gamma)

mean_excess <- gamma_cutoff * expm1(log_mean_abs_y_over_gamma)
gpd_scale <- m_tail_continuous / (2 * f_at_gamma)
gpd_shape <- 1 - gpd_scale / mean_excess

if (!is.finite(gpd_scale) || gpd_scale <= 0) {
  stop("The matched GPD scale is invalid.")
}
if (!is.finite(gpd_shape) || gpd_shape >= 0.5) {
  stop("The matched GPD shape must be below 1/2 for finite tail variance.")
}

# Integrate the symmetric matched-GPD tail over exactly the same displacement
# cells used by the full IDE and exact-tail SSS calculation.
positive_distance <- (0:((N - 1) / 2)) * DX
positive_left <- pmax(0, positive_distance - DX / 2)
positive_right <- positive_distance + DX / 2
positive_gpd_weights <- numeric(length(positive_distance))
positive_tail_cell <- positive_right > gamma_cutoff

gpd_excess_left <-
  pmax(gamma_cutoff, positive_left[positive_tail_cell]) - gamma_cutoff
gpd_excess_right <- positive_right[positive_tail_cell] - gamma_cutoff

positive_gpd_weights[positive_tail_cell] <-
  (m_tail_continuous / 2) * (
    gpd_survival_excess(gpd_excess_left, gpd_scale, gpd_shape) -
      gpd_survival_excess(gpd_excess_right, gpd_scale, gpd_shape)
  )

gpd_tail_weights <- c(
  rev(positive_gpd_weights[-1]),
  positive_gpd_weights
)

# Use the represented finite-grid mass in the emigration term so a spatially
# constant p is preserved exactly by GPD_tail_convolution(p)-m_tail_GPD*p.
m_tail_gpd <- sum(gpd_tail_weights)


# ==============================================================================
# 4. FAST MASS-CONSERVING FFT DISPERSAL OPERATORS
# ==============================================================================

build_fft_dispersal_operator <- function(jump_weights) {
  n_grid <- length(jump_weights)
  half_grid <- (n_grid - 1) / 2
  
  # Reorder displacement probabilities from [-L,...,0,...,+L] to the FFT
  # convention [0,+dx,...,+L,-L,...,-dx]. The original IDE domain is much
  # wider than the patch, and the solution is symmetric at the two endpoints,
  # so the mass-conserving circular FFT gives the same central trajectories
  # without constructing a 5001 x 5001 dense matrix.
  fft_ordered_kernel <- c(
    jump_weights[(half_grid + 1):n_grid],
    jump_weights[1:half_grid]
  )
  
  fft(fft_ordered_kernel)
}

apply_fft_dispersal <- function(p, kernel_fft) {
  Re(fft(fft(p) * kernel_fft, inverse = TRUE)) / length(p)
}

cat("Building full-kernel, exact-tail, and matched-GPD-tail FFT operators...\n")
D_full_fft <- build_fft_dispersal_operator(kernel_weights)
D_tail_fft <- build_fft_dispersal_operator(tail_weights)
D_tail_gpd_fft <- build_fft_dispersal_operator(gpd_tail_weights)

full_row_error <- abs(sum(kernel_weights) - 1)
tail_row_error <- abs(sum(tail_weights) - m_tail)
gpd_tail_row_error <- abs(sum(gpd_tail_weights) - m_tail_gpd)

if (
  full_row_error > 1e-10 ||
  tail_row_error > 1e-10 ||
  gpd_tail_row_error > 1e-10
) {
  stop("A dispersal operator failed its row-mass check.")
}


# ==============================================================================
# 5. MODEL UPDATES
# ==============================================================================

selection_reaction <- function(p, selection_profile) {
  # Additive selection: g(p;s) = s*p*(1-p)
  selection_profile * p * (1 - p)
}

make_implicit_diffusion_solver <- function(diffusion_coefficient, dx, n_grid) {
  # Solve (I - diffusion_coefficient * Laplacian) p_new = rhs.
  # This is the stable implicit discretization used at the original DX=0.1.
  r <- diffusion_coefficient / dx^2
  
  diagonal <- rep(1 + 2 * r, n_grid)
  lower <- rep(-r, n_grid - 1)
  upper <- rep(-r, n_grid - 1)
  
  # Reflecting endpoint ghost cells.
  upper[1] <- -2 * r
  lower[n_grid - 1] <- -2 * r
  
  denominator <- numeric(n_grid)
  upper_prime <- numeric(n_grid - 1)
  denominator[1] <- diagonal[1]
  upper_prime[1] <- upper[1] / denominator[1]
  
  for (i in 2:(n_grid - 1)) {
    denominator[i] <- diagonal[i] - lower[i - 1] * upper_prime[i - 1]
    upper_prime[i] <- upper[i] / denominator[i]
  }
  denominator[n_grid] <-
    diagonal[n_grid] - lower[n_grid - 1] * upper_prime[n_grid - 1]
  
  function(rhs) {
    rhs_prime <- numeric(n_grid)
    solution <- numeric(n_grid)
    
    rhs_prime[1] <- rhs[1] / denominator[1]
    for (i in 2:n_grid) {
      rhs_prime[i] <-
        (rhs[i] - lower[i - 1] * rhs_prime[i - 1]) / denominator[i]
    }
    
    solution[n_grid] <- rhs_prime[n_grid]
    for (i in (n_grid - 1):1) {
      solution[i] <- rhs_prime[i] - upper_prime[i] * solution[i + 1]
    }
    
    solution
  }
}

implicit_diffusion_solve <- make_implicit_diffusion_solver(
  diffusion_coefficient = 0.5 * sigma_star_sq,
  dx = DX,
  n_grid = N
)

check_frequency <- function(p, model_name, generation) {
  if (any(!is.finite(p))) {
    stop(sprintf("%s produced a non-finite value at generation %d.",
                 model_name, generation))
  }
  
  if (min(p) < -1e-8 || max(p) > 1 + 1e-8) {
    stop(sprintf(
      "%s left [0,1] at generation %d.",
      model_name, generation
    ))
  }
  
  # Remove only roundoff-scale excursions.
  pmin(1, pmax(0, p))
}


# ==============================================================================
# 6. RUN ALL THREE MODELS FOR 100 GENERATIONS
# ==============================================================================

p_full <- rep(INITIAL_P, N)
p_sss_exact <- rep(INITIAL_P, N)
p_sss_gpd <- rep(INITIAL_P, N)

trajectory <- data.frame(
  generation = 0:N_GENERATIONS,
  tracked_x = rep(track_x_actual, N_GENERATIONS + 1),
  p_full_IDE = NA_real_,
  p_SSS_exact_stretched_tail = NA_real_,
  p_SSS_matched_GPD_tail = NA_real_,
  difference_exact_minus_full = NA_real_,
  difference_GPD_minus_full = NA_real_
)

trajectory_panel_b <- data.frame(
  generation = 0:N_GENERATIONS,
  p_full_IDE = NA_real_,
  p_SSS_exact_stretched_tail = NA_real_,
  p_SSS_matched_GPD_tail = NA_real_
)

trajectory_panel_c <- data.frame(
  generation = 0:N_GENERATIONS,
  p_full_IDE = NA_real_,
  p_SSS_exact_stretched_tail = NA_real_,
  p_SSS_matched_GPD_tail = NA_real_
)

snapshot_list <- list()

for (generation in 0:N_GENERATIONS) {
  row <- generation + 1
  
  panel_a_full <- sample_at_location(p_full, plot_samplers[[1]])
  panel_a_exact <- sample_at_location(p_sss_exact, plot_samplers[[1]])
  panel_a_gpd <- sample_at_location(p_sss_gpd, plot_samplers[[1]])
  
  trajectory$p_full_IDE[row] <- panel_a_full
  trajectory$p_SSS_exact_stretched_tail[row] <- panel_a_exact
  trajectory$p_SSS_matched_GPD_tail[row] <- panel_a_gpd
  trajectory$difference_exact_minus_full[row] <-
    panel_a_exact - panel_a_full
  trajectory$difference_GPD_minus_full[row] <-
    panel_a_gpd - panel_a_full
  
  trajectory_panel_b$p_full_IDE[row] <-
    sample_at_location(p_full, plot_samplers[[2]])
  trajectory_panel_b$p_SSS_exact_stretched_tail[row] <-
    sample_at_location(p_sss_exact, plot_samplers[[2]])
  trajectory_panel_b$p_SSS_matched_GPD_tail[row] <-
    sample_at_location(p_sss_gpd, plot_samplers[[2]])
  
  trajectory_panel_c$p_full_IDE[row] <-
    sample_at_location(p_full, plot_samplers[[3]])
  trajectory_panel_c$p_SSS_exact_stretched_tail[row] <-
    sample_at_location(p_sss_exact, plot_samplers[[3]])
  trajectory_panel_c$p_SSS_matched_GPD_tail[row] <-
    sample_at_location(p_sss_gpd, plot_samplers[[3]])
  
  if (generation %in% SNAPSHOT_GENERATIONS) {
    snapshot_list[[as.character(generation)]] <- data.frame(
      generation = generation,
      x = x,
      p_full_IDE = p_full,
      p_SSS_exact_stretched_tail = p_sss_exact,
      p_SSS_matched_GPD_tail = p_sss_gpd,
      difference_exact_minus_full = p_sss_exact - p_full,
      difference_GPD_minus_full = p_sss_gpd - p_full
    )
  }
  
  if (generation == N_GENERATIONS) break
  
  # Full IDE, with no separation of spatial scales:
  # selection acts at every source location and the complete post-selection
  # profile is then dispersed with the full stretched-exponential kernel.
  p_after_selection <- p_full + selection_reaction(p_full, s_x)
  p_full_new <- apply_fft_dispersal(p_after_selection, D_full_fft)
  
  # The temporal SSS equation shown above: local diffusion + exact original
  # tail integral - tail emigration + local additive selection. Local diffusion
  # is solved implicitly so the original IDE resolution DX=0.1 is stable.
  exact_tail_influx <- apply_fft_dispersal(p_sss_exact, D_tail_fft)
  exact_rhs <-
    p_sss_exact +
    exact_tail_influx -
    m_tail * p_sss_exact +
    selection_reaction(p_sss_exact, s_x)
  p_sss_exact_new <- implicit_diffusion_solve(exact_rhs)
  
  # Identical SSS update, except the exact stretched-exponential tail is
  # replaced by its threshold-density/mean-excess-matched GPD proxy.
  gpd_tail_influx <- apply_fft_dispersal(p_sss_gpd, D_tail_gpd_fft)
  gpd_rhs <-
    p_sss_gpd +
    gpd_tail_influx -
    m_tail_gpd * p_sss_gpd +
    selection_reaction(p_sss_gpd, s_x)
  p_sss_gpd_new <- implicit_diffusion_solve(gpd_rhs)
  
  p_full <- check_frequency(p_full_new, "Full IDE", generation + 1)
  p_sss_exact <- check_frequency(
    p_sss_exact_new,
    "SSS equation with exact stretched tail",
    generation + 1
  )
  p_sss_gpd <- check_frequency(
    p_sss_gpd_new,
    "SSS equation with matched GPD tail",
    generation + 1
  )
}

snapshots <- do.call(rbind, snapshot_list)
rownames(snapshots) <- NULL


# ==============================================================================
# 7. DIAGNOSTICS, CSV OUTPUT, AND FIGURE
# ==============================================================================

exact_trajectory_rmse <- sqrt(mean(trajectory$difference_exact_minus_full^2))
exact_trajectory_max_error <- max(abs(trajectory$difference_exact_minus_full))
gpd_trajectory_rmse <- sqrt(mean(trajectory$difference_GPD_minus_full^2))
gpd_trajectory_max_error <- max(abs(trajectory$difference_GPD_minus_full))

write.csv(trajectory, OUTPUT_TRAJECTORY_CSV, row.names = FALSE)
write.csv(snapshots, OUTPUT_SNAPSHOTS_CSV, row.names = FALSE)

blue <- "#0072B2"
orange <- "#D55E00"
green <- "#009E73"

draw_validation_figure <- function() {
  old_par <- par(no.readonly = TRUE)
  on.exit(par(old_par), add = TRUE)
  
  par(mfrow = c(1, 3), mar = c(4.3, 4.5, 2.2, 0.8), las = 1)
  
  # Panel A: all three tracked frequency trajectories.
  plot(
    trajectory$generation,
    trajectory$p_full_IDE,
    # Wide solid line underneath the two approximations.
    type = "l", lwd = 6.0, lty = 1, col = blue,
    xlab = "Generation",
    ylab = sprintf("Allele frequency at x = %.3g", track_x_actual),
    ylim = range(c(
      trajectory$p_full_IDE,
      trajectory$p_SSS_exact_stretched_tail,
      trajectory$p_SSS_matched_GPD_tail
    )),
    main = "Tracked trajectory"
  )
  lines(
    trajectory$generation,
    trajectory$p_SSS_exact_stretched_tail,
    # Narrower long dashes reveal the wide full-IDE line between segments.
    lwd = 7.0, lty = 5, col = orange
  )
  lines(
    trajectory$generation,
    trajectory$p_SSS_matched_GPD_tail,
    # Thinnest dotted line remains visible on top of both nearly equal curves.
    lwd = 3, lty = 3, col = green
  )
  legend(
    "bottomright",
    legend = c(
      "Full IDE: stretched exponential",
      "SSS: exact stretched tail",
      "SSS: matched GPD tail"
    ),
    col = c(blue, orange, green),
    lty = c(1, 5, 3), lwd = c(6.0, 8.0, 3),
    bty = "n", cex = 0.78
  )
  mtext("A", side = 3, line = 0.4, at = par("usr")[1], adj = 0, font = 2)
  
  # Panel B: all three trajectories at PLOT_X_LOCATIONS[2].
  plot(
    trajectory_panel_b$generation,
    trajectory_panel_b$p_full_IDE,
    # Wide solid line underneath the two approximations.
    type = "l", lwd = 6.0, lty = 1, col = blue,
    xlab = "Generation",
    ylab = sprintf("Allele frequency at x = %.3g", panel_b_x_actual),
    ylim = range(c(
      trajectory_panel_b$p_full_IDE,
      trajectory_panel_b$p_SSS_exact_stretched_tail,
      trajectory_panel_b$p_SSS_matched_GPD_tail
    )),
    main = "Tracked trajectory"
  )
  lines(
    trajectory_panel_b$generation,
    trajectory_panel_b$p_SSS_exact_stretched_tail,
    # Narrower long dashes reveal the wide full-IDE line between segments.
    lwd = 7.0, lty = 5, col = orange
  )
  lines(
    trajectory_panel_b$generation,
    trajectory_panel_b$p_SSS_matched_GPD_tail,
    # Thinnest dotted line remains visible on top of both nearly equal curves.
    lwd = 3, lty = 3, col = green
  )
  legend(
    "bottomright",
    legend = c(
      "Full IDE: stretched exponential",
      "SSS: exact stretched tail",
      "SSS: matched GPD tail"
    ),
    col = c(blue, orange, green),
    lty = c(1, 5, 3), lwd = c(6.0, 8.0, 3),
    bty = "n", cex = 0.78
  )
  mtext("B", side = 3, line = 0.4, at = par("usr")[1], adj = 0, font = 2)
  
  # Panel C: all three trajectories at PLOT_X_LOCATIONS[3].
  plot(
    trajectory_panel_c$generation,
    trajectory_panel_c$p_full_IDE,
    # Wide solid line underneath the two approximations.
    type = "l", lwd = 6.0, lty = 1, col = blue,
    xlab = "Generation",
    ylab = sprintf("Allele frequency at x = %.3g", panel_c_x_actual),
    ylim = range(c(
      trajectory_panel_c$p_full_IDE,
      trajectory_panel_c$p_SSS_exact_stretched_tail,
      trajectory_panel_c$p_SSS_matched_GPD_tail
    )),
    main = "Tracked trajectory"
  )
  lines(
    trajectory_panel_c$generation,
    trajectory_panel_c$p_SSS_exact_stretched_tail,
    # Narrower long dashes reveal the wide full-IDE line between segments.
    lwd = 7.0, lty = 5, col = orange
  )
  lines(
    trajectory_panel_c$generation,
    trajectory_panel_c$p_SSS_matched_GPD_tail,
    # Thinnest dotted line remains visible on top of both nearly equal curves.
    lwd = 3, lty = 3, col = green
  )
  legend(
    "bottomright",
    legend = c(
      "Full IDE: stretched exponential",
      "SSS: exact stretched tail",
      "SSS: matched GPD tail"
    ),
    col = c(blue, orange, green),
    lty = c(1, 5, 3), lwd = c(6.0, 8.0, 3),
    bty = "n", cex = 0.78
  )
  mtext("C", side = 3, line = 0.4, at = par("usr")[1], adj = 0, font = 2)
}

# Always save a PDF copy.
pdf(OUTPUT_PDF, width = 13.5, height = 4.5, useDingbats = FALSE)
draw_validation_figure()
dev.off()

# Also draw in the active RStudio/Jupyter graphics device.
running_in_notebook <- isTRUE(getOption("jupyter.in_kernel"))
running_in_rstudio <- nzchar(Sys.getenv("RSTUDIO"))
if (
  SHOW_PLOT_IN_CONSOLE &&
  (interactive() || running_in_notebook || running_in_rstudio)
) {
  draw_validation_figure()
}

cat("\n============================================================\n")
cat("TEMPORAL VALIDATION COMPLETE\n")
cat("============================================================\n")
cat(sprintf("Grid:                     [%g,%g], DX=%g, N=%d\n",
            -DOMAIN_HALF_WIDTH, DOMAIN_HALF_WIDTH, DX, N))
cat(sprintf("Generations:              %d\n", N_GENERATIONS))
cat(sprintf(
  "Plotted x locations:      %s\n",
  paste(format(PLOT_X_LOCATIONS, trim = TRUE), collapse = ", ")
))
cat(sprintf("Stretched-exp c:          %.8g\n", c_shape))
cat(sprintf("Unit-variance alpha:      %.10g\n", alpha_scale))
cat(sprintf("SSS gamma:                %.10g\n", gamma_cutoff))
cat(sprintf("SSS sigma_star_sq:        %.10g\n", sigma_star_sq))
cat(sprintf("Exact represented m_tail: %.10g\n", m_tail))
cat(sprintf("GPD represented m_tail:   %.10g\n", m_tail_gpd))
cat(sprintf("Matched GPD scale:        %.10g\n", gpd_scale))
cat(sprintf("Matched GPD shape xi:     %.10g\n", gpd_shape))
cat(sprintf("Matched mean excess:      %.10g\n", mean_excess))
cat(sprintf("Full-kernel row error:    %.3e\n", full_row_error))
cat(sprintf("Exact-tail row error:     %.3e\n", tail_row_error))
cat(sprintf("GPD-tail row error:       %.3e\n", gpd_tail_row_error))
cat(sprintf("Exact-tail traj. RMSE:    %.6e\n", exact_trajectory_rmse))
cat(sprintf("Exact-tail max |error|:   %.6e\n", exact_trajectory_max_error))
cat(sprintf("GPD-tail traj. RMSE:      %.6e\n", gpd_trajectory_rmse))
cat(sprintf("GPD-tail max |error|:     %.6e\n", gpd_trajectory_max_error))
cat(sprintf("Final p_full(x_track):    %.10f\n",
            trajectory$p_full_IDE[N_GENERATIONS + 1]))
cat(sprintf("Final p_exact(x_track):   %.10f\n",
            trajectory$p_SSS_exact_stretched_tail[N_GENERATIONS + 1]))
cat(sprintf("Final p_GPD(x_track):     %.10f\n",
            trajectory$p_SSS_matched_GPD_tail[N_GENERATIONS + 1]))
cat(sprintf("Saved trajectory:         %s\n", OUTPUT_TRAJECTORY_CSV))
cat(sprintf("Saved snapshots:          %s\n", OUTPUT_SNAPSHOTS_CSV))
cat(sprintf("Saved figure:             %s\n", OUTPUT_PDF))
cat("============================================================\n")
