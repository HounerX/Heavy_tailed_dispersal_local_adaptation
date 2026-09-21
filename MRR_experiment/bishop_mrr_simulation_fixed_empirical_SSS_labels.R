# bishop_mrr_simulation_fixed_empirical.R
# ==============================================================================
# Bishop (1972) MRR replay -> adult-lifetime axial dispersal sigma
# ==============================================================================

library(ggplot2)

set.seed(123)

# ------------------------------------------------------------------------------
# 1. SETTINGS & FLAGS
# ------------------------------------------------------------------------------

# --- PLOTTING FLAGS ---
PLOT_OUR_ESTIMATE <- TRUE
PLOT_SACCHERI_ESTIMATE <- TRUE
# ----------------------

# Bishop experiment size
N_MOTHS <- 1433L

# Bishop Table 10: observed first-night movement within 0-5 km
# Mean trap distances (km)
BISHOP_INNER_DISTANCE_KM <- c(0.415, 1.83, 2.58, 3.40, 4.60)

# First-night recaptures
BISHOP_COUNTS <- c(98, 16, 1, 11, 1)

# Bishop Table 4: estimated outer movement probabilities
# for hypothetical 5-6 km and 6-7 km annuli
BISHOP_OUTER_DISTANCE_KM <- c(5.5, 6.5)
BISHOP_OUTER_PROB <- c(0.048, 0.032)

# Bishop-supported 24-h survival range
SURVIVAL_GRID <- seq(0.30, 0.75, by = 0.05)

# Number of independent Bishop-sized experiments at each S
N_REPS <- 1000L

# Comparison values
OUR_SIGMA_STAR <- 2.98
SACCHERI_SIGMA <- sqrt(184.5)

# Plot styling
FONT_SIZE_BASE <- 15
COLOR_SSS <- "#E41A1C"
COLOR_SACCHERI <- "#377EB8"

# ------------------------------------------------------------------------------
# 2. FIXED EMPIRICAL NIGHTLY MOVEMENT DISTRIBUTION
# ------------------------------------------------------------------------------

INNER_MASS <- 1 - sum(BISHOP_OUTER_PROB)
inner_probs <- BISHOP_COUNTS / sum(BISHOP_COUNTS)

BISHOP_DISTANCE_KM <- c(BISHOP_INNER_DISTANCE_KM, BISHOP_OUTER_DISTANCE_KM)
BISHOP_MOVEMENT_PROB <- c(INNER_MASS * inner_probs, BISHOP_OUTER_PROB)

# Check
stopifnot(abs(sum(BISHOP_MOVEMENT_PROB) - 1) < 1e-12)

# ------------------------------------------------------------------------------
# 3. SIMULATE ONE BISHOP-SIZED EXPERIMENT
# ------------------------------------------------------------------------------

simulate_one_experiment <- function(survival) {
  x <- numeric(N_MOTHS)
  alive <- rep(TRUE, N_MOTHS)
  
  while (any(alive)) {
    idx <- which(alive)
    n_alive <- length(idx)
    
    distance <- sample(
      BISHOP_DISTANCE_KM,
      size = n_alive,
      replace = TRUE,
      prob = BISHOP_MOVEMENT_PROB
    )
    
    theta <- runif(n_alive, 0, 2*pi)
    x[idx] <- x[idx] + distance * cos(theta)
    alive[idx] <- runif(n_alive) < survival
  }
  sd(x)
}

# ------------------------------------------------------------------------------
# 4. REPEAT THE WHOLE EXPERIMENT AT EACH SURVIVAL VALUE
# ------------------------------------------------------------------------------

all_results <- vector("list", length(SURVIVAL_GRID))

for (i in seq_along(SURVIVAL_GRID)) {
  S <- SURVIVAL_GRID[i]
  sigma_rep <- replicate(N_REPS, simulate_one_experiment(S))
  
  all_results[[i]] <- data.frame(
    survival = S,
    mean_sigma = mean(sigma_rep),
    median_sigma = median(sigma_rep),
    lower_95 = unname(quantile(sigma_rep, 0.025)),
    upper_95 = unname(quantile(sigma_rep, 0.975)),
    sd_across_experiments = sd(sigma_rep)
  )
}

results <- do.call(rbind, all_results)
print(results, digits = 4)

# ------------------------------------------------------------------------------
# 5. PLOT
# ------------------------------------------------------------------------------

results$survival_label <- factor(
  sprintf("%.2f", results$survival),
  levels = sprintf("%.2f", SURVIVAL_GRID)
)

# Start with the base plot (no horizontal lines yet)
p <- ggplot(results, aes(x = survival_label, y = mean_sigma)) +
  geom_col(
    width = 0.68,
    fill = "grey85",
    color = "black",
    linewidth = 0.6
  ) +
  geom_errorbar(
    aes(ymin = lower_95, ymax = upper_95),
    width = 0.18,
    linewidth = 0.9,
    color = "black"
  ) +
  scale_x_discrete(
    name = "24-h male survival probability"
  ) +
  scale_y_continuous(
    name = expression(paste("Adult-lifetime axial ", sigma, " (km)")),
    limits = c(0, 14.5),
    breaks = seq(0, 14, by = 2),
    expand = expansion(mult = c(0, 0.02))
  ) +
  theme_minimal(base_size = FONT_SIZE_BASE) +
  theme(
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    panel.border = element_rect(
      color = "black",
      fill = NA,
      linewidth = 0.5
    ),
    axis.title = element_text(size = FONT_SIZE_BASE),
    axis.text = element_text(size = FONT_SIZE_BASE - 1),
    plot.margin = margin(8, 10, 8, 8)
  )

# Build dynamic parameters for the lines if any flag is TRUE
comp_models <- c()
comp_sigmas <- c()
comp_colors <- c()
comp_linetypes <- c()
comp_labels <- list()

if (PLOT_OUR_ESTIMATE) {
  comp_models <- c(comp_models, "SSS model")
  comp_sigmas <- c(comp_sigmas, OUR_SIGMA_STAR)
  comp_colors["SSS model"] <- COLOR_SSS
  comp_linetypes["SSS model"] <- "dashed"
  comp_labels[["SSS model"]] <- bquote("SSS model (" * sigma^"*" == .(OUR_SIGMA_STAR) * " km)")
}

if (PLOT_SACCHERI_ESTIMATE) {
  comp_models <- c(comp_models, "Saccheri et al.")
  comp_sigmas <- c(comp_sigmas, SACCHERI_SIGMA)
  comp_colors["Saccheri et al."] <- COLOR_SACCHERI
  comp_linetypes["Saccheri et al."] <- "dotted"
  comp_labels[["Saccheri et al."]] <- bquote("Saccheri et al. (" * sigma == .(round(SACCHERI_SIGMA, 2)) * " km)")
}

# Add the lines and legend if at least one flag is turned on
if (length(comp_models) > 0) {
  
  comparison_lines <- data.frame(
    model = factor(comp_models, levels = comp_models),
    sigma = comp_sigmas
  )
  
  p <- p +
    geom_hline(
      data = comparison_lines,
      aes(yintercept = sigma, color = model, linetype = model),
      inherit.aes = FALSE,
      linewidth = 1.7
    ) +
    scale_color_manual(
      name = NULL,
      values = comp_colors,
      labels = comp_labels
    ) +
    scale_linetype_manual(
      name = NULL,
      values = comp_linetypes,
      labels = comp_labels
    ) +
    guides(
      color = guide_legend(
        order = 1,
        override.aes = list(
          linewidth = rep(1.7, length(comp_models)),
          linetype = unname(comp_linetypes)
        )
      ),
      linetype = "none"
    ) +
    theme(
      legend.position = "top",
      legend.justification = "center",
      legend.text = element_text(size = FONT_SIZE_BASE - 1)
    )
}

print(p)

ggsave(
  
  "../Figures/MRR_with_historical_estimate.pdf",
  
  plot = p,
  
  width = 9.5,
  
  height = 6.2,
  
  bg = "white"
  
)

