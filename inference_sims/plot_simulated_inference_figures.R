# =========================================================
# LIBRARIES
# =========================================================
library(ggplot2)
library(dplyr)
library(patchwork)
library(grDevices)
library(scales)

# =========================================================
# 1. LOAD DATA & SETUP
# =========================================================

RESULTS_FILE <- "./inferme/all_files_replicate_parameter_summary.csv"#"../Inference_v5/all_files_replicate_parameter_summary_newest.csv"
df_rep <- read.csv(RESULTS_FILE, check.names = FALSE)

POWER_THRESHOLD <- 0.05

compute_kurtosis <- function(c_val) {
  gamma(1 / c_val) * gamma(5 / c_val) / (gamma(3 / c_val)^2)
}

as_num <- function(x) suppressWarnings(as.numeric(as.character(x)))

finite_mean <- function(x) {
  x <- as_num(x)
  if (any(is.finite(x))) mean(x[is.finite(x)], na.rm = TRUE) else NA_real_
}

finite_sd <- function(x) {
  x <- as_num(x)
  if (sum(is.finite(x)) > 1) sd(x[is.finite(x)], na.rm = TRUE) else NA_real_
}

finite_mean_or_sd <- function(sd_col, raw_col) {
  sd_col <- as_num(sd_col)
  if (any(is.finite(sd_col))) mean(sd_col[is.finite(sd_col)], na.rm = TRUE) else finite_sd(raw_col)
}

# =========================================================
# 2. CHECK NEW CSV STRUCTURE
# =========================================================

needed_cols <- c(
  "file_name", "file_path", "group_label",
  "b_val", "s_inner", "s_outer",
  "kernel", "c_val",
  "Replicate",
  "Final_NLL", "Null_NLL", "LRT", "p_value",
  "expected_sigma_star_sq", "optimized_sigma_star_sq",
  "optimized_mean_sigma_star_sq", "optimized_sd_sigma_star_sq",
  "expected_m_tail", "optimized_m_tail",
  "optimized_mean_m_tail", "optimized_sd_m_tail",
  "expected_gamma", "optimized_gamma",
  "optimized_mean_gamma", "optimized_sd_gamma",
  "expected_sigma_tilde", "optimized_sigma_tilde",
  "optimized_mean_sigma_tilde", "optimized_sd_sigma_tilde",
  "expected_xi", "optimized_xi",
  "optimized_mean_xi", "optimized_sd_xi"
)

missing_cols <- setdiff(needed_cols, names(df_rep))
if (length(missing_cols) > 0) {
  stop(
    "Missing required columns in ", RESULTS_FILE, ":\n",
    paste(missing_cols, collapse = ", "),
    "\n\nAvailable columns are:\n",
    paste(names(df_rep), collapse = ", ")
  )
}

if ("kernel" %in% names(df_rep)) {
  df_rep <- df_rep %>% filter(kernel == "dexp")
}

df_rep <- df_rep %>%
  mutate(
    c = as_num(c_val),
    b = as_num(b_val),
    s = abs(as_num(s_inner)),
    p_value = as_num(p_value),
    kurtosis = compute_kurtosis(c),
    Simulation = ifelse(
      !is.na(group_label) & group_label != "",
      as.character(group_label),
      paste0("b=", b, ", s=", s)
    ),
    Simulation = factor(Simulation)
  ) %>%
  filter(
    is.finite(c),
    is.finite(b),
    is.finite(s),
    is.finite(kurtosis)
  )

# =========================================================
# 3. SUMMARIZE ALL PARAMETERS ACROSS REPLICATES
# =========================================================

df_res <- df_rep %>%
  group_by(c, kurtosis, b, s, Simulation) %>%
  summarise(
    n_replicates = n(),
    prop_rejected = mean(p_value < POWER_THRESHOLD, na.rm = TRUE),
    
    sigma_star_inf = finite_mean(optimized_mean_sigma_star_sq),
    sigma_star_sd  = finite_mean_or_sd(optimized_sd_sigma_star_sq, optimized_sigma_star_sq),
    sigma_star_exp = finite_mean(expected_sigma_star_sq),
    
    m_tail_inf = finite_mean(optimized_mean_m_tail),
    m_tail_sd  = finite_mean_or_sd(optimized_sd_m_tail, optimized_m_tail),
    m_tail_exp = finite_mean(expected_m_tail),
    
    gamma_inf = finite_mean(optimized_mean_gamma),
    gamma_sd  = finite_mean_or_sd(optimized_sd_gamma, optimized_gamma),
    gamma_exp = finite_mean(expected_gamma),
    
    xi_inf = finite_mean(optimized_mean_xi),
    xi_sd  = finite_mean_or_sd(optimized_sd_xi, optimized_xi),
    xi_exp = finite_mean(expected_xi),
    
    sigma_tilde_inf = finite_mean(optimized_mean_sigma_tilde),
    sigma_tilde_sd  = finite_mean_or_sd(optimized_sd_sigma_tilde, optimized_sigma_tilde),
    sigma_tilde_exp = finite_mean(expected_sigma_tilde),
    
    .groups = "drop"
  ) %>%
  arrange(b, s, c)

write.csv(
  df_res,
  "parameter_summary_from_combined_replicate_results.csv",
  row.names = FALSE
)

# =========================================================
# 4. RESTORE "EYE FRIENDLY" ORIGINAL PALETTE
# =========================================================

get_jet_colors <- colorRampPalette(
  c("#000080", "blue", "#00BFFF", "yellow", "orange", "#8B0000")
)

num_groups <- length(unique(df_res$Simulation))
my_colors <- get_jet_colors(num_groups)

# =========================================================
# SHARED X-SCALE
# =========================================================

kurtosis_x_scale <- scale_x_continuous(
  trans = compose_trans("log10", "reverse"),
  breaks = c(3, 10, 30, 100, 500, 2000),
  labels = c("3", "10", "30", "100", "500", "2000")
)

# =========================================================
# 5. PLOTTING STYLE
# =========================================================

shared_theme <- theme_minimal(base_size = 18) +
  theme(
    panel.grid = element_blank(),
    axis.line = element_line(color = "black", linewidth = 0.8),
    axis.ticks = element_line(color = "black"),
    legend.position = "bottom",
    plot.title = element_text(hjust = 0.5),
    strip.background = element_blank()
  )

legend_title <- "Habitat landscape"

# =========================================================
# 6. SAMPLING SCHEME PANEL
# =========================================================

DX_LIK_CENTER <- 1
DX_LIK_TAIL   <- 1
tail_sampling_bound <- 20

unique_groups <- df_res %>%
  distinct(b, s, Simulation) %>%
  arrange(b, s)

sampling_df <- do.call(rbind, lapply(seq_len(nrow(unique_groups)), function(i) {
  b_val <- unique_groups$b[i]
  sim_label <- unique_groups$Simulation[i]
  sampling_limit <- b_val + tail_sampling_bound
  
  x_center <- seq(-b_val, b_val, by = DX_LIK_CENTER)
  
  x_left_tail <- seq(
    from = -sampling_limit,
    to = -(b_val + DX_LIK_TAIL),
    by = DX_LIK_TAIL
  )
  
  x_right_tail <- seq(
    from = b_val + DX_LIK_TAIL,
    to = sampling_limit,
    by = DX_LIK_TAIL
  )
  
  x_lik <- sort(unique(c(x_left_tail, x_center, x_right_tail)))
  region <- ifelse(abs(x_lik) <= b_val, "center", "tail")
  
  data.frame(
    x = x_lik,
    Simulation = sim_label,
    b = b_val,
    s = unique_groups$s[i],
    region = region,
    stringsAsFactors = FALSE
  )
}))

sampling_df$Simulation <- factor(
  sampling_df$Simulation,
  levels = levels(df_rep$Simulation)
)

group_levels <- levels(df_rep$Simulation)
y_map <- setNames(seq_along(group_levels), group_levels)

sampling_df$y_pos <- y_map[as.character(sampling_df$Simulation)]

p_sampling <- ggplot() +
  geom_point(
    data = sampling_df,
    aes(x = x, y = y_pos, color = Simulation, shape = region),
    size = 2.0,
    alpha = 0.85
  ) +
  scale_color_manual(values = my_colors) +
  scale_shape_manual(
    values = c("center" = 16, "tail" = 17),
    labels = c("Center (|x| \u2264 b)", "Tail (|x| > b)")
  ) +
  scale_x_continuous(
    breaks = c(-80, -60, -40, -20, -10, 0, 10, 20, 40, 60, 80),
    labels = c("-80", "-60", "-40", "-20", "-10", "0", "10", "20", "40", "60", "80")
  ) +
  scale_y_continuous(
    breaks = y_map,
    labels = names(y_map),
    expand = expansion(mult = c(0.1, 0.15))
  ) +
  labs(
    title = "Sampling scheme along the cline",
    x = "Spatial position (x)",
    y = "",
    shape = "Region"
  ) +
  shared_theme +
  theme(
    legend.position = "none",
    axis.text.y = element_text(size = 12),
    plot.title = element_text(hjust = 0.5)
  )

# =========================================================
# 7. PARAMETER PLOT HELPER
# =========================================================

make_param_plot <- function(df, y_inf, y_sd, y_exp, y_lab, title_lab, show_x = FALSE) {
  exp_df <- df %>%
    filter(!is.na(.data[[y_exp]])) %>%
    group_by(kurtosis) %>%
    summarise(expected_value = mean(.data[[y_exp]], na.rm = TRUE), .groups = "drop")
  
  ggplot() +
    geom_line(
      data = exp_df,
      aes(x = kurtosis, y = expected_value, linetype = "Expected"),
      color = "black",
      linewidth = 1.0
    ) +
    geom_errorbar(
      data = df,
      aes(
        x = kurtosis,
        ymin = .data[[y_inf]] - .data[[y_sd]],
        ymax = .data[[y_inf]] + .data[[y_sd]],
        color = Simulation
      ),
      width = 0.02,
      linewidth = 0.8
    ) +
    geom_line(
      data = df,
      aes(x = kurtosis, y = .data[[y_inf]], color = Simulation, linetype = "Inferred"),
      linewidth = 1.2
    ) +
    geom_point(
      data = df,
      aes(x = kurtosis, y = .data[[y_inf]], color = Simulation),
      size = 3
    ) +
    scale_color_manual(values = my_colors) +
    scale_linetype_manual(
      values = c("Expected" = "dashed", "Inferred" = "solid"),
      guide = guide_legend(
        title = NULL,
        override.aes = list(
          shape = c(NA, 16),
          color = c("black", "black"),
          linewidth = c(1.0, 1.2)
        )
      )
    ) +
    kurtosis_x_scale +
    labs(
      title = title_lab,
      y = y_lab,
      x = ifelse(show_x, "Kurtosis", "")
    ) +
    shared_theme
}

# =========================================================
# 8. CREATE PARAMETER PANELS
# =========================================================

p_sigma <- make_param_plot(
  df_res, "sigma_star_inf", "sigma_star_sd", "sigma_star_exp",
  expression(sigma["*"]^2), expression(sigma["*"]^2), FALSE
)

p_mtail <- make_param_plot(
  df_res, "m_tail_inf", "m_tail_sd", "m_tail_exp",
  expression(m["tail"]), expression(m["tail"]), FALSE
)

p_gamma <- make_param_plot(
  df_res, "gamma_inf", "gamma_sd", "gamma_exp",
  expression(gamma), expression(gamma), FALSE
)

p_xi <- make_param_plot(
  df_res, "xi_inf", "xi_sd", "xi_exp",
  expression(xi), expression(xi), TRUE
)

p_sigma_tilde <- make_param_plot(
  df_res, "sigma_tilde_inf", "sigma_tilde_sd", "sigma_tilde_exp",
  expression(tilde(sigma)), expression(tilde(sigma)), TRUE
)

# =========================================================
# 9. POWER PLOT
# =========================================================

p_power <- ggplot(df_res, aes(x = kurtosis, y = prop_rejected, color = Simulation)) +
  geom_line(linewidth = 1.3) +
  geom_point(size = 3.2) +
  scale_color_manual(values = my_colors) +
  kurtosis_x_scale +
  scale_y_continuous(
    limits = c(0, 1),
    breaks = seq(0, 1, by = 0.2),
    labels = scales::percent_format(accuracy = 1)
  ) +
  labs(
    title = "",
    x = "Kurtosis",
    y = paste0("Proportion rejected, p < ", POWER_THRESHOLD),
    color = legend_title
  ) +
  shared_theme +
  theme(
    legend.position = "bottom",
    legend.text = element_text(size = 14),
    legend.key.width = unit(2.5, "cm")
  )

# Save the individual power plot
ggsave(
  "../Figures/p_power_all.pdf",
  p_power,
  width = 16,
  height = 8,
  dpi = 800,
  bg = "white"
)


# =========================================================
# 10. ASSEMBLE
# =========================================================

# Strip legends from individual panels to avoid duplicates
p_sampling <- p_sampling + theme(legend.position = "none")
p_sigma <- p_sigma + theme(legend.position = "none")
p_mtail <- p_mtail + theme(legend.position = "none")
p_gamma <- p_gamma + theme(legend.position = "none")
p_xi <- p_xi + theme(legend.position = "none")
p_power <- p_power + theme(legend.position = "none") # Stripping legend for the grid

# Keep the global legend on p_sigma_tilde
p_sigma_tilde <- p_sigma_tilde +
  guides(color = guide_legend(title = legend_title)) +
  theme(
    legend.position = "bottom",
    legend.text = element_text(size = 14),
    legend.key.width = unit(2.5, "cm")
  )

# Replaced plot_spacer() with p_power
bottom_params <- (p_sigma + p_mtail + p_gamma) /
  (p_xi + p_sigma_tilde)

final_plot <- bottom_params +
  plot_layout(heights = c(1, 2.7), guides = "collect") +
  plot_annotation(theme = theme(plot.margin = margin(5, 5, 5, 5))) &
  theme(
    legend.position = "bottom",
    legend.box = "horizontal",
    legend.box.just = "center"
  )

print(final_plot)

# =========================================================
# 11. SAVE MAIN PLOTS
# =========================================================

ggsave(
  "../Figures/all_parameters_with_sampling_from_combined_replicates.pdf",
  final_plot,
  width = 18,
  height = 12
)

# =========================================================
# SAMPLING TRANSECT (TOP) + POWER (BOTTOM)
# =========================================================

p_sampling_panel <- p_sampling +
  scale_shape_manual(
    values = c("center" = 16, "tail" = 17),
    labels = c(
      "center" = "Inside the patch (|x| \u2264 b)",
      "tail"   = "Outside the patch (|x| > b)"
    ),
    guide = guide_legend(
      title = "Sampling",
      override.aes = list(color = "black", size = 3.5)
    )
  ) +
  guides(color = "none") +
  theme(
    legend.position = "bottom",
    legend.text = element_text(size = 14)
  )

p_power_panel <- p_power +
  guides(color = guide_legend(title = legend_title)) +
  theme(
    legend.position = "bottom",
    legend.text = element_text(size = 14),
    legend.key.width = unit(2.5, "cm")
  )

sampling_power_plot <- (p_sampling_panel / p_power_panel) +
  plot_layout(heights = c(1, 1.4))

print(sampling_power_plot)

ggsave(
  "../Figures/sampling_and_power.pdf",
  sampling_power_plot,
  width = 12,
  height = 11,
  dpi = 800,
  bg = "white"
)