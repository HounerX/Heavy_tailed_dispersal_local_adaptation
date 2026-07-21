# ==============================================================================
# IMPROVED FIGURE 3 - BEST-FIT CLINE + TAIL LOG PANELS + LOLLIPOPS (INSULARIA)
# ==============================================================================
# 5-panel composite figure (Folded Distance Orientation):
#   Top:        Main Cline plot (folded, 0 to Max Data Distance) plotting 1-p
#   Bottom L:   Interior Half (|x| <= b) log10(1-p) over Delta-LL lollipop
#   Bottom R:   Exterior Tail (|x| > b) log10(1-p) over Delta-LL lollipop
# ==============================================================================

library(ggplot2)
library(dplyr)
library(readr)
library(scales)
library(patchwork)
library(binom)

# -----------------------------------------------------------------------------
# 1. CONFIGURATION
# -----------------------------------------------------------------------------

INPUT_FILE <- "./coupled_qx_fast_splitS_bishop_linear_sin0.246_sout0.372.csv"
OUTPUT_PDF <- "./moth_cline_sigmoid_best_wilson.pdf"

# --- PATCH BOUNDARY (b) ---
# We use the absolute value to fold the symmetric selection patch
PATCH_B_VAL <- 137

# --- MAX DISTANCE BEYOND PATCH ---
# How far past the patch boundary (b) to extend the plot.
MAX_DIST_BEYOND_PATCH <- 101

# --- FONTS (Auto-selected by device) ---
FONT_SIZE_BASE   <- 15

# --- COLORS ---
COLOR_SSS       <- "#E41A1C"
COLOR_NULL      <- "#377EB8"
COLOR_SELECTION <- "gray50"
COLOR_OBS       <- "black"

LABEL_SSS       <- "SSS model"
LABEL_NULL      <- "Null model"
LABEL_SELECTION <- "Selection gradient"
LABEL_OBSERVED  <- "Observed data"

# -----------------------------------------------------------------------------
# 2. DATA LOADING & PREP
# -----------------------------------------------------------------------------

if (!file.exists(INPUT_FILE)) {
  stop(paste("File not found:", INPUT_FILE))
}
data <- read_csv(INPUT_FILE, show_col_types = FALSE)

# Flip selection sign for Insularia (Negative inside patch, Positive outside)
data$selection_coeff <- -data$selection_coeff 

df_fits <- data %>% filter(!is.na(p_alt_fit))
df_obs  <- data %>% filter(!is.na(p_observed))

# Fold space (|x|) and apply safe clipping for log scales
# Convert from Carbonaria (p) to Insularia (q = 1 - p)
df_fits <- df_fits %>%
  mutate(
    r_dist      = abs(x),
    q_alt       = 1 - p_alt_fit,
    q_null      = 1 - p_null_fit,
    q_alt_safe  = pmax(q_alt, 1e-4),
    q_null_safe = pmax(q_null, 1e-4)
  )

# Sample size/count fallback logic
n_col <- intersect(names(df_obs), c("observed_sample_size", "sample_size"))[1]
df_obs$n_samples <- if (is.na(n_col)) 100 else df_obs[[n_col]]

k_col <- intersect(names(df_obs), c("observed_count", "k_observed", "K", "k", "count"))[1]
df_obs$k_observed <- if (is.na(k_col)) round(df_obs$p_observed * df_obs$n_samples) else df_obs[[k_col]]

# Convert observed to Insularia frequency and add Wilson score intervals
#df_obs <- df_obs %>%
 # mutate(
  #  r_dist       = abs(x),
   # q_obs        = 1 - p_observed,
  #  q_obs_safe   = pmax(q_obs, 1e-4),
    
    # Wilson Score Interval (95% CI) manual calculation
    # Replaces the symmetric Wald to prevent visual distortion near 0 on log scales
  #  z_val        = 1.96,
   # w_denom      = 1 + z_val^2 / n_samples,
    #w_center     = (q_obs + z_val^2 / (2 * n_samples)) / w_denom,
    #w_half       = (z_val * sqrt((q_obs * (1 - q_obs) / n_samples) + z_val^2 / (4 * n_samples^2))) / w_denom,
    
    #q_lower      = w_center - w_half,
    #q_upper      = w_center + w_half)

  

df_obs <- df_obs %>%
  mutate(
    r_dist       = abs(x),
    q_obs        = 1 - p_observed,
    q_obs_safe   = pmax(q_obs, 1e-4),
    
    # Get the raw count of Insularia to feed into the interval function
    k_insularia  = round(q_obs * n_samples),
    
    # Calculate intervals using the binom package
    q_lower      = binom.confint(k_insularia, n_samples, conf.level = 0.95, methods = "wilson")$lower,
    q_upper      = binom.confint(k_insularia, n_samples, conf.level = 0.95, methods = "wilson")$upper,
    
    # Apply safe bounds to prevent log-scale failures for pure 0s
    q_lower_safe = pmax(q_lower, 1e-4),
    q_upper_safe = pmin(q_upper, 1)
  )

# Define the absolute maximum distance to plot
MAX_X_DIST <- PATCH_B_VAL + MAX_DIST_BEYOND_PATCH

# Filter the fits to just one side of the symmetric patch AFTER adding columns
df_fits_half <- df_fits %>% filter(x >= 0 & x <= MAX_X_DIST)
df_obs_half  <- df_obs %>% filter(r_dist <= MAX_X_DIST)

# -----------------------------------------------------------------------------
# 3. LIKELIHOOD CALCULATIONS
# -----------------------------------------------------------------------------

df_obs$p_sss_pred  <- approx(df_fits$x, df_fits$p_alt_fit,  xout = df_obs$x, rule = 2)$y
df_obs$p_null_pred <- approx(df_fits$x, df_fits$p_null_fit, xout = df_obs$x, rule = 2)$y

safe_loglik <- function(k, n, p) {
  p <- pmin(pmax(p, 1e-10), 1 - 1e-10)
  k * log(p) + (n - k) * log(1 - p)
}

df_obs$ll_sss   <- safe_loglik(df_obs$k_observed, df_obs$n_samples, df_obs$p_sss_pred)
df_obs$ll_null  <- safe_loglik(df_obs$k_observed, df_obs$n_samples, df_obs$p_null_pred)
df_obs$delta_ll <- df_obs$ll_sss - df_obs$ll_null
df_obs$dll_color <- ifelse(df_obs$delta_ll > 0, "SSS better", "Null better")

# -----------------------------------------------------------------------------
# 4. PLOTTING: MAIN CLINE (PANEL A)
# -----------------------------------------------------------------------------
global_s_max <- max(abs(df_fits_half$selection_coeff), na.rm = TRUE)
df_fits_half$s_norm <- (df_fits_half$selection_coeff + global_s_max) / (2 * global_s_max)

p_main <- ggplot() +
  geom_vline(xintercept = PATCH_B_VAL, color = "gray80", linetype = "solid", linewidth = 1) +
  geom_line(data = df_fits_half, aes(x = r_dist, y = s_norm, color = LABEL_SELECTION), linetype = "dashed", linewidth = 1, alpha = 0.45) +
  geom_line(data = df_fits_half, aes(x = r_dist, y = q_null, color = LABEL_NULL), linetype = "solid", linewidth = 1.5) +
  geom_line(data = df_fits_half, aes(x = r_dist, y = q_alt, color = LABEL_SSS), linetype = "solid", linewidth = 2) +
  
  # Error bars for the main linear plot (capped at 0 at the bottom)
  geom_errorbar(data = df_obs_half, aes(x = r_dist, ymin = pmax(q_lower, 0), ymax = q_upper_safe), width = 0, color = "black", alpha = 0.5) +
  
  geom_point(data = df_obs_half, aes(x = r_dist, y = q_obs, size = n_samples, fill = LABEL_OBSERVED), shape = 21, color = "white", stroke = 0.8) +
  scale_y_continuous(
    name = "Insularia Frequency", limits = c(0, 1),
    sec.axis = sec_axis(~ . * (2 * global_s_max) - global_s_max, name = "Selection Coefficient")
  ) +
  scale_x_continuous(name = "Distance from Leeds (km)", limits = c(0, MAX_X_DIST)) +
  scale_color_manual(
    name   = NULL,
    breaks = c(LABEL_SSS, LABEL_NULL, LABEL_SELECTION),
    values = setNames(c(COLOR_SSS, COLOR_NULL, COLOR_SELECTION), c(LABEL_SSS, LABEL_NULL, LABEL_SELECTION))
  ) +
  scale_fill_manual(name = NULL, values = setNames(COLOR_OBS, LABEL_OBSERVED)) +
  scale_size_continuous(range = c(2, 5), guide = "none") +
  guides(
    color = guide_legend(order = 1, override.aes = list(linewidth = c(2, 1.5, 1), linetype = c("solid","solid","dashed"))),
    fill  = guide_legend(order = 2, override.aes = list(size = 4))
  ) +
  theme_minimal(base_size = FONT_SIZE_BASE) +
  theme(
    panel.border = element_rect(color = "black", fill = NA, linewidth = 0.5),
    legend.position = "top"
  )

# -----------------------------------------------------------------------------
# 5. PLOTTING: INTERIOR HALF (LEFT SUB-PANELS)
# -----------------------------------------------------------------------------
df_int_obs  <- df_obs %>% filter(r_dist <= PATCH_B_VAL)
df_int_fits <- df_fits_half %>% filter(r_dist <= PATCH_B_VAL)

p_int_log <- ggplot() +
  geom_line(data = df_int_fits, aes(x = r_dist, y = q_null_safe), color = COLOR_NULL, linetype = "solid", linewidth = 1) +
  geom_line(data = df_int_fits, aes(x = r_dist, y = q_alt_safe), color = COLOR_SSS, linewidth = 1.2) +
  
  # Error bars with log-safe lower bounds
  geom_errorbar(data = df_int_obs, aes(x = r_dist, ymin = q_lower_safe, ymax = q_upper_safe), width = 0, color = "black", alpha = 0.5) +
  
  geom_point(data = df_int_obs, aes(x = r_dist, y = q_obs_safe), shape = 21, fill = COLOR_OBS, size = 2) +
  scale_y_log10(name = "Insularia Frequency (Log Scale)", limits = c(1e-4, 1)) +
  scale_x_continuous(limits = c(0, PATCH_B_VAL)) +
  labs(title = paste("Industrial region  (|x| \u2264", PATCH_B_VAL, ")")) +
  theme_minimal(base_size = FONT_SIZE_BASE) +
  theme(panel.border = element_rect(color = "black", fill = NA), axis.title.x = element_blank(), axis.text.x = element_blank())

p_int_lolli <- ggplot(df_int_obs, aes(x = r_dist, y = delta_ll, color = dll_color)) +
  geom_hline(yintercept = 0, color = "black", linewidth = 0.5) +
  geom_segment(aes(xend = r_dist, yend = 0), linewidth = 1.2, alpha = 0.8) +
  geom_point(size = 2.5) +
  scale_color_manual(values = c("SSS better" = COLOR_SSS, "Null better" = COLOR_NULL), guide = "none") +
  scale_x_continuous(limits = c(0, PATCH_B_VAL)) +
  labs(x = "Distance from Leeds |x|", y = expression(Delta*log[10]~"L")) +
  theme_minimal(base_size = FONT_SIZE_BASE) +
  theme(panel.border = element_rect(color = "black", fill = NA))

# -----------------------------------------------------------------------------
# 6. PLOTTING: EXTERIOR TAIL (RIGHT SUB-PANELS)
# -----------------------------------------------------------------------------
df_ext_obs  <- df_obs %>% filter(r_dist > PATCH_B_VAL & r_dist <= MAX_X_DIST)
df_ext_fits <- df_fits_half %>% filter(r_dist > PATCH_B_VAL & r_dist <= MAX_X_DIST)

p_ext_log <- ggplot() +
  geom_line(data = df_ext_fits, aes(x = r_dist, y = q_null_safe), color = COLOR_NULL, linetype = "solid", linewidth = 1) +
  geom_line(data = df_ext_fits, aes(x = r_dist, y = q_alt_safe), color = COLOR_SSS, linewidth = 1.2) +
  
  # Error bars with log-safe lower bounds
  geom_errorbar(data = df_ext_obs, aes(x = r_dist, ymin = q_lower_safe, ymax = q_upper_safe), width = 0, color = "black", alpha = 0.5) +
  
  geom_point(data = df_ext_obs, aes(x = r_dist, y = q_obs_safe), shape = 21, fill = COLOR_OBS, size = 2) +
  # ADDED: oob = squish to prevent ggplot from dropping error bars that dip below 0.3
  scale_y_log10(name = "Insularia Frequency (Log Scale)", limits = c(0.3, 1), oob = squish) +
  scale_x_continuous(limits = c(PATCH_B_VAL, MAX_X_DIST)) +
  labs(title = paste("Rural region  (|x| >", PATCH_B_VAL, ")")) +
  theme_minimal(base_size = FONT_SIZE_BASE) +
  theme(panel.border = element_rect(color = "black", fill = NA), axis.title.x = element_blank(), axis.text.x = element_blank())

p_ext_lolli <- ggplot(df_ext_obs, aes(x = r_dist, y = delta_ll, color = dll_color)) +
  geom_hline(yintercept = 0, color = "black", linewidth = 0.5) +
  geom_segment(aes(xend = r_dist, yend = 0), linewidth = 1.2, alpha = 0.8) +
  geom_point(size = 2.5) +
  scale_color_manual(values = c("SSS better" = COLOR_SSS, "Null better" = COLOR_NULL), guide = "none") +
  scale_x_continuous(limits = c(PATCH_B_VAL, MAX_X_DIST)) +
  labs(x = "Distance from Leeds |x|", y = expression(Delta*log[10]~"L")) +
  theme_minimal(base_size = FONT_SIZE_BASE) +
  theme(panel.border = element_rect(color = "black", fill = NA))

# -----------------------------------------------------------------------------
# 7. ASSEMBLE & EXPORT (PATCHWORK)
# -----------------------------------------------------------------------------

# Stack the log plots on top of the lollipops
col_int <- p_int_log / p_int_lolli + plot_layout(heights = c(2, 1))
col_ext <- p_ext_log / p_ext_lolli + plot_layout(heights = c(2, 1))

# Put it all together (Main on top, Interior on Bottom Left, Exterior on Bottom Right)
combined <- p_main / (col_int | col_ext) + 
  plot_layout(heights = c(1.5, 2))

print(combined)

ggsave(OUTPUT_PDF, plot = combined, width = 14, height = 11, bg = "white")

cat("\nSaved composite plot to:", OUTPUT_PDF, "\n")