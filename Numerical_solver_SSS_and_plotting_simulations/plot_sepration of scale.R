# ------------------------------------------------------------
# Libraries
# ------------------------------------------------------------
library(ggplot2)
library(dplyr)
library(tidyr)

# ------------------------------------------------------------
# Kernel + moment-fitting helpers (unchanged)
# ------------------------------------------------------------
double_exponential_1 <- function(x, c, alpha, moment) {
  moment_x <- x^moment
  (moment_x * (c / (2 * alpha * gamma(1 / c))) * exp(-abs((x / 1) / alpha)^c) / 1)
}

evaluate_function <- function(thex, alpha, c, moment) {
  integrate(double_exponential_1,
            lower = -thex, upper = thex,
            c = c, alpha = alpha, moment = moment,
            rel.tol = .Machine$double.eps^.05)$value
}

objective <- function(thex, alpha, target, c, moment) {
  value <- evaluate_function(thex, alpha, c, moment)
  (value - target)^2
}

# ------------------------------------------------------------
# Choose c, fit alpha (E[X^2]=1) and gamma (∫_{-γ}^{γ} x^4 f = 7)
# ------------------------------------------------------------
c_choose <- 0.2

set.seed(1)
result_alpha <- optim(
  par = 1e-4, fn = objective,
  thex = Inf, target = 1, c = c_choose, moment = 2,
  method = "Nelder-Mead",
  control = list(reltol = 1e-14, maxit = 20000)
)
alpha <- as.numeric(result_alpha$par)

result_gamma_b <- optim(
  par = 1.0, fn = objective,
  alpha = alpha, target = 7, c = c_choose, moment = 4,
  method = "Nelder-Mead",
  control = list(reltol = 1e-14, maxit = 20000)
)
gamma_b <- abs(as.numeric(result_gamma_b$par))

cat(sprintf("Fitted: c = %.3f, alpha = %.8g, gamma = %.6g\n", c_choose, alpha, gamma_b))

# ------------------------------------------------------------
# Convenience: kernel density
# ------------------------------------------------------------
pdf_de <- function(y, c, alpha) {
  (c / (2 * alpha * gamma(1 / c))) * exp(-(abs(y) / alpha)^c)
}

# ------------------------------------------------------------
# Patch geometry and r(x), l(x)
# ------------------------------------------------------------
b <- 10  # patch is [-b, b]

r_of_x <- function(x, b, gamma) if (x + gamma <= b) (b - x) else gamma
l_of_x <- function(x, b, gamma) if (b + x >= gamma) -(b + x) else -gamma

# ------------------------------------------------------------
# Grid and representative x's
# ------------------------------------------------------------
x_vals  <- c(-b/2, 0, b/2)         # left / center / right
x_tags  <- sprintf("x = %.2f", x_vals)    # labels for facets
ylimit  <- 20
ys      <- seq(-ylimit, ylimit, length.out = 4000)

# ------------------------------------------------------------
# Build tidy z-space data only
#   Categories:
#     short:      |y| <= γ
#     long-in:    γ <= y <= r(x)  OR  l(x) <= y <= -γ
#     long-out:   y >= r(x)       OR  y <= l(x)
# ------------------------------------------------------------
make_df_for_x <- function(x) {
  r <- r_of_x(x, b, gamma_b)
  l <- l_of_x(x, b, gamma_b)
  dens_y <- pdf_de(ys, c_choose, alpha)
  
  # --- MODIFICATION: Calculate log10(density) ---
  # Add a small offset to avoid log(0)
  log_dens_y <- log10(dens_y + 1e-100) 
  
  cat <- ifelse(abs(ys) <= gamma_b, "short",
                ifelse(((ys >=  gamma_b) & (ys <= r)) |
                         ((ys >=  l)       & (ys <= -gamma_b)), "long-in",
                       ifelse((ys >= r) | (ys <= l), "long-out", NA)))
  tibble(
    x        = x,
    x_tag    = sprintf("x = %.2f", x),
    z        = x + ys,                # destination coordinate
    density = dens_y,
    log_density = log_dens_y, # <-- ADDED
    category = factor(cat, levels = c("short", "long-in", "long-out"))
  ) %>%
    mutate(
      d_short    = ifelse(category == "short",    density, NA_real_),
      d_long_in  = ifelse(category == "long-in",  density, NA_real_),
      d_long_out = ifelse(category == "long-out", density, NA_real_),
      
      # --- MODIFICATION: Add log versions for plotting ---
      log_d_short    = ifelse(category == "short",    log_density, NA_real_),
      log_d_long_in  = ifelse(category == "long-in",  log_density, NA_real_),
      log_d_long_out = ifelse(category == "long-out", log_density, NA_real_)
    )
}

df_z <- bind_rows(lapply(x_vals, make_df_for_x))

# ------------------------------------------------------------
# Patch shading + bracket annotation per facet
# ------------------------------------------------------------
# --- MODIFICATION: Calculate extents based on log_density ---
y_ext <- df_z %>%
  group_by(x_tag) %>%
  # Get min/max of log_density
  summarise(dmax = max(log_density, na.rm = TRUE),
            dmin = min(log_density, na.rm = TRUE), 
            .groups = "drop") %>%
  mutate(
    xmin = -b, xmax =  b,
    ymin = dmin,  # rectangle bottom = min log_density
    ymax = dmax,  # rectangle top = max log_density (will be covered by plot)
    
    # Adjust bracket/label positions to be relative to the new dmax/dmin range
    bracket_range = dmax - dmin,
    bracket_y = dmax + bracket_range * 0.08, # y-pos for bracket line
    tick      = bracket_range * 0.03,        # bracket tick height
    label_y   = dmax + bracket_range * 0.12, # y-pos for label
    label     = "Patch"
  )

# --- MODIFICATION: Create a new data frame for the top label only ---
# We will use this for the geom_segment and geom_text annotations.
# x_tags was defined earlier as sprintf("x = %.2f", x_vals)
y_ext_label_top <- y_ext %>%
  filter(x_tag == x_tags[1]) # Keep only the row for the first facet

# ------------------------------------------------------------
# Colors and theme
# ------------------------------------------------------------
col_short     <- "#F39C12"  # orange
col_long_in   <- "#2E86C1"  # blue
col_long_out  <- "#E74C3C"  # red 
col_patch     <- "#E9ECEF"  # light grey

theme_min_clean <- theme_minimal(base_size = 12) +
  theme(
    panel.grid.minor = element_blank(),
    panel.grid.major = element_line(color = "grey92"),
    axis.line = element_line(color = "black"),
    strip.background = element_rect(fill = "white", color = NA),
    legend.position = "right"
  )

# ------------------------------------------------------------
# z-space plot only, with simple patch annotation (no dashed/dotted guides)
# ------------------------------------------------------------
gg_z <- ggplot() +
  # --- MODIFICATION: ymax now dmax (max log_density) ---
  # Patch shading in z-space (uses full y_ext to shade all facets)
  geom_rect(data = y_ext,
            aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax),
            inherit.aes = FALSE, fill = col_patch, alpha = 0.85) +
  
  # --- MODIFICATION: Use y = log_density ---
  # Base grey curve
  geom_line(data = df_z,
            aes(x = z, y = log_density), # <--
            color = "grey55", linewidth = 0.6) +
  
  # Colored overlays (masked by category)
  geom_line(data = df_z,
            aes(x = z, y = log_d_short, group = x_tag, color = "short"), # <--
            linewidth = 1.2, na.rm = TRUE) +
  geom_line(data = df_z,
            aes(x = z, y = log_d_long_in, group = x_tag, color = "long-in"), # <--
            linewidth = 1.2, na.rm = TRUE) +
  geom_line(data = df_z,
            aes(x = z, y = log_d_long_out, group = x_tag, color = "long-out"), # <--
            linewidth = 1.2, na.rm = TRUE) +
  
  # --- MODIFICATION: Use y_ext_label_top to draw annotation only on the first facet ---
  # Single clean bracket + label for the patch
  geom_segment(data = y_ext_label_top,
               aes(x = xmin, xend = xmax, y = bracket_y, yend = bracket_y),
               linewidth = 0.7, color = "grey20") +
  geom_segment(data = y_ext_label_top,
               aes(x = xmin, xend = xmin, y = bracket_y, yend = bracket_y - tick),
               linewidth = 0.7, color = "grey20") +
  geom_segment(data = y_ext_label_top,
               aes(x = xmax, xend = xmax, y = bracket_y, yend = bracket_y - tick),
               linewidth = 0.7, color = "grey20") +
  geom_text(data = y_ext_label_top,
            aes(x = 0, y = label_y, label = label),
            vjust = 0, size = 3.5, color = "grey15") +
  
  facet_grid(rows = vars(x_tag), scales = "free_x") +
  
  # scale_color_manual (unchanged)
  scale_color_manual(
    name = "Dispersal Category",
    values = c(
      "short" = col_short,
      "long-in" = col_long_in,
      "long-out" = col_long_out
    ),
    labels = c(
      "short" = "Short",
      "long-in" = "Long (In-Patch)",
      "long-out" = "Long (Out-of-Patch)"
    )
  ) +
  
  # --- MODIFICATION: Update labs and y-scale ---
  labs(
    x = "location",
    y = "log10(density)", # <--
    title = "",
  ) +
  # Adjust y-axis expansion to give room for bracket/label
  scale_y_continuous(expand = expansion(mult = c(0.05, 0.18))) + # <--
  theme_min_clean +
  coord_cartesian(clip = "off")+ggtitle("")



ggsave(
  filename = "seperation_of_spatialscales_fig.pdf",
  plot = gg_z,
  width = 8,
  height = 4,
  units = "in",
  device = cairo_pdf
)

print(gg_z)