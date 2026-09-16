library(ggplot2)
library(dplyr)
library(Cairo)

set.seed(1)
theme_set(theme_minimal(base_size = 11))

# ==============================================================================
# PARAMETERS AND FOURIER KERNELS
# ==============================================================================

L <- 2000
N <- 16384
dx <- L / N
T_max <- 5000

k <- 2 * pi * c(seq(0, N / 2 - 1), seq(-N / 2, -1)) / (N * dx)

hat_f_gaussian <- exp(-k^2 / 2)  # Gaussian variance = 1
hat_f_cauchy   <- exp(-abs(k))   # Cauchy scale = 1

# ==============================================================================
# IDE SIMULATION
# ==============================================================================

simulate_center <- function(s, b, hat_f) {
  x <- seq(-L / 2, L / 2 - dx, length.out = N)
  s_x <- ifelse(abs(x) < b, s, -s)
  
  p <- 0.01 + 0.05 * (runif(N) - 0.5)
  p <- pmax(0.01, pmin(0.99, p))
  
  for (t in seq_len(T_max)) {
    q <- pmax(0, pmin(1, p + s_x * p * (1 - p)))
    p <- Re(fft(fft(q) * hat_f, inverse = TRUE)) / N
    p <- pmax(0, pmin(1, p))
  }
  
  p[N / 2 + 1]
}

find_b_star <- function(s, hat_f, b_min = 0, b_max = 500, tol = 0.01) {
  low <- b_min
  high <- b_max
  
  while (high - low > tol) {
    mid <- (low + high) / 2
    
    if (simulate_center(s, mid, hat_f) >= 0.5) {
      high <- mid
    } else {
      low <- mid
    }
  }
  
  high
}

# ==============================================================================
# NUMERICAL CRITICAL PATCH SIZES
# ==============================================================================

s_values <- seq(0.03, 0.21, by = 0.01)

b_gaussian <- numeric(length(s_values))
b_cauchy   <- numeric(length(s_values))

for (i in seq_along(s_values)) {
  s <- s_values[i]
  
  b_gaussian[i] <- find_b_star(s, hat_f_gaussian)
  b_cauchy[i]   <- find_b_star(s, hat_f_cauchy)
  
  cat(sprintf(
    "s = %.2f | Gaussian b* = %.4f | Cauchy b* = %.4f\n",
    s, b_gaussian[i], b_cauchy[i]
  ))
}

# Convert half-width b* to full patch size 2b*
b_gaussian <- 2 * b_gaussian
b_cauchy   <- 2 * b_cauchy

# ==============================================================================
# SCALE BY VALUE AT s = 0.08
# ==============================================================================

s_ref <- 0.2

ref_index <- which.min(abs(s_values - s_ref))

b_gaussian_ref <- b_gaussian[ref_index]
b_cauchy_ref   <- b_cauchy[ref_index]

b_gaussian_scaled <- b_gaussian / b_gaussian_ref
b_cauchy_scaled   <- b_cauchy / b_cauchy_ref

# ==============================================================================
# THEORETICAL SCALING CURVES
# ==============================================================================

# Gaussian:
#     2b* proportional to 1 / sqrt(2s)
#
# Normalizing at s = s_ref removes the proportionality constant:
#
#     2b*(s) / 2b*(s_ref) = sqrt(s_ref / s)
#
# Cauchy:
#     2b* proportional to 1 / s
#
# Normalizing at s = s_ref gives:
#
#     2b*(s) / 2b*(s_ref) = s_ref / s

s_fit <- seq(min(s_values), max(s_values), length.out = 300)

numerical_data <- bind_rows(
  data.frame(
    s = s_values,
    patch_size = b_gaussian_scaled,
    kernel = "Gaussian",
    label = "Gaussian numerical"
  ),
  data.frame(
    s = s_values,
    patch_size = b_cauchy_scaled,
    kernel = "Cauchy",
    label = "Cauchy numerical"
  )
)

theory_data <- bind_rows(
  data.frame(
    s = s_fit,
    patch_size = sqrt(s_ref / s_fit),
    kernel = "Gaussian",
    label = "Gaussian theoretical"
  ),
  data.frame(
    s = s_fit,
    patch_size = s_ref / s_fit,
    kernel = "Cauchy",
    label = "Cauchy theoretical"
  )
)

cat(sprintf(
  "\nReference selection strength s_ref = %.2f\n",
  s_ref
))

cat(sprintf(
  "Gaussian 2b*(s_ref) = %.4f\nCauchy 2b*(s_ref) = %.4f\n",
  b_gaussian_ref,
  b_cauchy_ref
))

# ==============================================================================
# PLOT
# ==============================================================================

plot_colors <- c(
  "Gaussian numerical"   = "blue",
  "Gaussian theoretical" = "blue",
  "Cauchy numerical"     = "#E41A1C",
  "Cauchy theoretical"   = "#E41A1C"
)

legend_order <- c(
  "Gaussian numerical",
  "Gaussian theoretical",
  "Cauchy numerical",
  "Cauchy theoretical"
)

legend_labels <- expression(
  "IDE under Gaussian numerical solution",
  Gaussian~theory*":"~2*b^"*" %prop% frac(1, sqrt(2*s)),
  "IDE under Cauchy numerical solution",
  Cauchy~theory*":"~2*b^"*" %prop% frac(1, s)
)

y_margin <- 0.035 * max(
  numerical_data$patch_size,
  theory_data$patch_size,
  na.rm = TRUE
)

p <- ggplot() +
  geom_line(
    data = theory_data,
    aes(s, patch_size, color = label, group = kernel),
    linewidth = 1.35,
    linetype = "solid",
    lineend = "butt"
  ) +
  geom_point(
    data = numerical_data,
    aes(s, patch_size, color = label),
    size = 3.6,
    alpha = 0.9
  ) +
  scale_color_manual(
    values = plot_colors,
    breaks = legend_order,
    labels = legend_labels,
    name = NULL
  ) +
  guides(
    color = guide_legend(
      keywidth = grid::unit(1.3, "lines"),
      keyheight = grid::unit(0.7, "lines"),
      override.aes = list(
        shape = c(16, NA, 16, NA),
        linetype = c("blank", "solid", "blank", "solid"),
        linewidth = c(0, 1.35, 0, 1.35),
        size = c(3.6, 0, 3.6, 0),
        alpha = c(0.9, 1, 0.9, 1)
      )
    )
  ) +
  labs(
    x = expression(paste("Selection strength (", italic(s), ")")),
    y = expression(
      "Scaled critical patch length  " *
        frac(b^"*"(s), b^"*"(0.2))
    )
  ) +
  coord_cartesian(
    xlim = c(0.03, 0.20),
    ylim = c(-y_margin, NA),
    expand = FALSE,
    clip = "off"
  ) +
  scale_x_continuous(
    breaks = c(0.03, 0.05, 0.10, 0.15, 0.20),
    labels = c("0.03", "0.05", "0.10", "0.15", "0.20"),
    expand = c(0, 0)
  ) +
  scale_y_continuous(
    breaks = function(lim) {
      z <- pretty(c(0, lim[2]), n = 6)
      z[z >= 0 & z <= lim[2]]
    },
    expand = expansion(mult = c(0, 0.04))
  ) +
  theme_classic() +
  theme(
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    
    axis.line = element_line(
      color = "black",
      linewidth = 0.75
    ),
    
    axis.ticks = element_line(
      color = "black",
      linewidth = 0.6
    ),
    
    axis.title = element_text(
      size = 13,
      color = "black"
    ),
    
    axis.text = element_text(
      size = 11,
      color = "black"
    ),
    
    legend.position = c(0.98, 0.98),
    legend.justification = c(1, 1),
    
    legend.background = element_rect(
      fill = scales::alpha("white", 0.85),
      color = NA
    ),
    
    legend.margin = margin(2, 4, 2, 4),
    legend.spacing.y = grid::unit(0.1, "lines"),
    legend.text = element_text(size = 8.5),
    
    plot.margin = margin(8, 8, 8, 8)
  )

ggsave(
  "cauchyvsgaussian_critical.pdf",
  p,
  device = cairo_pdf,
  width = 8,
  height = 6,
  units = "in"
)

print(p)